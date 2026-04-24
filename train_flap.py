from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from flap_model import (
    FLAPConfig,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ContrastiveImageEncoder,
    ImageOnlyFLAP,
)

try:
    from tab_transformer_pytorch import TabTransformer
except Exception:  # pragma: no cover
    TabTransformer = None


CLINICAL_PRIVILEGED_COLUMNS = [
    "age",
    "sexn",
    "hdl",
    "ldl",
    "tg",
    "apob",
    "apoa",
    "crp",
    "mace_baseline",
    "mace_incident",
    "tpwmsemd",
    "ethnicity",
    "education",
    "smoking",
    "physical_activity",
    "general_health",
    "bmi",
    "wc",
    "hip",
    "whr",
    "hba1c",
    "hba1c_num",
    "sbpa",
    "dbpa",
    "diabetes",
    "hypertension",
    "heart_disease",
    "stroke",
    "hba1c_percent",
    "death_status",
    "survival_time",
    "cvd_death",
    "cancer_death",
    "other_death",
    "prbmi",
    "prwc",
    "prhip",
    "prwhr",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def metabolomics_columns(df: pd.DataFrame) -> list[str]:
    pattern = re.compile(r"^p(\d+)_i0$")

    def sort_key(col: str) -> int:
        return int(pattern.match(col).group(1))

    return sorted([c for c in df.columns if pattern.match(c)], key=sort_key)


def resolve_feature_columns(df: pd.DataFrame, feature_set: str) -> list[str]:
    metab = metabolomics_columns(df)
    if feature_set == "metabolomics":
        return metab
    if feature_set == "legacy_privileged":
        return [c for c in CLINICAL_PRIVILEGED_COLUMNS + metab if c in df.columns]
    raise ValueError(f"Unknown feature_set: {feature_set}")


def build_train_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.20, 1.00),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_hdf5_image_index(image_root: str | Path) -> pd.DataFrame:
    rows = []
    image_root = Path(image_root)
    for h5_path in glob.glob(str(image_root / "*p.hdf5")):
        if h5_path.endswith("_s.hdf5"):
            continue
        path = Path(h5_path)
        with h5py.File(path, "r") as h5:
            if "image_names" not in h5:
                continue
            for key in h5["image_names"]:
                name = key.decode("utf-8") if isinstance(key, bytes) else str(key)
                parts = name.split("_")
                if len(parts) < 2:
                    continue
                eid = int(parts[0])
                side = parts[1]
                sidec = "left" if side == "21015" else "right"
                rows.append(
                    {
                        "eid": eid,
                        "image_name": name,
                        "image_key": key,
                        "side": side,
                        "sidec": sidec,
                        "hdf": str(eid)[:2],
                        "h5_path": str(path),
                    }
                )
    if not rows:
        raise FileNotFoundError(f"No usable '*p.hdf5' fundus files found under {image_root}")
    return pd.DataFrame(rows)


def load_partitions(
    data_csv: str | Path,
    image_root: str | Path,
    lpa_cutoff: float,
    feature_set: str,
    require_features: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    df = build_hdf5_image_index(image_root).merge(
        pd.read_csv(data_csv, low_memory=False),
        on="eid",
        how="left",
    )
    feature_cols = resolve_feature_columns(df, feature_set)
    needed = ["lpa", "split"] + (feature_cols if require_features else [])
    df = df.dropna(subset=[c for c in needed if c in df.columns]).reset_index(drop=True)
    df["label_bin"] = (df["lpa"].astype(float) >= lpa_cutoff).astype(np.float32)

    split = df["split"].astype(str).str.lower()
    train_df = df[split == "train"].reset_index(drop=True)
    val_df = df[split.isin(["iv", "val", "validation"])].reset_index(drop=True)
    ev_df = df[split == "ev"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Expected split values train and iv/val in the merged table.")

    for name, part in [("train", train_df), ("val", val_df), ("ev", ev_df)]:
        counts = part["label_bin"].value_counts().to_dict()
        print(f"{name}: n={len(part)} label={counts}")

    return train_df, val_df, ev_df, feature_cols


class FundusDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
        feature_cols: list[str] | None = None,
        feature_scaler: StandardScaler | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.feature_cols = feature_cols or []
        self.feature_scaler = feature_scaler

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        key = row["image_key"]
        with h5py.File(row["h5_path"], "r") as h5:
            arr = h5["images"][key][:]
        image = Image.fromarray(arr, mode="RGB")
        x = self.transform(image)
        y = torch.tensor(row["label_bin"], dtype=torch.float32)

        if self.feature_cols:
            feats = row[self.feature_cols].to_numpy(dtype=np.float32)
            if self.feature_scaler is not None:
                feats = self.feature_scaler.transform(feats.reshape(1, -1))[0]
            return x, torch.tensor(feats, dtype=torch.float32), y, row["image_name"], int(row["eid"])

        return x, y, row["image_name"], int(row["eid"])


class TabularProjectionEncoder(nn.Module):
    def __init__(
        self,
        num_continuous: int,
        proj_dim: int = 128,
        dim: int = 32,
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = None
        self.continuous_mlp = None
        if TabTransformer is not None:
            try:
                self.backbone = TabTransformer(
                    categories=(),
                    num_continuous=num_continuous,
                    dim=dim,
                    depth=depth,
                    heads=heads,
                    dim_head=dim_head,
                    dim_out=dim,
                    mlp_hidden_mults=(4, 2),
                    mlp_act=nn.ReLU(),
                )
            except Exception as exc:
                print(f"TabTransformer continuous-only setup failed; using MLP encoder instead: {exc}")
        if self.backbone is None:
            self.continuous_mlp = nn.Sequential(
                nn.LayerNorm(num_continuous),
                nn.Linear(num_continuous, num_continuous * 4),
                nn.ReLU(),
                nn.Linear(num_continuous * 4, num_continuous * 2),
                nn.ReLU(),
                nn.Linear(num_continuous * 2, dim),
            )
        self.projector = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, proj_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.mlp(x) if self.backbone is not None else self.continuous_mlp(x)
        return F.normalize(self.projector(feats), dim=1)


class RetinalMetabolomicContrastiveModel(nn.Module):
    def __init__(self, image_arch: str, tab_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.img_encoder = ContrastiveImageEncoder(
            arch=image_arch,
            proj_dim=proj_dim,
            pretrained=True,
        )
        self.tab_encoder = TabularProjectionEncoder(tab_dim, proj_dim=proj_dim)

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.img_encoder(image), self.tab_encoder(tabular)


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z_img: torch.Tensor, z_tab: torch.Tensor) -> torch.Tensor:
        logits = torch.mm(z_img, z_tab.t()) / self.temperature
        labels = torch.arange(z_img.size(0), device=z_img.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def alignment_loss(z_img: torch.Tensor, z_tab: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(z_img, z_tab, dim=1).mean()


def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    sq_pdist = torch.pdist(z, p=2).pow(2)
    return torch.log(torch.exp(-t * sq_pdist).mean() + 1e-12)


def binary_metrics(y_true: Iterable[float], prob: Iterable[float], threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(list(y_true), dtype=np.float32)
    p = np.asarray(list(prob), dtype=np.float32)
    pred = (p >= threshold).astype(np.int32)
    out: dict[str, float] = {"threshold": float(threshold)}
    try:
        out["auroc"] = float(roc_auc_score(y, p))
    except ValueError:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y, p))
    except ValueError:
        out["auprc"] = float("nan")
    out["accuracy"] = float(accuracy_score(y, pred))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out["sensitivity"] = float(tp / max(tp + fn, 1))
    out["specificity"] = float(tn / max(tn + fp, 1))
    out["ppv"] = float(tp / max(tp + fp, 1))
    out["npv"] = float(tn / max(tn + fn, 1))
    return out


def fit_feature_scaler(train_df: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].to_numpy(dtype=np.float32))
    return scaler


def make_loader(dataset: Dataset, batch_size: int, workers: int, train: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train,
    )


def train_contrastive(args: argparse.Namespace) -> None:
    cfg = FLAPConfig(image_size=args.image_size, lpa_cutoff_nmol_l=args.lpa_cutoff)
    train_df, val_df, _, feature_cols = load_partitions(
        args.data_csv,
        args.image_root,
        args.lpa_cutoff,
        args.feature_set,
        require_features=True,
    )
    scaler = fit_feature_scaler(train_df, feature_cols)
    train_ds = FundusDataset(train_df, build_train_transform(args.image_size), feature_cols, scaler)
    val_ds = FundusDataset(val_df, build_eval_transform(args.image_size), feature_cols, scaler)
    train_loader = make_loader(train_ds, args.batch_size, args.workers, train=True)
    val_loader = make_loader(val_ds, args.batch_size, args.workers, train=False)

    device = torch.device(args.device)
    model = RetinalMetabolomicContrastiveModel(args.arch, len(feature_cols), args.proj_dim).to(device)
    loss_ntx = NTXentLoss(args.temperature)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)

    best = math.inf
    bad_epochs = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.max_epochs + 1):
        train_loss = run_contrastive_epoch(
            model, train_loader, device, loss_ntx, optimizer, args.lambda_alignment, args.lambda_uniformity
        )
        val_loss = run_contrastive_epoch(
            model, val_loader, device, loss_ntx, None, args.lambda_alignment, args.lambda_uniformity
        )
        scheduler.step()
        print(f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f}")

        if val_loss < best:
            best = val_loss
            bad_epochs = 0
            torch.save(
                {
                    "img_encoder": model.img_encoder.state_dict(),
                    "tab_encoder": model.tab_encoder.state_dict(),
                    "feature_scaler": scaler,
                    "feature_cols": feature_cols,
                    "config": asdict(cfg) | vars(args),
                    "epoch": epoch,
                    "best_val_loss": best,
                },
                args.output_dir / "flap_contrastive_pretrain.pth",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping after {args.patience} epochs without improvement")
                break


def run_contrastive_epoch(
    model: RetinalMetabolomicContrastiveModel,
    loader: DataLoader,
    device: torch.device,
    loss_ntx: NTXentLoss,
    optimizer: torch.optim.Optimizer | None,
    lambda_alignment: float,
    lambda_uniformity: float,
) -> float:
    train = optimizer is not None
    model.train(train)
    total = 0.0
    n = 0
    with torch.set_grad_enabled(train):
        for images, features, *_ in tqdm(loader, desc="pretrain" if train else "val"):
            images = images.to(device, non_blocking=True)
            features = features.to(device, non_blocking=True)
            z_img, z_tab = model(images, features)
            loss = (
                loss_ntx(z_img, z_tab)
                + lambda_alignment * alignment_loss(z_img, z_tab)
                + lambda_uniformity * uniformity_loss(torch.cat([z_img, z_tab], dim=0))
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.item()) * images.size(0)
            n += images.size(0)
    return total / max(n, 1)


def train_finetune(args: argparse.Namespace) -> None:
    cfg = FLAPConfig(image_size=args.image_size, lpa_cutoff_nmol_l=args.lpa_cutoff)
    train_df, val_df, ev_df, _ = load_partitions(
        args.data_csv,
        args.image_root,
        args.lpa_cutoff,
        feature_set="metabolomics",
        require_features=False,
    )
    train_ds = FundusDataset(train_df, build_train_transform(args.image_size))
    val_ds = FundusDataset(val_df, build_eval_transform(args.image_size))
    ev_ds = FundusDataset(ev_df, build_eval_transform(args.image_size)) if len(ev_df) else None
    train_loader = make_loader(train_ds, args.batch_size, args.workers, train=True)
    val_loader = make_loader(val_ds, args.batch_size, args.workers, train=False)
    ev_loader = make_loader(ev_ds, args.batch_size, args.workers, train=False) if ev_ds else None

    device = torch.device(args.device)
    model = ImageOnlyFLAP(args.arch, args.proj_dim, pretrained=args.pretrained_backbone).to(device)
    if args.contrastive_checkpoint:
        checkpoint = torch.load(args.contrastive_checkpoint, map_location="cpu")
        model.encoder.load_state_dict(checkpoint["img_encoder"], strict=True)
        if "img_classifier" in checkpoint and not args.reset_classifier:
            model.classifier.load_state_dict(checkpoint["img_classifier"], strict=True)
        print(f"loaded image encoder from {args.contrastive_checkpoint}")

    pos = float(train_df["label_bin"].sum())
    neg = float(len(train_df) - pos)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)

    best = math.inf
    bad_epochs = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "flap_finetune.pth"
    for epoch in range(1, args.max_epochs + 1):
        train_stats = run_finetune_epoch(model, train_loader, device, criterion, optimizer)
        val_stats = run_finetune_epoch(model, val_loader, device, criterion, None)
        scheduler.step()
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_stats['loss']:.5f} val_loss={val_stats['loss']:.5f} "
            f"val_auroc={val_stats['auroc']:.4f} val_auprc={val_stats['auprc']:.4f}"
        )

        if val_stats["loss"] < best:
            best = val_stats["loss"]
            bad_epochs = 0
            torch.save(
                {
                    "img_encoder": model.encoder.state_dict(),
                    "img_classifier": model.classifier.state_dict(),
                    "config": asdict(cfg) | vars(args),
                    "epoch": epoch,
                    "best_val_loss": best,
                    "val_metrics": val_stats,
                },
                best_path,
            )
            print(f"saved {best_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping after {args.patience} epochs without improvement")
                break

    checkpoint = torch.load(best_path, map_location=device)
    model.encoder.load_state_dict(checkpoint["img_encoder"], strict=True)
    model.classifier.load_state_dict(checkpoint["img_classifier"], strict=True)
    save_predictions(model, val_loader, device, args.output_dir / "flap_internal_validation_predictions.csv")
    if ev_loader is not None:
        save_predictions(model, ev_loader, device, args.output_dir / "flap_external_validation_predictions.csv")


def run_finetune_epoch(
    model: ImageOnlyFLAP,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    total = 0.0
    n = 0
    labels: list[float] = []
    probs: list[float] = []
    with torch.set_grad_enabled(train):
        for images, y, *_ in tqdm(loader, desc="finetune" if train else "val"):
            images = images.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            labels.extend(y.detach().cpu().numpy().tolist())
            probs.extend(prob.tolist())
            total += float(loss.item()) * images.size(0)
            n += images.size(0)
    metrics = binary_metrics(labels, probs)
    metrics["loss"] = total / max(n, 1)
    return metrics


@torch.inference_mode()
def save_predictions(
    model: ImageOnlyFLAP,
    loader: DataLoader,
    device: torch.device,
    path: Path,
) -> None:
    model.eval()
    rows = []
    for images, y, image_names, eids in tqdm(loader, desc=f"predict {path.name}"):
        logits = model(images.to(device, non_blocking=True))
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        for eid, name, label, p in zip(eids, image_names, y.numpy(), prob):
            rows.append({"eid": int(eid), "image_name": name, "label": float(label), "probability": float(p)})
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False, encoding="utf-8")
    print(json.dumps(binary_metrics(out["label"], out["probability"], threshold=0.5), indent=2))


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="FLAP training script")
    parser.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--data-csv", type=Path, default=base_dir / "fundus_baseline3.csv")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=base_dir / "flap_outputs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--arch", default="efficientnet_b4")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--lpa-cutoff", type=float, default=150.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--feature-set", choices=["metabolomics", "legacy_privileged"], default="metabolomics")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lambda-alignment", type=float, default=1.0)
    parser.add_argument("--lambda-uniformity", type=float, default=0.1)

    parser.add_argument("--contrastive-checkpoint", type=Path)
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--reset-classifier", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.stage == "pretrain":
        train_contrastive(args)
    elif args.stage == "finetune":
        train_finetune(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
