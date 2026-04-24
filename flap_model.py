from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FLAPConfig:
    arch: str = "efficientnet_b4"
    image_size: int = 224
    proj_dim: int = 128
    lpa_cutoff_nmol_l: int = 150
    threshold_90_specificity: float = 0.62


class ContrastiveImageEncoder(nn.Module):
    def __init__(
        self,
        arch: str = "efficientnet_b4",
        proj_dim: int = 128,
        pretrained: bool = False,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            arch,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
            drop_rate=drop_rate,
        )
        if hasattr(self.backbone, "num_features"):
            n_feat = self.backbone.num_features
        elif hasattr(self.backbone, "embed_dim"):
            n_feat = self.backbone.embed_dim
        else:
            raise AttributeError(f"{arch} does not expose num_features or embed_dim")

        self.projector = nn.Sequential(
            nn.Linear(n_feat, n_feat),
            nn.ReLU(),
            nn.Linear(n_feat, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        z = self.projector(feats)
        return nn.functional.normalize(z, dim=1)


class ImageOnlyFLAP(nn.Module):
    def __init__(
        self,
        arch: str = "efficientnet_b4",
        proj_dim: int = 128,
        pretrained: bool = False,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = ContrastiveImageEncoder(
            arch=arch,
            proj_dim=proj_dim,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )
        self.classifier = nn.Linear(proj_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.classifier(z).squeeze(1)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(x))


def build_inference_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def read_image(image: bytes | str | Path | BinaryIO) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if isinstance(image, bytes):
        with Image.open(io.BytesIO(image)) as img:
            return img.convert("RGB")
    with Image.open(image) as img:
        return img.convert("RGB")


def image_to_tensor(
    image: bytes | str | Path | BinaryIO,
    image_size: int = 224,
) -> torch.Tensor:
    transform = build_inference_transform(image_size)
    return transform(read_image(image)).unsqueeze(0)


def load_flap_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    config: FLAPConfig | None = None,
) -> ImageOnlyFLAP:
    cfg = config or FLAPConfig()
    model = ImageOnlyFLAP(
        arch=cfg.arch,
        proj_dim=cfg.proj_dim,
        pretrained=False,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "img_encoder" in checkpoint and "img_classifier" in checkpoint:
        model.encoder.load_state_dict(checkpoint["img_encoder"], strict=True)
        model.classifier.load_state_dict(checkpoint["img_classifier"], strict=True)
    elif "model" in checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_image_probability(
    model: ImageOnlyFLAP,
    image: bytes | str | Path | BinaryIO,
    device: str | torch.device = "cpu",
    image_size: int = 224,
) -> float:
    x = image_to_tensor(image, image_size=image_size).to(device)
    return float(model.predict_proba(x).item())
