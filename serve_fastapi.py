from __future__ import annotations

import os
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from flap_model import FLAPConfig, load_flap_model, predict_image_probability


APP_DIR = Path(__file__).resolve().parent
LEGACY_BASE_DIR = APP_DIR.parent
FRONTEND_DIR = Path(os.getenv("FLAP_FRONTEND_DIR", LEGACY_BASE_DIR.parent / "2026年1月11日 应用demo"))
LOCAL_MODEL_PATH = APP_DIR / "模型1 finetune.pth"
LOCAL_ASCII_MODEL_PATH = APP_DIR / "flap_finetune.pth"
LEGACY_MODEL_PATH = LEGACY_BASE_DIR / "模型1 finetune.pth"
DEFAULT_MODEL_PATH = next(
    (path for path in [LOCAL_ASCII_MODEL_PATH, LOCAL_MODEL_PATH, LEGACY_MODEL_PATH] if path.exists()),
    LOCAL_ASCII_MODEL_PATH,
)
MODEL_PATH = Path(os.getenv("FLAP_MODEL_PATH", DEFAULT_MODEL_PATH))
DEVICE = os.getenv("FLAP_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CONFIG = FLAPConfig()

app = FastAPI(title="FLAP Lp(a) prescreen API", version="1.0.0")
model = load_flap_model(MODEL_PATH, device=DEVICE, config=CONFIG)


def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "low"
    if probability < 0.70:
        return "moderate"
    return "high"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_path": str(MODEL_PATH), "device": DEVICE}


@app.post("/api/predict")
async def predict(
    image: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> JSONResponse:
    upload = image or file
    if upload is None:
        raise HTTPException(status_code=400, detail="Missing multipart file field 'image'.")
    if upload.content_type and not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image uploads are supported.")

    payload = await upload.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        probability = predict_image_probability(
            model,
            payload,
            device=DEVICE,
            image_size=CONFIG.image_size,
        )
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc

    probability = max(0.0, min(1.0, probability))
    return JSONResponse(
        {
            "probability": probability,
            "risk_level": risk_level(probability),
            "lpa_cutoff_nmol_l": CONFIG.lpa_cutoff_nmol_l,
            "threshold_90_specificity": CONFIG.threshold_90_specificity,
            "specificity_external": 0.908,
            "npv_external": 0.949,
            "model_version": "FLAP-efficientnet_b4-v1",
        }
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
