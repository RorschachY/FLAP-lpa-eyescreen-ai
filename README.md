# FLAP: Fundus-Only Lp(a) Predictor

FLAP is a research Streamlit application for fundus-image prescreening of elevated Lipoprotein(a), or Lp(a). It accepts a retinal fundus photograph and returns a probability-style screening output for elevated Lp(a).

This repository is intended for local use, demonstration, and research code sharing. FLAP is not a diagnostic device, and confirmatory laboratory Lp(a) testing is required for clinical interpretation.

## Repository Contents

- `app_streamlit.py` - Streamlit web application.
- `flap_model.py` - model architecture, image preprocessing, checkpoint loading, and prediction helpers.
- `flap_finetune.pth` - trained FLAP checkpoint used by the app.
- `requirements.txt` - Python dependencies for running the app.
- `.streamlit/config.toml` - Streamlit configuration.
- `serve_fastapi.py` - optional FastAPI interface for API-style deployment.
- `train_flap.py` - reference training script for users who have access to the required training data.

## Run Locally

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the Streamlit app:

```powershell
python -m streamlit run app_streamlit.py
```

The app loads `flap_finetune.pth` from the repository folder by default. To use a different checkpoint, set `FLAP_MODEL_PATH` before launching the app.

## Deploy on Streamlit Community Cloud

Create a Streamlit app from this GitHub repository and set:

```text
Main file path: app_streamlit.py
```

Because the checkpoint is larger than GitHub's browser upload limit, command-line Git or Git LFS may be needed when uploading the repository.

## Optional API Server

For API-style usage:

```powershell
python -m uvicorn serve_fastapi:app --host 0.0.0.0 --port 8000
```

Prediction endpoint:

```text
POST /api/predict
multipart/form-data field: image
```

## Notes

- Supported image formats are JPG, JPEG, and PNG.
- The app can run on CPU, although GPU inference is faster when available.
- This project is for research and demonstration only.
