# FLAP reconstruction

This folder reconstructs the final FLAP workflow described in the manuscript and verified against `模型1 finetune.pth`.

## Key decisions

- Final inference model: EfficientNet-B4 image encoder, 128-dimensional projection head, one sigmoid classifier.
- Target: elevated Lp(a), `lpa >= 150 nmol/L`.
- Image preprocessing: bicubic resize to `224 x 224`, ImageNet per-channel normalization.
- Training optimizer: AdamW, initial learning rate `1e-4`, cosine schedule, early stopping patience `12`.
- Deployment: FastAPI is the main path because it reuses the existing HTML with minimal change. Streamlit is included only as an internal demo option.

## FastAPI deployment

Run from this directory:

```powershell
python -m uvicorn serve_fastapi:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://127.0.0.1:8000/lpa.html
```

The API endpoint is:

```text
POST /api/predict
multipart/form-data field: image
```

## Streamlit demo

For a standalone GitHub/local app, put the trained model file in this folder:

```text
flap_finetune.pth
```

The app also remains compatible with the original `模型1 finetune.pth` filename. Alternatively set `FLAP_MODEL_PATH` to the model path before launching.

```powershell
python -m streamlit run app_streamlit.py
```

## Streamlit Community Cloud

Upload this whole folder as a GitHub repository, including:

```text
app_streamlit.py
flap_model.py
requirements.txt
flap_finetune.pth
.streamlit/config.toml
```

Then create a Streamlit app with:

```text
Main file path: app_streamlit.py
```

The model file is about 84.7 MB, which is below GitHub's 100 MB single-file limit. If GitHub rejects the upload in your browser, use Git LFS or push from the command line.

GitHub's browser upload page rejects files larger than 25 MB. Since this model is below 100 MB, the simplest route is command-line Git:

```powershell
git init
git branch -M main
git add .
git commit -m "Initial FLAP Streamlit app"
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

## Training

The original HDF5 fundus image files are not in this folder. Point `--image-root` to the directory containing files such as `left10p.hdf5` and `right10p.hdf5`.

Contrastive pretraining:

```powershell
python train_flap.py --stage pretrain --image-root D:\path\to\hdf5 --max-epochs 100
```

Image-only fine-tuning from a contrastive checkpoint:

```powershell
python train_flap.py --stage finetune --image-root D:\path\to\hdf5 --contrastive-checkpoint "..\模型1.pth" --max-epochs 100
```

For strict manuscript alignment, the default contrastive feature set is metabolomics columns matching `p*_i0`. The tabular encoder tries to use `tab-transformer-pytorch` when a compatible version is available, and otherwise falls back to a continuous-feature MLP so the training script remains runnable.

To reproduce the historical 287-dimensional privileged-information checkpoint, add:

```powershell
--feature-set legacy_privileged
```
