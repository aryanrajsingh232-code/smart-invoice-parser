# 🚀 Deployment Guide

The app is deploy-ready for **Streamlit Community Cloud** (free). RapidOCR is the
default engine because it's lightweight (ONNX, ~CPU friendly) and installs from
prebuilt wheels — perfect for free tiers. PaddleOCR is optional (heavy) and only
loads if its library is present.

## Option A — Streamlit Community Cloud (recommended, free)

1. **Push to GitHub**
   ```bash
   cd ~/smart-invoice-parser
   git init && git add . && git commit -m "Smart Invoice Parser"
   git branch -M main
   git remote add origin https://github.com/<you>/smart-invoice-parser.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** → *New app* → pick the repo.
3. Main file: `app.py` → **Deploy**.
4. Done — you get a public URL like `https://<you>-smart-invoice-parser.streamlit.app`.

> `requirements.txt` already pins the light stack. Keep PaddleOCR commented out on
> free tier (it can exceed the 1 GB limit). Locally you still get all engines.

## Option B — Hugging Face Spaces (free)

1. Create a **Space** → SDK: *Streamlit*.
2. Upload the project files (or connect the GitHub repo).
3. It auto-builds from `requirements.txt`.

## Option C — Docker (any host)

```bash
docker build -t invoice-parser .
docker run -p 8501:8501 invoice-parser
```

## Enabling PaddleOCR in the cloud (optional)
Uncomment these in `requirements.txt` (needs a paid/bigger instance):
```
paddleocr>=3.0
paddlepaddle>=3.0
```

## Notes
- First request downloads OCR models (cached afterwards).
- PDFs are rendered with PyMuPDF (pip-only, no system packages needed).
