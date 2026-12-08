# 📄 Smart Invoice / Receipt Parser

Upload an invoice or receipt image and get **structured, downloadable data** —
vendor, invoice number, dates, GSTIN, subtotal, tax, grand total and line items.

Not just "image → text" OCR, but **OCR → understanding → structured output**.

![architecture](docs/architecture.png)

## ✨ Features
- 🔍 **OCR** with [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (chosen after
  benchmarking Tesseract, EasyOCR, RapidOCR & AWS Textract on real invoices)
- 🧠 **Field extraction** via regex + keyword anchoring + heuristics
  (vendor, invoice no., invoice/due date, GSTIN, subtotal, tax, total, line items)
- 📊 **Interactive UI** built with Streamlit
- ⬇️ **Export** parsed data as JSON or CSV
- 🧾 Automatic **line-item** table detection

## 🏗️ Architecture
```
Image ──▶ PaddleOCR ──▶ ordered text lines ──▶ Rule-based extractor ──▶ JSON / CSV
         (detect+recognize)                     (regex + heuristics)
```

## 🚀 Quickstart
```bash
# 1. (optional) create a virtual env
python -m venv .venv && source .venv/bin/activate

# 2. install deps
pip install -r requirements.txt

# 3. generate a test invoice (optional)
python make_sample.py

# 4. run the app
streamlit run app.py
```
Then open http://localhost:8501 and upload `sample_data/sample_invoice.png`.

## 🧩 Project structure
```
smart-invoice-parser/
├── app.py                # Streamlit UI
├── make_sample.py        # generates a test invoice image
├── src/
│   ├── ocr_engine.py     # PaddleOCR wrapper (ordered line extraction)
│   └── extractor.py      # structured field extraction
├── sample_data/
├── requirements.txt
└── README.md
```

## 🔐 Authentication (Google OAuth)
Optional **Sign in with Google** using Streamlit's native OIDC login
(`st.login` / `st.user`). It activates automatically when OAuth is configured:
copy `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml` and add your
Google OAuth client ID/secret. Without config, the app runs in demo mode with a
manual-email identity — so it works out of the box for portfolio demos.

## 💎 Monetization (freemium SaaS)
Built-in billing layer with **zero paid dependency** — runs entirely on free,
open-source OCR, so there's no per-invoice cost to you:
- **Free**: 15 invoices/month · RapidOCR · JSON/CSV
- **Pro (₹499/mo)**: 500 invoices · all engines · Excel · batch · analytics
- **Business (₹1999/mo)**: unlimited · API · integrations

Usage is tracked per user (email) in SQLite with monthly quotas. Payments use
**Razorpay** (free to set up, small fee only per successful payment) — set
`RAZORPAY_PAYMENT_LINK_PRO` / `RAZORPAY_PAYMENT_LINK_BUSINESS` (or API keys) to
enable real checkout; until then upgrade buttons run in demo mode.

## 🛣️ Roadmap / Ideas to extend
- [ ] Replace regex heuristics with an **LLM** (e.g. extract JSON with a prompt) for messy invoices
- [ ] Add a **layout model** (LayoutLMv3 / Donut) for key-value extraction
- [ ] Batch mode: process a folder of invoices → single CSV
- [ ] Deploy on **Streamlit Cloud / HuggingFace Spaces**
- [ ] Add accuracy evaluation on a labelled test set

## 📝 Notes
Built as an end-to-end ML/CV project: data → OCR → NLP extraction → product UI → export.
```
```
