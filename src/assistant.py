"""
IQ Assistant — a lightweight in-app support chatbot.

Answers two kinds of questions with NO API key required:
  1. "How do I ..." / product help (engines, features, formats)
  2. Data questions about stored invoices ("total spend?", "how many invoices?",
     "show bills from TechNova", "biggest invoice?")

If OPENAI_API_KEY is set, unmatched questions are routed to an LLM (with the
invoice data as context) for a smarter answer; otherwise a helpful fallback is
returned.
"""
from __future__ import annotations

import re
from typing import List, Dict

from . import db

GREETING = (
    "👋 Hi! I'm **IQ**, your invoice assistant. Ask me things like:\n"
    "- *Which engine should I use for a handwritten bill?*\n"
    "- *What's my total spend?*\n"
    "- *Show invoices from TechNova*\n"
    "- *How many invoices are flagged?*\n"
    "- *How do I export to Excel?*"
)

# ---------------------------------------------------------------- help FAQ ----
_FAQ = [
    (("handwrit", "cursive"),
     "✍️ For **handwritten / cursive** notes & receipts, use **GOT-OCR** — a "
     "transformer model built for messy handwriting. Pick it from the sidebar."),
    (("noisy", "scan", "blurry", "skew", "table"),
     "🎯 For **noisy scans, skewed images or tables**, use **PaddleOCR** — it's "
     "the most accurate on tough documents."),
    (("language", "hindi", "regional", "multi"),
     "🌍 For **regional languages / mixed scripts**, use **EasyOCR** (80+ languages)."),
    (("fast", "speed", "bulk", "quick", "which engine", "best engine", "default"),
     "⚡ For **speed and clean printed bills**, use **RapidOCR** (the default). "
     "Start here; switch engines only if results look wrong."),
    (("excel", "csv", "json", "export", "download"),
     "📥 After parsing, scroll down for **JSON / CSV / Excel** download buttons. "
     "The **Batch** tab exports all processed invoices into one Excel file."),
    (("pdf",),
     "📑 Yes! Upload a **PDF** directly — each page is rendered and parsed. "
     "Multi-page PDFs show a page selector."),
    (("batch", "multiple", "many"),
     "📦 Use the **Batch** tab to upload many invoices/PDFs at once → a combined, "
     "validated table + Excel/CSV export, all auto-saved to history."),
    (("history", "saved", "stored", "database"),
     "🗂️ Every parsed invoice is saved to a local **SQLite** DB. Browse & search "
     "them in the **History** tab."),
    (("analytic", "chart", "graph", "dashboard", "trend"),
     "📈 The **Analytics** tab shows spend-by-vendor, monthly trends and status "
     "breakdowns across all stored invoices."),
    (("gstin", "validation", "fraud", "duplicate", "check"),
     "✅ Each invoice is validated: GSTIN checksum, subtotal+tax=total math, "
     "duplicate-invoice detection and low-confidence flags. See the validation "
     "report under the extracted fields."),
    (("box", "visuali", "highlight"),
     "👁️ Toggle **Show OCR boxes** in the sidebar to see numbered detection boxes "
     "on the document (green = high confidence, red = low)."),
    (("deploy", "host", "cloud", "live"),
     "🚀 See **DEPLOY.md** — push to GitHub and deploy free on Streamlit Cloud. "
     "RapidOCR is the default so it runs well on free tiers."),
    (("hello", "hi", "hey", "help", "support"),
     GREETING),
]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------ data queries ----
def _answer_data(q: str) -> str | None:
    rows = db.list_invoices()
    if not rows:
        if any(w in q for w in ("spend", "total", "invoice", "bill", "flag", "tax")):
            return "You have no stored invoices yet. Parse one in the 🚀 Parse tab first."
        return None

    totals = [_num(r.get("total_amount")) for r in rows if _num(r.get("total_amount")) is not None]

    if "how many" in q or "number of" in q or "count" in q:
        return f"🧾 You have **{len(rows)}** invoices stored."

    if "flag" in q or "review" in q or "fraud" in q:
        flagged = [r for r in rows if r.get("status") and r["status"] != "ok"]
        return f"🚩 **{len(flagged)}** of {len(rows)} invoices are flagged for review."

    if "tax" in q:
        taxes = [_num(r.get("tax")) or 0 for r in rows]
        return f"🧮 Total tax across stored invoices: **{sum(taxes):,.2f}**."

    if any(w in q for w in ("spend", "total", "sum", "amount")):
        return (f"💰 Total spend across **{len(rows)}** invoices: "
                f"**{sum(totals):,.2f}**." if totals else "No totals recorded yet.")

    if any(w in q for w in ("biggest", "largest", "highest", "max")):
        if totals:
            top = max(rows, key=lambda r: _num(r.get("total_amount")) or 0)
            return (f"🔝 Biggest invoice: **{top.get('vendor_name') or 'Unknown'}** — "
                    f"{top.get('total_amount')} ({top.get('invoice_number') or 'n/a'}).")

    # "show / from <vendor>" search
    m = (re.search(r"(?:from|by|vendor|of)\s+([a-zA-Z0-9&.\- ]{2,})", q)
         or re.search(r"(?:show|find|search|list)\s+([a-zA-Z0-9&.\- ]{2,})", q))
    if m:
        term = m.group(1).strip().rstrip("?.! ")
        # drop filler words so "show invoices from X" -> "X"
        for filler in ("invoices", "invoice", "bills", "bill", "all", "me", "from", "the"):
            term = re.sub(rf"^{filler}\s+|\s+{filler}$", " ", term, flags=re.I).strip()
        hits = db.list_invoices(term)
        if hits:
            lines = "\n".join(
                f"- {h.get('vendor_name') or '—'} · {h.get('invoice_number') or '—'} · "
                f"{h.get('total_amount') or '—'} · {h.get('invoice_date') or '—'}"
                for h in hits[:8]
            )
            return f"🔍 Found **{len(hits)}** invoice(s) matching *{term}*:\n{lines}"
        return f"No invoices found matching *{term}*."
    return None


# ------------------------------------------------------------------ router ----
def answer(question: str) -> str:
    q = question.lower().strip()

    # 1. data questions
    data = _answer_data(q)
    if data:
        return data

    # 2. FAQ keyword match
    for keys, resp in _FAQ:
        if any(k in q for k in keys):
            return resp

    # 3. optional LLM fallback
    try:
        from .llm_extract import llm_available
        if llm_available():
            import os
            from openai import OpenAI
            rows = db.list_invoices()
            ctx = "\n".join(
                f"{r.get('vendor_name')}|{r.get('invoice_number')}|{r.get('total_amount')}|{r.get('status')}"
                for r in rows[:50]
            )
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                            base_url=os.getenv("OPENAI_BASE_URL") or None)
            resp = client.chat.completions.create(
                model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content":
                     "You are IQ, the InvoiceIQ support assistant. Answer briefly. "
                     "Stored invoices (vendor|number|total|status):\n" + ctx},
                    {"role": "user", "content": question},
                ],
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
    except Exception:
        pass

    return ("🤔 I'm not sure about that. Try asking about **engines** (which to use), "
            "**exporting**, **history/analytics**, or your invoice **totals / vendors**. "
            "Type *help* to see examples.")
