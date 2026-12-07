"""
Optional LLM-based extraction.

For messy / unusual invoices where regex heuristics struggle, we can hand the raw
OCR text to an LLM and ask for structured JSON. This is fully optional: if no API
key is configured, the app silently falls back to the rule-based extractor.

Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / LLM_MODEL) to enable.
"""
from __future__ import annotations

import os
import json
from typing import Optional

from .extractor import Invoice, LineItem

SYSTEM = (
    "You are an invoice parser. Extract fields from the OCR text and return ONLY "
    "valid JSON with keys: vendor_name, invoice_number, invoice_date (YYYY-MM-DD), "
    "due_date (YYYY-MM-DD), gstin, currency, subtotal (number), tax (number), "
    "total_amount (number), line_items (list of {description, amount}). "
    "Use null for anything missing. No commentary."
)


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def parse_invoice_llm(text: str) -> Optional[Invoice]:
    """Return an Invoice parsed by an LLM, or None if unavailable/failed."""
    if not llm_available():
        return None
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text[:6000]},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        items = [LineItem(description=str(it.get("description", "")),
                          amount=_f(it.get("amount")))
                 for it in (data.get("line_items") or [])]
        return Invoice(
            vendor_name=data.get("vendor_name"),
            invoice_number=data.get("invoice_number"),
            invoice_date=data.get("invoice_date"),
            due_date=data.get("due_date"),
            gstin=data.get("gstin"),
            currency=data.get("currency"),
            subtotal=_f(data.get("subtotal")),
            tax=_f(data.get("tax")),
            total_amount=_f(data.get("total_amount")),
            line_items=items,
        )
    except Exception:
        return None


def _f(v):
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return None
