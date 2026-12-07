"""
Invoice field extractor.

Takes raw OCR text and pulls out structured fields using a mix of regex,
keyword anchoring and simple heuristics. This is the part that turns "a wall of
text" into useful, queryable data -- the bit interviewers actually care about.

Extracted fields:
    vendor_name, invoice_number, invoice_date, due_date,
    gstin, subtotal, tax, total_amount, currency, line_items[]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional, Dict, Any


# ---------------------------------------------------------------- patterns ----
AMOUNT = r"[₹$€£]?\s*[\d,]+(?:\.\d{1,2})?"

# GSTIN = 2 state + 10 PAN + 1 entity + 'Z' + 1 check char = 15 chars
GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z])\b")
# Require the no/number/# keyword and a digit in the captured value so that
# plain "TAX INVOICE" headings don't get mistaken for an invoice number.
INV_NO_RE = re.compile(
    r"(?:invoice|inv|bill)\s*(?:no\.?|number|#)\s*[:#\-]?\s*([A-Za-z0-9/\-]*\d[A-Za-z0-9/\-]*)",
    re.I,
)
DATE_RE = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
    r"|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4})\b"
)
CURRENCY_MAP = {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP",
                "rs": "INR", "inr": "INR", "usd": "USD"}

TOTAL_KEYS = ["grand total", "total amount", "amount due", "balance due",
              "net payable", "total payable", "total"]
SUBTOTAL_KEYS = ["sub total", "subtotal", "sub-total", "taxable value"]
TAX_KEYS = ["gst", "tax", "igst", "cgst", "sgst", "vat"]


@dataclass
class LineItem:
    description: str
    amount: Optional[float] = None


@dataclass
class Invoice:
    vendor_name: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    gstin: Optional[str] = None
    currency: Optional[str] = None
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total_amount: Optional[float] = None
    line_items: List[LineItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# ------------------------------------------------------------- helpers --------
def _to_float(s: str) -> Optional[float]:
    if not s:
        return None
    s = re.sub(r"[^\d.]", "", s.replace(",", ""))
    try:
        return round(float(s), 2) if s else None
    except ValueError:
        return None


def _find_amount(line: str) -> Optional[float]:
    m = re.findall(AMOUNT, line)
    return _to_float(m[-1]) if m else None


def _normalize_date(raw: str) -> str:
    fmts = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%Y/%m/%d",
            "%d/%m/%y", "%d-%m-%y", "%d %b %Y", "%d %B %Y",
            "%b %d %Y", "%B %d %Y", "%b %d, %Y", "%B %d, %Y"]
    cleaned = raw.replace(",", "")
    for f in fmts:
        try:
            return datetime.strptime(cleaned, f).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw  # keep original if we can't parse


# ------------------------------------------------------------- extractor ------
def parse_invoice(text: str) -> Invoice:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    low = text.lower()
    inv = Invoice()

    # --- vendor name: first "meaningful" line near the top ----------------
    for l in lines[:6]:
        if len(l) >= 3 and not DATE_RE.search(l) and not re.fullmatch(r"[\d\W]+", l):
            inv.vendor_name = l
            break

    # --- GSTIN ------------------------------------------------------------
    g = GSTIN_RE.search(text.upper())
    if g:
        inv.gstin = g.group(1)

    # --- invoice number ---------------------------------------------------
    m = INV_NO_RE.search(text)
    if m:
        inv.invoice_number = m.group(1).strip(":#- ")

    # --- currency ---------------------------------------------------------
    for sym, code in CURRENCY_MAP.items():
        if sym in low or sym in text:
            inv.currency = code
            break

    # --- dates (first = invoice date, "due" keyword = due date) -----------
    dates = DATE_RE.findall(text)
    if dates:
        inv.invoice_date = _normalize_date(dates[0])
    for l in lines:
        if "due" in l.lower():
            d = DATE_RE.search(l)
            if d:
                inv.due_date = _normalize_date(d.group(1))

    # --- amounts: scan keyword-anchored lines -----------------------------
    def grab(keys, lines, exclude=()):
        best = None
        for l in lines:
            ll = l.lower()
            if any(x in ll for x in exclude):
                continue
            if any(k in ll for k in keys):
                amt = _find_amount(l)
                if amt is not None:
                    best = amt  # last match wins (totals usually at bottom)
        return best

    # exclude "sub" so "Subtotal" doesn't get picked up as the grand total
    inv.total_amount = grab(TOTAL_KEYS, lines, exclude=("sub",))
    inv.subtotal = grab(SUBTOTAL_KEYS, lines)
    inv.tax = grab(TAX_KEYS, lines)

    # --- line items: only scan the table region ---------------------------
    # Start after a header row ("...description...amount/qty/price...") and stop
    # at the first totals/subtotal/tax row. This avoids picking up addresses,
    # pincodes and footer text as fake line items.
    header_kw = ("description", "item", "particular", "hsn", "qty", "quantity")
    stop_kw = tuple(TOTAL_KEYS + SUBTOTAL_KEYS + TAX_KEYS)
    currency_words = re.compile(r"\b(?:rs|inr|usd|eur|gbp)\b\.?", re.I)

    start = 0
    for i, l in enumerate(lines):
        ll = l.lower()
        if "amount" in ll or "price" in ll or "rate" in ll:
            if any(k in ll for k in header_kw):
                start = i + 1
                break

    for l in lines[start:]:
        ll = l.lower()
        if any(k in ll for k in stop_kw):
            break
        amt = _find_amount(l)
        desc = re.sub(AMOUNT, "", l)
        desc = currency_words.sub("", desc).strip(" -:|₹$€£")
        if amt is not None and len(desc) >= 3:
            inv.line_items.append(LineItem(description=desc, amount=amt))

    return inv
