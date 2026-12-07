"""
Validation & anomaly / fraud checks for parsed invoices.

Turns raw extraction into *trustworthy* data by verifying it:
  - GSTIN checksum (official 15-char mod-36 algorithm)
  - arithmetic consistency: subtotal + tax ≈ total
  - sanity checks on dates & amounts
  - low-confidence "needs human review" flags
This "validation layer" is what separates a toy OCR demo from something that
could actually sit in a finance workflow.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List

_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def verify_gstin(gstin: str | None) -> bool:
    """Validate a GSTIN using its mod-36 check-digit algorithm."""
    if not gstin or len(gstin) != 15:
        return False
    gstin = gstin.upper()
    try:
        total = 0
        for i, ch in enumerate(gstin[:14]):
            cp = _GST_CHARS.index(ch)
            factor = 2 if i % 2 else 1
            prod = cp * factor
            total += prod // 36 + prod % 36
        check = (36 - (total % 36)) % 36
        return _GST_CHARS[check] == gstin[14]
    except ValueError:
        return False


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def validate(invoice: Dict, avg_conf: float = 1.0,
             seen_invoice_numbers: List[str] | None = None) -> Dict:
    """Return a report: checks[], flags[], status, review_needed."""
    checks: List[Dict] = []
    flags: List[str] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # 1. GSTIN checksum
    g = invoice.get("gstin")
    if g:
        ok = verify_gstin(g)
        add("GSTIN checksum", ok, g if ok else f"{g} — invalid checksum")
        if not ok:
            flags.append("Invalid GSTIN checksum")
    else:
        add("GSTIN present", False, "not found")

    # 2. Arithmetic: subtotal + tax ≈ total
    sub, tax, tot = _num(invoice.get("subtotal")), _num(invoice.get("tax")), _num(invoice.get("total_amount"))
    if sub is not None and tax is not None and tot is not None:
        diff = abs((sub + tax) - tot)
        ok = diff <= max(1.0, tot * 0.01)
        add("Subtotal + Tax = Total", ok, f"{sub} + {tax} = {sub+tax} vs {tot}")
        if not ok:
            flags.append(f"Totals don't add up (off by {diff:.2f})")
    else:
        add("Amount math", False, "missing subtotal/tax/total")

    # 3. Line items sum vs subtotal
    items = invoice.get("line_items") or []
    if items and sub is not None:
        s = sum(_num(it.get("amount")) or 0 for it in items)
        ok = abs(s - sub) <= max(1.0, sub * 0.02)
        add("Line items = Subtotal", ok, f"Σ items {s:.2f} vs subtotal {sub}")
        if not ok:
            flags.append("Line items don't match subtotal")

    # 4. Date sanity
    d = invoice.get("invoice_date")
    if d:
        try:
            dt = datetime.strptime(d, "%Y-%m-%d")
            future = dt > datetime.now()
            add("Invoice date valid", not future, d + (" (future!)" if future else ""))
            if future:
                flags.append("Invoice date is in the future")
        except ValueError:
            add("Invoice date valid", False, f"unparsed: {d}")

    # 5. Duplicate invoice number
    inv_no = invoice.get("invoice_number")
    if inv_no and seen_invoice_numbers and inv_no in seen_invoice_numbers:
        add("Unique invoice number", False, f"duplicate: {inv_no}")
        flags.append(f"Duplicate invoice number: {inv_no}")
    elif inv_no:
        add("Unique invoice number", True, inv_no)

    # 6. OCR confidence
    low = avg_conf < 0.80
    add("OCR confidence OK", not low, f"avg {avg_conf:.2f}")
    if low:
        flags.append("Low OCR confidence — verify manually")

    passed = sum(1 for c in checks if c["ok"])
    total_checks = len(checks)
    review_needed = bool(flags)
    status = "ok" if not flags else ("warning" if len(flags) <= 1 else "review")

    return {
        "checks": checks,
        "flags": flags,
        "passed": passed,
        "total": total_checks,
        "score": round(passed / total_checks, 2) if total_checks else 0.0,
        "status": status,
        "review_needed": review_needed,
    }
