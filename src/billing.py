"""
Billing & monetization layer for InvoiceIQ.

Implements a simple **freemium SaaS** model:
  - Free     : limited invoices / month
  - Pro      : more volume + all engines + priority
  - Business : unlimited + API + integrations

Usage is tracked per user (identified by email) in the SQLite DB. Payments use
**Razorpay** (India-friendly): set RAZORPAY_PAYMENT_LINK_PRO / _BUSINESS to your
hosted payment-link URLs, or RAZORPAY_KEY_ID + RAZORPAY_KEY_SECRET to auto-create
links via the API. Without keys, the UI shows the pricing but buttons are demo.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class Plan:
    key: str
    name: str
    price_inr: int          # per month
    monthly_quota: int      # invoices/month (-1 = unlimited)
    engines: str            # which engines
    features: list
    highlight: bool = False


PLANS: Dict[str, Plan] = {
    "free": Plan(
        key="free", name="Free", price_inr=0, monthly_quota=15,
        engines="RapidOCR",
        features=["15 invoices / month", "RapidOCR engine", "JSON / CSV export",
                  "Validation & fraud checks", "Invoice history"],
    ),
    "pro": Plan(
        key="pro", name="Pro", price_inr=499, monthly_quota=500,
        engines="All OCR engines",
        features=["500 invoices / month", "All engines (Paddle, EasyOCR, GOT handwriting)",
                  "Excel export + Analytics", "Batch processing", "Priority support"],
        highlight=True,
    ),
    "business": Plan(
        key="business", name="Business", price_inr=1999, monthly_quota=-1,
        engines="All + API",
        features=["Unlimited invoices", "REST API access", "Tally / Zoho export",
                  "Multi-user team", "Dedicated support"],
    ),
}


def plan(key: str) -> Plan:
    return PLANS.get(key, PLANS["free"])


def enforce_quota() -> bool:
    """Quota limits are OFF by default so the public/portfolio demo is fully usable.
    Flip BILLING_ENFORCE=1 (env) once you have real paying customers."""
    return os.getenv("BILLING_ENFORCE", "0") == "1"


def can_process(plan_key: str, used_this_month: int) -> bool:
    if not enforce_quota():
        return True  # demo mode: never block anyone
    q = plan(plan_key).monthly_quota
    return q < 0 or used_this_month < q


def remaining(plan_key: str, used_this_month: int) -> str:
    q = plan(plan_key).monthly_quota
    if q < 0:
        return "Unlimited"
    return f"{max(0, q - used_this_month)} left"


def payment_link(plan_key: str, email: str = "") -> Optional[str]:
    """Return a Razorpay payment link for a plan, or None if not configured."""
    # 1. explicit hosted payment links (simplest)
    env_map = {"pro": "RAZORPAY_PAYMENT_LINK_PRO",
               "business": "RAZORPAY_PAYMENT_LINK_BUSINESS"}
    url = os.getenv(env_map.get(plan_key, ""))
    if url:
        return url

    # 2. auto-create via Razorpay API if keys are present
    kid, ksec = os.getenv("RAZORPAY_KEY_ID"), os.getenv("RAZORPAY_KEY_SECRET")
    if kid and ksec:
        try:
            import razorpay
            client = razorpay.Client(auth=(kid, ksec))
            p = plan(plan_key)
            link = client.payment_link.create({
                "amount": p.price_inr * 100,
                "currency": "INR",
                "description": f"InvoiceIQ {p.name} plan",
                "customer": {"email": email} if email else {},
                "notify": {"email": bool(email)},
                "reminder_enable": True,
            })
            return link.get("short_url")
        except Exception:
            return None
    return None
