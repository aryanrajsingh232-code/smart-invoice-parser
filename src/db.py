"""
Lightweight SQLite store for parsed invoices.

Gives the app a persistent "history" and powers the analytics dashboard.
No external DB needed — a single file `invoices.db` is created alongside the app,
which keeps deployment trivial.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "invoices.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS invoices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                source_file TEXT,
                vendor_name TEXT,
                invoice_number TEXT,
                invoice_date TEXT,
                due_date TEXT,
                gstin TEXT,
                currency TEXT,
                subtotal REAL,
                tax REAL,
                total_amount REAL,
                status TEXT,
                flags TEXT,
                line_items TEXT
            )
            """
        )
        # per-user billing: plan + monthly usage
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                plan TEXT DEFAULT 'free',
                created_at TEXT
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS usage (
                email TEXT,
                month TEXT,
                count INTEGER DEFAULT 0,
                PRIMARY KEY (email, month)
            )
            """
        )


def save_invoice(inv: Dict, source_file: str = "", status: str = "",
                 flags: Optional[List[str]] = None) -> int:
    init_db()
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO invoices
               (created_at, source_file, vendor_name, invoice_number, invoice_date,
                due_date, gstin, currency, subtotal, tax, total_amount, status,
                flags, line_items)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now().isoformat(timespec="seconds"),
                source_file,
                inv.get("vendor_name"), inv.get("invoice_number"),
                inv.get("invoice_date"), inv.get("due_date"), inv.get("gstin"),
                inv.get("currency"), inv.get("subtotal"), inv.get("tax"),
                inv.get("total_amount"), status,
                json.dumps(flags or []),
                json.dumps(inv.get("line_items") or []),
            ),
        )
        return cur.lastrowid


def list_invoices(search: str = "") -> List[Dict]:
    init_db()
    q = "SELECT * FROM invoices"
    params: tuple = ()
    if search:
        q += (" WHERE vendor_name LIKE ? OR invoice_number LIKE ? OR gstin LIKE ?")
        like = f"%{search}%"
        params = (like, like, like)
    q += " ORDER BY id DESC"
    with _conn() as c:
        return [dict(r) for r in c.execute(q, params).fetchall()]


def existing_invoice_numbers() -> List[str]:
    init_db()
    with _conn() as c:
        return [r[0] for r in c.execute(
            "SELECT invoice_number FROM invoices WHERE invoice_number IS NOT NULL"
        ).fetchall()]


def clear_all():
    init_db()
    with _conn() as c:
        c.execute("DELETE FROM invoices")


def stats() -> Dict:
    init_db()
    with _conn() as c:
        row = c.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(total_amount),0) total, "
            "COALESCE(SUM(tax),0) tax FROM invoices"
        ).fetchone()
        return {"count": row["n"], "total": row["total"], "tax": row["tax"]}


# ───────────────────────────────────────────────────────── billing / usage ──
def _this_month() -> str:
    return datetime.now().strftime("%Y-%m")


def get_plan(email: str) -> str:
    init_db()
    with _conn() as c:
        c.execute("INSERT OR IGNORE INTO users (email, plan, created_at) VALUES (?,?,?)",
                  (email, "free", datetime.now().isoformat(timespec="seconds")))
        row = c.execute("SELECT plan FROM users WHERE email=?", (email,)).fetchone()
        return row["plan"] if row else "free"


def set_plan(email: str, plan: str):
    init_db()
    with _conn() as c:
        c.execute("INSERT INTO users (email, plan, created_at) VALUES (?,?,?) "
                  "ON CONFLICT(email) DO UPDATE SET plan=excluded.plan",
                  (email, plan, datetime.now().isoformat(timespec="seconds")))


def get_usage(email: str) -> int:
    init_db()
    with _conn() as c:
        row = c.execute("SELECT count FROM usage WHERE email=? AND month=?",
                        (email, _this_month())).fetchone()
        return row["count"] if row else 0


def add_usage(email: str, n: int = 1):
    init_db()
    with _conn() as c:
        c.execute(
            "INSERT INTO usage (email, month, count) VALUES (?,?,?) "
            "ON CONFLICT(email, month) DO UPDATE SET count = count + ?",
            (email, _this_month(), n, n),
        )
