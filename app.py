"""
Smart Invoice / Receipt Parser  📄→📊
Multi-engine OCR + rule-based (or LLM) extraction → validated, stored, analysed,
downloadable data. Images & PDFs, box visualization, batch, history & analytics.

Run:  streamlit run app.py
"""
import io
import json
import time

import pandas as pd
import streamlit as st

from src.ocr_engine import extract_text_lines, run_with_stats, list_engines
from src.extractor import parse_invoice
from src.utils import load_images, draw_boxes, preprocess, make_iq_avatar
from src.validate import validate
from src.assistant import answer as iq_answer, GREETING
from src.llm_extract import parse_invoice_llm, llm_available
from src import db, billing

UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "webp", "tiff", "pdf"]

st.set_page_config(page_title="InvoiceIQ — Smart Invoice Parser", page_icon="🧾",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      #MainMenu, footer {visibility: hidden;}
      .block-container {padding-top: 2.1rem; max-width: 1250px;}
      .topbrand {text-align:center; margin:0 0 1rem;}
      .topbrand .tname {font-size:2.7rem; font-weight:900; letter-spacing:-1px;
        font-family:'Trebuchet MS',sans-serif;
        background:linear-gradient(90deg,#8E7BFF,#00CEC9);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
        background-clip:text;}
      .topbrand .tname .iq {-webkit-text-fill-color:#00CEC9;}
      .topbrand .tsub {color:#8a90a6; font-size:.9rem; letter-spacing:4px;
        text-transform:uppercase; margin-top:.1rem;}
      .hero {background:linear-gradient(135deg,#6C5CE7 0%,#8E7BFF 50%,#00CEC9 100%);
        padding:1.6rem 2rem; border-radius:18px; margin-bottom:1.2rem;
        box-shadow:0 10px 30px rgba(108,92,231,.25);
        display:flex; align-items:center; gap:1.1rem;}
      .logo-badge {background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.35);
        border-radius:16px; padding:.5rem; display:flex; backdrop-filter:blur(4px);}
      .brand {display:flex; flex-direction:column;}
      .brand .name {color:#fff; font-size:2.1rem; font-weight:900; letter-spacing:-.5px;
        line-height:1; font-family:'Trebuchet MS',sans-serif;}
      .brand .name .iq {color:#0E1117; background:#fff; padding:0 .28rem; border-radius:7px;
        margin-left:.12rem;}
      .brand .tag {color:#f1effe; margin-top:.45rem; font-size:.95rem; font-weight:500;}
      .brand .dotgrid {margin-left:.4rem; font-size:.7rem; color:#d7d0ff; letter-spacing:3px;}
      .hero h1 {color:#fff; margin:0; font-size:1.95rem; font-weight:800;}
      .hero p {color:#f1effe; margin:.35rem 0 0; font-size:1rem;}
      .metric-card {background:linear-gradient(135deg,#1e2130,#262a3d);
        border:1px solid #333; border-radius:14px; padding:1rem 1.2rem; text-align:center;}
      .metric-card .label {color:#9aa0b4; font-size:.76rem; text-transform:uppercase; letter-spacing:.05em;}
      .metric-card .value {color:#fff; font-size:1.45rem; font-weight:800; margin-top:.25rem;}
      .note-wrap {display:flex; gap:.8rem; margin:0 0 1.1rem; flex-wrap:wrap;}
      .note {flex:1; min-width:220px; background:#1A1D29; border:1px solid #2a2e3e;
        border-left:4px solid #6C5CE7; border-radius:12px; padding:.8rem 1rem;}
      .note h4 {margin:0 0 .3rem; font-size:.98rem; color:#fff;}
      .note p {margin:0; font-size:.83rem; color:#aeb3c6; line-height:1.4;}
      .note.fast {border-left-color:#00CEC9;}
      .note.acc {border-left-color:#6C5CE7;}
      .note.lang {border-left-color:#f1c40f;}
      .note.hand {border-left-color:#ff6b9d;}
      .pill {display:inline-block; padding:.25rem .7rem; border-radius:20px; font-size:.82rem;
        font-weight:700; margin:.15rem;}
      .ok {background:#0b3d2e; color:#2ecc71; border:1px solid #1e7a53;}
      .warn {background:#4a3b0b; color:#f1c40f; border:1px solid #8a6d10;}
      .bad {background:#4a1414; color:#ff6b6b; border:1px solid #8a2020;}
      .stDownloadButton button, .stButton button {border-radius:10px; font-weight:600;}
      [data-testid="stFileUploader"] {border:2px dashed #6C5CE7; border-radius:14px; padding:.6rem;}
      h2,h3 {font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)

LOGO_SVG = """
<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="12" y="6" width="34" height="46" rx="5" fill="#ffffff"/>
  <rect x="18" y="14" width="22" height="3" rx="1.5" fill="#8E7BFF"/>
  <rect x="18" y="21" width="22" height="3" rx="1.5" fill="#C8BEFF"/>
  <rect x="18" y="28" width="14" height="3" rx="1.5" fill="#C8BEFF"/>
  <!-- scan line -->
  <rect x="8" y="33" width="42" height="4" rx="2" fill="#00CEC9"/>
  <!-- check badge -->
  <circle cx="46" cy="46" r="13" fill="#00CEC9" stroke="#ffffff" stroke-width="2.5"/>
  <path d="M40 46 L44.5 50.5 L53 41.5" stroke="#0E1117" stroke-width="3.4"
        stroke-linecap="round" stroke-linejoin="round" fill="none"/>
</svg>
"""

st.markdown(
    """<div class="topbrand">
      <div class="tname">Invoice<span class="iq">IQ</span></div>
      <div class="tsub">Smart Invoice & Receipt Intelligence</div>
    </div>""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""<div class="hero">
      <div class="logo-badge">{LOGO_SVG}</div>
      <div class="brand">
        <div class="name">Invoice<span class="iq">IQ</span>
          <span class="dotgrid">■■■</span></div>
        <div class="tag">OCR · validation · fraud checks · history · analytics — smart document AI</div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

ENGINES = list_engines() or ["PaddleOCR"]
default_idx = ENGINES.index("RapidOCR") if "RapidOCR" in ENGINES else 0


# ─── Google authentication (optional — enabled only when OAuth is configured) ───
def _auth_enabled() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:
        return False


AUTH_ENABLED = _auth_enabled()


# ─── First-visit welcome popup: how to pick the right OCR engine ───
@st.dialog("👋 Welcome to InvoiceIQ — pick the right engine")
def _welcome():
    st.markdown("For the **best results**, choose your OCR engine based on the document:")
    st.markdown(
        "| Your document | Use this engine |\n|---|---|\n"
        "| 🧾 Clean / printed bills, fast & bulk | **⚡ RapidOCR** *(default)* |\n"
        "| 📄 Noisy scans, skewed, tables, small text | **🎯 PaddleOCR** |\n"
        "| 🌍 Regional languages / mixed scripts | **🌍 EasyOCR** |\n"
        "| ✍️ Handwritten / cursive notes & receipts | **✍️ GOT-OCR** |\n"
    )
    st.info("💡 Tip: start with **RapidOCR** for speed. If fields look wrong, switch to "
            "**PaddleOCR** (messy scans) or **GOT-OCR** (handwriting) from the sidebar ←")
    st.caption("You can change the engine anytime in the left sidebar.")
    if st.button("Got it — let's go 🚀", type="primary", use_container_width=True):
        st.session_state["welcomed"] = True
        st.rerun()


if not st.session_state.get("welcomed", False):
    _welcome()


# ─── Engine guidance notes (main page, only for installed engines) ───
ENGINE_CARDS = {
    "RapidOCR": ("fast", "⚡ RapidOCR — for speed",
                 "Lightweight, ~1s per invoice. Use for <b>clean, printed bills</b> "
                 "and <b>bulk/batch</b> processing. Default & cloud-friendly."),
    "PaddleOCR": ("acc", "🎯 PaddleOCR — for accuracy",
                  "Handles <b>noisy scans, skew, tables & small dense text</b> best. "
                  "Slower & heavier — use when accuracy matters more than speed."),
    "EasyOCR": ("lang", "🌍 EasyOCR — for languages",
                "Good for <b>regional scripts</b> and handwriting-like text. "
                "Medium speed (torch-based)."),
    "GOT-OCR (handwriting)": ("hand", "✍️ GOT-OCR — for handwriting",
                "Transformer model that reads <b>handwritten / messy cursive</b> notes "
                "& receipts. Slowest (CPU) but best on handwriting."),
}
_cards = "".join(
    f'<div class="note {cls}"><h4>{title}</h4><p>{desc}</p></div>'
    for eng, (cls, title, desc) in ENGINE_CARDS.items() if eng in ENGINES
)
st.markdown(
    f"""<div class="note-wrap">{_cards}</div>
    <p style="color:#8a90a6; font-size:.82rem; margin:-.4rem 0 1rem;">
    💡 Tip: run <b>RapidOCR</b> first; if fields look wrong, try <b>PaddleOCR</b>
    (noisy scans) or <b>GOT-OCR</b> (handwriting). Pick the engine from the sidebar ←</p>
    """,
    unsafe_allow_html=True,
)

# Per-engine guidance shown under the selector.
ENGINE_NOTES = {
    "RapidOCR": ("⚡ **Fast** — lightweight ONNX, ~1s/invoice. "
                 "Best for **clean, printed** bills & quick/bulk processing. "
                 "Cloud-friendly (default)."),
    "PaddleOCR": ("🎯 **Most accurate** — handles **noisy scans, skew, small/dense "
                  "text & tables** best. Slower + heavier; first run loads models. "
                  "Use when accuracy matters more than speed."),
    "EasyOCR": ("🌍 **Multi-language** — good for **regional scripts** & handwriting-ish "
                "text. Torch-based, medium speed."),
    "GOT-OCR (handwriting)": ("✍️ **Handwriting specialist** — transformer model for "
                "**handwritten / cursive** notes & receipts. Slowest on CPU but most "
                "accurate on handwriting. First run loads a ~1.4GB model."),
}

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    engine = st.selectbox("OCR Engine", ENGINES, index=default_idx)
    st.caption(ENGINE_NOTES.get(engine, ""))
    use_llm = st.toggle("🤖 LLM extraction", value=False,
                        help="Use an LLM for messy invoices (needs OPENAI_API_KEY).")
    if use_llm and not llm_available():
        st.warning("No OPENAI_API_KEY set — falling back to rule-based.")
    st.markdown("**Preprocessing**")
    pp_gray = st.checkbox("Grayscale", value=False)
    pp_contrast = st.checkbox("Auto-contrast", value=False)
    pp_upscale = st.checkbox("Upscale small", value=False)
    show_boxes = st.toggle("Show OCR boxes", value=True)
    auto_save = st.toggle("Auto-save to history", value=True)
    st.divider()
    # ── User identity + plan / usage (freemium) ──
    st.markdown("### 👤 Account")
    if AUTH_ENABLED and getattr(st.user, "is_logged_in", False):
        # Signed in with Google
        name = getattr(st.user, "name", "") or getattr(st.user, "email", "User")
        user_email = getattr(st.user, "email", "user@google.com")
        pic = getattr(st.user, "picture", None)
        ca, cb = st.columns([1, 3])
        if pic:
            ca.image(pic, width=42)
        cb.markdown(f"**{name}**  \n<span style='font-size:.78rem;color:#9aa0b4'>{user_email}</span>",
                    unsafe_allow_html=True)
        if st.button("🚪  Log out", use_container_width=True):
            st.logout()
    elif AUTH_ENABLED:
        # Auth configured but not logged in
        st.caption("Sign in to save your invoices & plan.")
        if st.button("🔑  Sign in with Google", type="primary", use_container_width=True):
            st.login("google")
        user_email = "guest@invoiceiq.app"
    else:
        # Demo mode: no OAuth configured → manual email
        email = st.text_input("Your email", value=st.session_state.get("email", ""),
                              placeholder="you@example.com", key="email_in")
        st.session_state["email"] = email or "guest@invoiceiq.app"
        user_email = st.session_state["email"]
        st.caption("💡 Google login activates when OAuth is configured (see secrets.toml.example).")
    user_plan = db.get_plan(user_email)
    used = db.get_usage(user_email)
    pl = billing.plan(user_plan)
    st.markdown(f"**Plan:** {pl.name}  ·  **Usage:** {used} this month")
    if pl.monthly_quota >= 0:
        st.progress(min(1.0, used / pl.monthly_quota) if pl.monthly_quota else 0.0,
                    text=f"{billing.remaining(user_plan, used)} of {pl.monthly_quota}")
    else:
        st.caption("♾️ Unlimited")
    st.divider()
    s = db.stats()
    st.markdown("### 💾 Stored")
    st.caption(f"{s['count']} invoices · total {s['total']:,.0f} · tax {s['tax']:,.0f}")
    st.caption("Engines: " + ", ".join(ENGINES))


def _pp(img):
    return preprocess(img, pp_gray, pp_contrast, pp_upscale)


def metric(label, value):
    return (f"<div class='metric-card'><div class='label'>{label}</div>"
            f"<div class='value'>{value}</div></div>")


def analyze(image, source=""):
    """Full pipeline: OCR -> extract -> validate. Returns (inv, lines, secs, report)."""
    t0 = time.time()
    lines = extract_text_lines(_pp(image), engine=engine)
    text = "\n".join(t for t, _, _ in lines)
    inv_obj = None
    if use_llm and llm_available():
        inv_obj = parse_invoice_llm(text)
    if inv_obj is None:
        inv_obj = parse_invoice(text)
    inv = inv_obj.to_dict()
    confs = [c for _, c, _ in lines if c]
    avg_conf = sum(confs) / len(confs) if confs else 1.0
    report = validate(inv, avg_conf, db.existing_invoice_numbers())
    return inv, lines, round(time.time() - t0, 2), report, avg_conf


def to_excel(summary_df, items_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        summary_df.to_excel(xl, sheet_name="Invoices", index=False)
        if items_df is not None and not items_df.empty:
            items_df.to_excel(xl, sheet_name="Line Items", index=False)
    return buf.getvalue()


def status_pill(report):
    s = report["status"]
    cls = {"ok": "ok", "warning": "warn", "review": "bad"}[s]
    label = {"ok": "✅ Validated", "warning": "⚠️ Check", "review": "🚩 Needs review"}[s]
    return f"<span class='pill {cls}'>{label} · {report['passed']}/{report['total']} checks</span>"


db.init_db()
IQ_AVATAR = make_iq_avatar()


def quota_guard(n: int = 1) -> bool:
    """Return True if the user may process n more invoices, else show upgrade CTA."""
    if billing.can_process(user_plan, used):
        return True
    st.error(f"🚀 You've hit your **{billing.plan(user_plan).name}** plan limit "
             f"({billing.plan(user_plan).monthly_quota}/month). Upgrade to keep parsing.")
    link = billing.payment_link("pro", user_email)
    if link:
        st.link_button("⭐ Upgrade to Pro — ₹499/mo", link, type="primary")
    else:
        st.info("See the 💎 Pricing tab to upgrade.")
    return False


tab_parse, tab_batch, tab_history, tab_analytics, tab_compare, tab_pricing = st.tabs(
    ["🚀  Parse", "📦  Batch", "🗂️  History", "📈  Analytics", "⚖️  Compare", "💎  Pricing"]
)

# ------------------------------------------------------------------ PARSE ----
with tab_parse:
    up = st.file_uploader("Upload an invoice / receipt (image or PDF)",
                          type=UPLOAD_TYPES, key="parse_up")
    if up and quota_guard():
        db.add_usage(user_email, 1)
        images = load_images(up)
        page = 0
        if len(images) > 1:
            page = st.number_input(f"Page (1–{len(images)})", 1, len(images), 1) - 1
        image = images[page]

        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.markdown("#### 🖼️ Document")
            with st.spinner(f"Reading with {engine}…"):
                inv, lines, secs, report, avg_conf = analyze(image, up.name)
            st.image(draw_boxes(_pp(image), lines) if show_boxes else image,
                     use_container_width=True,
                     caption="Numbered boxes = detected text (green=high conf, red=low)")
        with right:
            st.markdown(status_pill(report), unsafe_allow_html=True)
            data = {k: v for k, v in inv.items() if k != "line_items"}
            items = inv["line_items"]
            filled = sum(1 for v in data.values() if v not in (None, "", []))
            cur = data.get("currency") or ""
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(metric("Total", f"{cur} {data.get('total_amount') or '—'}"), unsafe_allow_html=True)
            c2.markdown(metric("Tax", f"{cur} {data.get('tax') or '—'}"), unsafe_allow_html=True)
            c3.markdown(metric("Fields", f"{filled}/{len(data)}"), unsafe_allow_html=True)
            c4.markdown(metric("Conf", f"{avg_conf:.0%}"), unsafe_allow_html=True)
            st.write("")
            st.subheader("📋 Extracted Fields")
            st.table(pd.DataFrame(
                [(k.replace("_", " ").title(), v if v is not None else "—") for k, v in data.items()],
                columns=["Field", "Value"]))
            if items:
                st.subheader("🧾 Line Items")
                st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)

        # validation detail
        with st.expander(f"🔎 Validation report — {report['passed']}/{report['total']} passed", expanded=report["review_needed"]):
            if report["flags"]:
                for f in report["flags"]:
                    st.error(f"🚩 {f}")
            st.dataframe(pd.DataFrame(report["checks"]), use_container_width=True, hide_index=True)

        if auto_save:
            db.save_invoice(inv, up.name, report["status"], report["flags"])

        st.divider()
        jb = json.dumps({**inv, "validation": report}, indent=2, ensure_ascii=False).encode()
        cb = io.StringIO(); pd.DataFrame([data]).to_csv(cb, index=False)
        xb = to_excel(pd.DataFrame([data]), pd.DataFrame(inv["line_items"]))
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("⬇️  JSON", jb, "invoice.json", "application/json", use_container_width=True)
        d2.download_button("⬇️  CSV", cb.getvalue(), "invoice.csv", "text/csv", use_container_width=True)
        d3.download_button("⬇️  Excel", xb, "invoice.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        if not auto_save and d4.button("💾  Save to history", use_container_width=True):
            db.save_invoice(inv, up.name, report["status"], report["flags"])
            st.toast("Saved to history ✅")
    else:
        st.info("👆 Upload an image or PDF. No sample? Run `python make_sample.py`.")

# ------------------------------------------------------------------ BATCH ----
with tab_batch:
    st.markdown("Upload **multiple** invoices/PDFs → validated combined table + Excel/CSV, auto-saved to history.")
    ups = st.file_uploader("Upload invoices", type=UPLOAD_TYPES,
                           accept_multiple_files=True, key="batch_up")
    if ups and billing.enforce_quota():
        remaining_q = billing.plan(user_plan).monthly_quota
        if remaining_q >= 0 and len(ups) > (remaining_q - used):
            st.warning(f"⚠️ Your **{billing.plan(user_plan).name}** plan has "
                       f"**{max(0, remaining_q - used)}** invoices left this month, but you "
                       f"uploaded {len(ups)}. Upgrade in the 💎 Pricing tab for more.")
    if ups and quota_guard(len(ups)) and st.button("▶️  Process batch", type="primary"):
        summary_rows, item_rows = [], []
        prog = st.progress(0.0)
        for i, f in enumerate(ups):
            for pno, img in enumerate(load_images(f), 1):
                inv, _, secs, report, _ = analyze(img, f.name)
                db.add_usage(user_email, 1)
                row = {"file": f.name, "status": report["status"],
                       "flags": "; ".join(report["flags"])}
                row.update({k: v for k, v in inv.items() if k != "line_items"})
                summary_rows.append(row)
                for it in inv["line_items"]:
                    item_rows.append({"file": f.name, **it})
                db.save_invoice(inv, f.name, report["status"], report["flags"])
            prog.progress((i + 1) / len(ups))
        st.success(f"Processed & saved {len(summary_rows)} document(s) ✅")
        sdf = pd.DataFrame(summary_rows); idf = pd.DataFrame(item_rows)
        flagged = sdf[sdf["status"] != "ok"] if "status" in sdf else pd.DataFrame()
        total = pd.to_numeric(sdf.get("total_amount"), errors="coerce").sum()
        m1, m2, m3 = st.columns(3)
        m1.markdown(metric("Documents", len(sdf)), unsafe_allow_html=True)
        m2.markdown(metric("Flagged", len(flagged)), unsafe_allow_html=True)
        m3.markdown(metric("Sum of Totals", f"{total:,.2f}"), unsafe_allow_html=True)
        st.write("")
        st.dataframe(sdf, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("⬇️  Excel (all)", to_excel(sdf, idf), "invoices_batch.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        cb = io.StringIO(); sdf.to_csv(cb, index=False)
        c2.download_button("⬇️  CSV (summary)", cb.getvalue(), "invoices_batch.csv",
                           "text/csv", use_container_width=True)
    elif not ups:
        st.info("👆 Upload one or more files to batch-process them.")

# ---------------------------------------------------------------- HISTORY ----
with tab_history:
    st.markdown("All parsed invoices are stored in a local **SQLite** database.")
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("🔍 Search vendor / invoice no / GSTIN", "")
    if c2.button("🗑️  Clear all"):
        db.clear_all(); st.toast("History cleared")
    rows = db.list_invoices(q)
    if rows:
        df = pd.DataFrame(rows)
        show = df[["id", "created_at", "source_file", "vendor_name", "invoice_number",
                   "invoice_date", "total_amount", "status"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        cb = io.StringIO(); df.to_csv(cb, index=False)
        st.download_button("⬇️  Export full history (CSV)", cb.getvalue(),
                           "invoice_history.csv", "text/csv")
    else:
        st.info("No invoices stored yet. Parse one in the 🚀 Parse tab.")

# -------------------------------------------------------------- ANALYTICS ----
with tab_analytics:
    rows = db.list_invoices()
    if not rows:
        st.info("No data yet — parse some invoices to see analytics.")
    else:
        df = pd.DataFrame(rows)
        df["total_amount"] = pd.to_numeric(df["total_amount"], errors="coerce")
        df["tax"] = pd.to_numeric(df["tax"], errors="coerce")
        df["month"] = pd.to_datetime(df["invoice_date"], errors="coerce").dt.to_period("M").astype(str)

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(metric("Invoices", len(df)), unsafe_allow_html=True)
        m2.markdown(metric("Total Spend", f"{df['total_amount'].sum():,.0f}"), unsafe_allow_html=True)
        m3.markdown(metric("Total Tax", f"{df['tax'].sum():,.0f}"), unsafe_allow_html=True)
        m4.markdown(metric("Flagged", int((df['status'] != 'ok').sum())), unsafe_allow_html=True)
        st.write("")

        a, b = st.columns(2)
        with a:
            st.subheader("🏢 Spend by Vendor")
            vend = df.groupby("vendor_name")["total_amount"].sum().sort_values(ascending=False).head(10)
            st.bar_chart(vend)
        with b:
            st.subheader("📅 Monthly Spend")
            mon = df.dropna(subset=["month"]).groupby("month")["total_amount"].sum()
            if not mon.empty:
                st.line_chart(mon)
            else:
                st.caption("Need parsable invoice dates for trend.")

        st.subheader("🧮 Status Breakdown")
        st.bar_chart(df["status"].value_counts())

# ---------------------------------------------------------------- COMPARE ----
with tab_compare:
    st.markdown("Run **every available OCR engine** on the same image and compare "
                "speed, confidence and fields recovered.")
    up2 = st.file_uploader("Upload an image/PDF to benchmark", type=UPLOAD_TYPES, key="cmp_up")
    if up2:
        img2 = load_images(up2)[0]
        st.image(img2, width=320)
        if st.button("▶️  Run comparison", type="primary"):
            res = []
            for eng in ENGINES:
                with st.spinner(f"Running {eng}…"):
                    try:
                        st_ = run_with_stats(_pp(img2), engine=eng)
                        inv = parse_invoice(st_["text"]).to_dict()
                        fields = sum(1 for k, v in inv.items()
                                     if k != "line_items" and v not in (None, "", []))
                        res.append({"Engine": eng, "Time (s)": st_["seconds"],
                                    "Lines": st_["num_lines"], "Avg Conf": st_["avg_conf"],
                                    "Fields": f"{fields}/9", "Line Items": len(inv["line_items"])})
                    except Exception as e:
                        res.append({"Engine": eng, "Time (s)": "—", "Lines": "—",
                                    "Avg Conf": "—", "Fields": "error", "Line Items": str(e)[:30]})
            st.success("Done ✅")
            st.dataframe(pd.DataFrame(res), use_container_width=True, hide_index=True)
            st.caption("💡 Mention this benchmark in interviews — shows you evaluated trade-offs.")
    else:
        st.info("👆 Upload an image to benchmark all engines side-by-side.")

# ---------------------------------------------------------------- PRICING ----
with tab_pricing:
    st.subheader("💎 Simple, transparent pricing")
    if not billing.enforce_quota():
        st.success("🎁 **Demo mode** — everything is unlimited & free right now. "
                   "(Pricing below shows the business model; limits activate only when "
                   "`BILLING_ENFORCE=1` is set for real customers.)")
    st.caption(f"You're on the **{billing.plan(user_plan).name}** plan · "
               f"{used} invoices used this month · {billing.remaining(user_plan, used)}")
    cols = st.columns(3)
    for col, key in zip(cols, ["free", "pro", "business"]):
        p = billing.plan(key)
        with col:
            border = "2px solid #6C5CE7" if p.highlight else "1px solid #2a2e3e"
            tag = "<span class='pill ok'>Most popular</span>" if p.highlight else ""
            price = "Free" if p.price_inr == 0 else f"₹{p.price_inr}<span style='font-size:.8rem'>/mo</span>"
            feats = "".join(f"<li>{f}</li>" for f in p.features)
            st.markdown(
                f"""<div style="background:#1A1D29; border:{border}; border-radius:16px;
                padding:1.2rem; min-height:330px;">
                <h3 style="margin:0;">{p.name} {tag}</h3>
                <div style="font-size:1.9rem; font-weight:800; margin:.4rem 0;">{price}</div>
                <ul style="color:#aeb3c6; font-size:.86rem; padding-left:1.1rem; line-height:1.7;">{feats}</ul>
                </div>""",
                unsafe_allow_html=True,
            )
            if key == "free":
                st.button("Current plan" if user_plan == "free" else "Downgrade",
                          key="pay_free", use_container_width=True, disabled=user_plan == "free")
            else:
                if user_plan == key:
                    st.success("✅ Active plan")
                else:
                    link = billing.payment_link(key, user_email)
                    if link:
                        st.link_button(f"⭐ Upgrade — ₹{p.price_inr}/mo", link,
                                       type="primary", use_container_width=True)
                    else:
                        # demo mode (no Razorpay key yet): simulate upgrade
                        if st.button(f"⭐ Get {p.name} — ₹{p.price_inr}/mo",
                                     key=f"pay_{key}", type="primary", use_container_width=True):
                            db.set_plan(user_email, key)
                            st.success(f"🎉 Upgraded to {p.name}! (demo) Refresh to see new limits.")
                            st.rerun()
    st.divider()
    st.caption("💳 Payments via **Razorpay** (free to set up). Add `RAZORPAY_PAYMENT_LINK_PRO` / "
               "`RAZORPAY_PAYMENT_LINK_BUSINESS` env vars (or API keys) to enable real "
               "checkout — until then, upgrade buttons work in demo mode.")
    with st.expander("💡 How this makes money"):
        st.markdown(
            "- **Freemium**: free tier hooks users, paid tiers unlock volume & features.\n"
            "- **No paid dependency**: runs fully on free, open-source OCR — zero per-invoice cost to you.\n"
            "- **Razorpay** only takes a small fee *per successful payment* (no monthly cost).\n"
            "- Sell to **freelancers, CA firms, small businesses** who hate manual data entry."
        )


# ══════════════ Floating IQ chat widget (bottom-right, all pages) ══════════
st.markdown(
    """
    <style>
      /* pin our popover launcher to the bottom-right corner */
      div[data-testid="stPopover"] {
        position: fixed !important; right: 26px !important; bottom: 26px !important;
        left: auto !important; top: auto !important; width: auto !important;
        z-index: 1000000 !important;}
      div[data-testid="stPopover"] button {
        border-radius: 50% !important; width: 62px !important; height: 62px !important;
        min-height: 62px !important; font-size: 27px !important; padding: 0 !important;
        background: linear-gradient(135deg,#6C5CE7,#00CEC9) !important; color:#fff !important;
        border:none !important; box-shadow: 0 12px 30px rgba(108,92,231,.55) !important;
        animation: iqpulse 2.4s infinite;}
      div[data-testid="stPopover"] button:hover {transform: translateY(-2px) scale(1.05);}
      @keyframes iqpulse {0%{box-shadow:0 0 0 0 rgba(108,92,231,.5);}
        70%{box-shadow:0 0 0 16px rgba(108,92,231,0);} 100%{box-shadow:0 0 0 0 rgba(108,92,231,0);}}
      .iqhead {display:flex; align-items:center; gap:.6rem; margin-bottom:.4rem;}
      .iqhead .av {width:40px; height:40px; border-radius:50%;
        background:linear-gradient(135deg,#6C5CE7,#00CEC9); color:#fff; font-weight:800;
        display:flex; align-items:center; justify-content:center; font-size:1rem;
        border:2px solid #fff;}
      .iqhead .t {font-weight:800; color:#fff; line-height:1.1;}
      .iqhead .s {font-size:.76rem; color:#2ecc71;}
      .iqbubble {background:#262a3d; border:1px solid #333; border-radius:12px;
        padding:.5rem .7rem; margin:.3rem 0; font-size:.86rem; color:#eee;}
      .iquser {background:#6C5CE7; color:#fff; text-align:right;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "chat" not in st.session_state:
    st.session_state.chat = [("assistant", "🙏 Namaste! I'm **IQ**. How can I help you today?")]

with st.popover("💬", use_container_width=False):
    st.markdown(
        "<div class='iqhead'><div class='av'>IQ</div>"
        "<div><div class='t'>IQ Assistant</div>"
        "<div class='s'>● Online · Namaste! How can I help you?</div></div></div>",
        unsafe_allow_html=True,
    )
    # render chat history
    for role, msg in st.session_state.chat[-8:]:
        cls = "iqbubble iquser" if role == "user" else "iqbubble"
        st.markdown(f"<div class='{cls}'>{msg}</div>", unsafe_allow_html=True)

    # quick suggestion chips
    qc1, qc2 = st.columns(2)
    quick = None
    if qc1.button("✍️ Handwriting engine?", use_container_width=True):
        quick = "Which engine for handwriting?"
    if qc2.button("💰 My total spend?", use_container_width=True):
        quick = "What's my total spend?"

    with st.form("iq_chat_form", clear_on_submit=True):
        col_in, col_btn = st.columns([4, 1])
        q = col_in.text_input("msg", placeholder="Type your question…",
                              label_visibility="collapsed")
        sent = col_btn.form_submit_button("➤")

    user_q = (q if (sent and q) else None) or quick
    if user_q:
        st.session_state.chat.append(("user", user_q))
        st.session_state.chat.append(("assistant", iq_answer(user_q)))
        st.rerun()
