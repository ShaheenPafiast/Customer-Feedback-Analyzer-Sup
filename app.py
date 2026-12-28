import csv
import io
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai

from main import COLUMNS, analyze, rejection_reason, safe

MAX_ROWS = 20  # protects your free API quota


def setting(name):
    """Read from .env locally, or from Streamlit secrets online."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return None


def process(tickets, client, model):
    records = []
    bar = st.progress(0.0)
    for number, ticket in enumerate(tickets, start=1):
        message = ticket.get("message") or ""
        record = {"id": ticket.get("id"), "message": message}
        reason = rejection_reason(message)
        if reason:
            record.update(status="rejected", reason=reason)
        else:
            try:
                result = analyze(client, model, message)
                if result.is_qualifying:
                    record.update(result.model_dump(exclude={"is_qualifying"}),
                                  status="processed")
                else:
                    record.update(status="rejected",
                                  reason="AI: not a qualifying message")
            except Exception as error:
                record.update(status="failed", reason=str(error))
        records.append({key: record.get(key) for key in COLUMNS})
        bar.progress(number / len(tickets))
    return records


SAMPLE = [
    {"id": "1", "message": "The payment page crashes when I click Checkout. Fix ASAP!"},
    {"id": "2", "message": "Hi team, please add a dark mode to the mobile app."},
    {"id": "3", "message": "Hello, hope you are having a nice day!"},
    {"id": "4", "message": "I was charged twice this month."},
]
ICONS = {"Urgent": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
HEADER = """
<div style="background:linear-gradient(120deg,#4f46e5,#9333ea,#db2777);
padding:2rem;border-radius:18px;color:white;margin-bottom:1.5rem">
<div style="font-size:2rem;font-weight:700">🎯 AI Feedback &amp; Ticket Analyzer</div>
<div>Filter noise, rank urgency and draft replies in one click.</div>
</div>
"""


def show_results(records):
    cards = st.columns(4)
    totals = {
        "📥 Total": len(records),
        "✅ Processed": sum(r["status"] == "processed" for r in records),
        "🚫 Rejected": sum(r["status"] == "rejected" for r in records),
        "⚠️ Failed": sum(r["status"] == "failed" for r in records),
    }
    for card, (label, value) in zip(cards, totals.items()):
        card.container(border=True).metric(label, value)

    valid = [r for r in records if r["status"] == "processed"]
    tickets_tab, charts_tab, table_tab = st.tabs(["Tickets", "Charts", "Table"])

    with tickets_tab:
        order = list(ICONS)
        for r in sorted(valid, key=lambda r: order.index(r["priority"])):
            with st.container(border=True):
                st.markdown(f"**{ICONS[r['priority']]} {r['priority']}** · "
                            f"{r['category']} · {r['sentiment']}")
                st.text(r["message"])
                st.caption(f"Product / feature: {r['product'] or 'not mentioned'}")
                st.info(r["suggested_reply"])
        for r in records:
            if r["status"] != "processed":
                st.text(f"Ticket {r['id']} {r['status']}: {r['reason']}")

    with charts_tab:
        if valid:
            left, right = st.columns(2)
            for column, field in ((left, "category"), (right, "priority")):
                column.subheader(f"By {field}")
                column.bar_chart(pd.Series([r[field] for r in valid]).value_counts())
        else:
            st.write("No processed tickets to chart.")

    with table_tab:
        st.dataframe(records)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows({k: safe(v) for k, v in r.items()} for r in records)
    st.download_button("⬇️ Download results", output.getvalue(),
                       "results.csv", "text/csv")


load_dotenv()
st.set_page_config(page_title="Feedback Analyzer", page_icon="🎯", layout="wide")
st.markdown(HEADER, unsafe_allow_html=True)

password = setting("APP_PASSWORD")
if password and st.text_input("Access password", type="password") != password:
    st.stop()

api_key, model = setting("GEMINI_API_KEY"), setting("GEMINI_MODEL")
if not api_key or not model:
    st.error("GEMINI_API_KEY or GEMINI_MODEL is not set.")
    st.stop()

uploaded = st.file_uploader("Upload a CSV with id and message columns (test data only)",
                            type="csv")
left, right = st.columns(2)
run_upload = left.button("🚀 Analyze my file", type="primary",
                         disabled=uploaded is None, use_container_width=True)
run_sample = right.button("✨ Try sample tickets", use_container_width=True)

tickets = None
if run_sample:
    tickets = SAMPLE
elif run_upload:
    try:
        text = uploaded.getvalue().decode("utf-8-sig")
        tickets = list(csv.DictReader(io.StringIO(text)))
    except (UnicodeDecodeError, csv.Error):
        st.error("Could not read the file. Save it as a UTF-8 CSV.")
        st.stop()
    if not tickets or not {"id", "message"} <= set(tickets[0]):
        st.error("The file needs 'id' and 'message' columns and at least one row.")
        st.stop()
    if len(tickets) > MAX_ROWS:
        st.error(f"Please upload at most {MAX_ROWS} rows.")
        st.stop()

if tickets:
    client = genai.Client(api_key=api_key)
    st.session_state["records"] = process(tickets, client, model)

if st.session_state.get("records"):
    show_results(st.session_state["records"])