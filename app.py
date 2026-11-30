"""Streamlit entry point. Run with python -m streamlit run app.py."""
import os
from pathlib import Path

import pandas as pd
from charts import requested_chart, wants_chart
import pymupdf
import streamlit as st

from ingest import ROOT, UPLOADS, fingerprint, library, save_upload
from rag import LM_MODEL, LM_URL, REFUSAL, answer

st.set_page_config(page_title="Async Squad · Annual reports", layout="wide")
st.markdown("""<style>
.block-container {max-width:1380px;padding-top:1.5rem}
h1,h2,h3 {letter-spacing:-.035em}
h1 {text-align:center}
.app-subtitle {text-align:center;margin:-.8rem 0 .4rem;color:#50716d}
[data-testid="stAppViewContainer"] {background:linear-gradient(145deg,#edf4f3,transparent 480px)}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px}
</style>""", unsafe_allow_html=True)


def show_page(path, number):
    with pymupdf.open(path) as pdf:
        page = pdf[number - 1]
        st.image(page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).tobytes("png"),
                 caption=f"{path.name} · PDF page {number}", width="stretch")


def verified_rows(paths):
    rows = pd.read_csv(ROOT / "metrics.csv")
    extra = [p.parent / "metric.csv" for p in paths if p.parent.parent == UPLOADS
             and (p.parent / "metric.csv").exists()]
    if extra:
        rows = pd.concat([rows, *(pd.read_csv(f) for f in extra)], ignore_index=True)
    names = {fingerprint(path): path.name for path in paths}
    data = rows[rows.sha256.isin(names)].copy()
    data["file"] = data.sha256.map(names)
    data["Company"] = data.file.map(lambda name: Path(name).stem)
    repeated = data.Company.duplicated(keep=False)
    data.loc[repeated, "Company"] += " · " + data.loc[repeated, "sha256"].str[:6]
    data["Growth (%)"] = 100 * (data.revenue_crore / data.previous_crore - 1)
    return data


st.title("Async Squad")
st.html('<p class="app-subtitle">AI-powered annual report analysis</p>')
paths = library()
if not paths:
    st.info("Upload a report to begin.")
if "new_report" in st.session_state:
    st.session_state["slot2"] = st.session_state.pop("new_report")
left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("Reports")
    picked = []
    for i in range(3):
        options = [None] + paths
        key = f"slot{i}"
        if key not in st.session_state:
            st.session_state[key] = paths[i] if i < len(paths) else None
        value = st.selectbox(f"Report {i+1}", options, key=key,
            format_func=lambda p: "Choose a report" if p is None else
                (p.stem if sum(q.name == p.name for q in paths) == 1 else f"{p.stem} · {fingerprint(p)[:6]}"))
        if value and value not in picked:
            picked.append(value)
    with st.expander("Upload a PDF"):
        with st.form("upload", clear_on_submit=True):
            pdf = st.file_uploader("Annual report", type=["pdf"])
            uploaded = st.form_submit_button("Add to report library")
        if uploaded and pdf:
            try:
                st.session_state["new_report"] = save_upload(pdf.name, pdf.getvalue())
                st.rerun()
            except (ValueError, RuntimeError, OSError) as err:
                st.error(str(err))
    with st.expander("Model settings"):
        provider = st.radio("Answer provider", ["Groq", "LM Studio"], horizontal=True)
        base_url = LM_URL
        if provider == "Groq":
            key = st.text_input("Groq API key", type="password") or os.getenv("GROQ_API_KEY", "")
            model = st.text_input("Groq model", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
            st.caption("Groq receives your question and retrieved excerpts.")
        else:
            key = ""
            base_url = st.text_input("LM Studio server URL", os.getenv("LM_STUDIO_URL", LM_URL))
            model = st.text_input("LM Studio model", os.getenv("LM_STUDIO_MODEL", LM_MODEL))

data = verified_rows(picked)
facts = []
for row in data.itertuples():
    report_index = next(i for i,p in enumerate(picked) if fingerprint(p) == row.sha256)
    facts.append({"report": row.file, "report_index": report_index, "page": row.page, "text":
        f"{row.Company} consolidated revenue from operations was ₹{row.revenue_crore:,.2f} crore "
        f"in FY {row.year-1}–{str(row.year)[2:]} and ₹{row.previous_crore:,.2f} crore in the preceding fiscal year."})

with right:
    st.subheader("Ask the reports")
    scope = tuple((p, fingerprint(p)) for p in picked)
    if st.session_state.get("scope") != scope:
        st.session_state.scope = scope
        st.session_state.history = []
    pane = st.container(height=470, border=True)
    if not st.session_state.history:
        pane.caption("Ask about a disclosure, or try “Show a pie chart of FY 2026 revenue.”")
    for qi, (question, sources) in enumerate(st.session_state.history):
        with pane:
            st.chat_message("user").text(question)
            if wants_chart(question):
                try:
                    fig, used = requested_chart(question, data, picked)
                    st.plotly_chart(fig, width="stretch", key=f"chart-{qi}")
                    for row in used.itertuples():
                        if st.toggle(f"{row.file} · PDF p. {row.page}", key=f"chart-source-{qi}-{row.sha256}"):
                            show_page(next(p for p in picked if fingerprint(p)==row.sha256), row.page)
                except ValueError as err:
                    st.info(str(err))
                continue
            if not sources:
                st.write(REFUSAL)
            for si, source in enumerate(sources):
                st.text(source["text"])
                path = source["path"]
                if st.toggle(f"{path.name} · PDF p. {source['page']}", key=f"q{qi}-{si}-{scope}"):
                    show_page(path, source["page"])
    question = st.chat_input("Ask a question or request a chart", disabled=not picked)
    if question:
        pane.chat_message("user").text(question)
        live = pane.empty()
        status = st.empty()
        try:
            sources = []
            if not wants_chart(question):
                with live.container():
                    output = st.empty()
                chunks = []
                def display_token(token):
                    if not chunks:
                        status.empty()
                    chunks.append(token)
                    output.text("".join(chunks))
                sources = answer(question, picked, provider, model, key, status.info,
                                 facts, base_url, on_token=display_token,
                                 history=st.session_state.history)
                for source in sources:
                    source["path"] = picked[source["report_index"]]
            st.session_state.history.append((question, sources))
            st.rerun()
        except Exception as err:
            live.empty()
            st.error(str(err))
        finally:
            status.empty()

for path in picked:
    if path.parent.parent != UPLOADS or fingerprint(path) in set(data.sha256):
        continue
    with st.expander(f"Add verified chart figures for {path.stem}"):
        with pymupdf.open(path) as doc:
            page_count = len(doc)
        prefix = fingerprint(path)
        page = st.number_input("Source PDF page", 1, page_count, key=prefix+"page")
        if st.checkbox("Review source page", key=prefix+"preview"):
            show_page(path, page)
            with st.form(prefix+"figures"):
                year = st.number_input("Fiscal year ending March (YYYY)", 1990, 2100, value=None)
                current = st.number_input("Current year consolidated revenue (₹ crore)", min_value=0.0, value=None)
                previous = st.number_input("Previous year consolidated revenue (₹ crore)", min_value=0.01, value=None)
                confirmed = st.checkbox("I verified both periods, values and units on this page.")
                if st.form_submit_button("Use figures in charts"):
                    if confirmed and None not in (year, current, previous):
                        from tempfile import NamedTemporaryFile
                        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, newline="") as tmp:
                            pd.DataFrame([dict(file=path.name, sha256=prefix, year=year,
                                revenue_crore=current, previous_crore=previous, page=page)]).to_csv(tmp, index=False)
                        os.replace(tmp.name, path.parent / "metric.csv")
                        st.rerun()
                    st.error("Enter both figures and confirm the source page to continue.")
