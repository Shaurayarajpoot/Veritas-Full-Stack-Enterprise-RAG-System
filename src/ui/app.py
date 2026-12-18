import html
import re
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Veritas | Enterprise Evidence Ledger",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

:root {
    --bg-canvas: #F7F6F2;
    --bg-surface: #FFFFFF;
    --bg-subtle: #EFECE6;
    --bg-sidebar: #14171D;
    --border-hairline: #E2DFD7;
    --border-strong: #CFCBC0;
    --text-primary: #18181B;
    --text-secondary: #52525B;
    --text-muted: #71717A;
    --accent-terracotta: #B45309;
    --accent-terracotta-bg: #FEF3C7;
    --accent-terracotta-border: #F59E0B;
    --accent-forest: #065F46;
    --accent-forest-bg: #ECFDF5;
    --accent-forest-border: #A7F3D0;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(247, 246, 242, 0.88);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border-hairline);
}

/* Dark Architectural Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid #262B36;
}

section[data-testid="stSidebar"] * {
    color: #E5E7EB;
}

section[data-testid="stSidebar"] h3 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #9CA3AF !important;
    margin-top: 1.25rem;
    margin-bottom: 0.5rem;
}

/* Top Masthead */
.masthead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.9rem 1.25rem;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    margin-bottom: 1.35rem;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
}

.masthead-left {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
}

.masthead-wordmark {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}

.masthead-subtitle {
    font-size: 0.85rem;
    color: var(--text-secondary);
}

.status-badge-online {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    background: var(--accent-forest-bg);
    color: var(--accent-forest);
    border: 1px solid var(--accent-forest-border);
}

.status-badge-offline {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    background: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
}

/* Left Column: Grounded Answer Card */
.answer-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 1.5rem 1.65rem;
    box-shadow: 0 1px 3px rgba(24, 24, 27, 0.04);
}

.answer-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent-terracotta);
    font-weight: 500;
    margin-bottom: 0.45rem;
}

.query-header {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.32rem;
    font-weight: 600;
    line-height: 1.35;
    color: var(--text-primary);
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--border-hairline);
}

.answer-body {
    font-size: 0.94rem;
    line-height: 1.72;
    color: #27272A;
}

.citation-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 500;
    background: var(--accent-terracotta-bg);
    color: var(--accent-terracotta);
    border: 1px solid rgba(245, 158, 11, 0.45);
    padding: 0.1rem 0.45rem;
    border-radius: 5px;
    white-space: nowrap;
}

.telemetry-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.25rem;
    padding-top: 0.85rem;
    border-top: 1px solid var(--border-hairline);
}

.telemetry-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-secondary);
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    padding: 0.22rem 0.58rem;
    border-radius: 6px;
}

/* Right Column: Evidence Ledger */
.evidence-heading {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.15rem;
}

.evidence-subheading {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}

.evidence-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-left: 3px solid var(--accent-terracotta);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.02);
}

.evidence-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}

.evidence-doc {
    font-size: 0.81rem;
    font-weight: 600;
    color: var(--text-primary);
}

.evidence-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--accent-terracotta);
    background: var(--accent-terracotta-bg);
    padding: 0.12rem 0.42rem;
    border-radius: 4px;
    white-space: nowrap;
}

.evidence-snippet {
    font-size: 0.81rem;
    line-height: 1.55;
    color: var(--text-secondary);
    white-space: pre-wrap;
}

.empty-note {
    font-size: 0.82rem;
    color: var(--text-muted);
    background: var(--bg-subtle);
    border: 1px dashed var(--border-strong);
    border-radius: 8px;
    padding: 0.9rem 1rem;
}

.result-divider {
    border: 0;
    border-top: 1px solid var(--border-hairline);
    margin: 1.6rem 0;
}

/* Main Area Buttons */
.stMain .stButton > button {
    background-color: var(--bg-surface);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 500;
    text-align: left;
    padding: 0.55rem 0.85rem;
    transition: all 0.15s ease;
}

.stMain .stButton > button:hover {
    border-color: var(--accent-terracotta);
    background-color: var(--accent-terracotta-bg);
    color: var(--text-primary);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def highlight_citations(text: str) -> str:
    """Escapes raw text safely and highlights [Document, Page X] inline citations."""
    escaped = html.escape(text)
    pattern = r"\[([^\[\]]+?,\s*Page\s*\d+)\]"
    highlighted = re.sub(
        pattern,
        r'<span class="citation-badge">\1</span>',
        escaped,
    )
    return highlighted.replace("\n", "<br>")


# Check FastAPI Backend Status & Indexed Documents
backend_online = False
doc_list: list[str] = []
try:
    docs_resp = requests.get(f"{API_BASE_URL}/documents", timeout=4)
    if docs_resp.ok:
        backend_online = True
        doc_list = docs_resp.json().get("documents", [])
except requests.RequestException:
    backend_online = False

# Top Masthead
status_badge = (
    f'<span class="status-badge-online">● INDEX READY · {len(doc_list)} DOCUMENTS</span>'
    if backend_online
    else '<span class="status-badge-offline">● BACKEND OFFLINE (PORT 8000)</span>'
)
st.markdown(
    f"""
    <div class="masthead">
        <div class="masthead-left">
            <span class="masthead-wordmark">Veritas</span>
            <span class="masthead-subtitle">Enterprise Evidence Ledger &amp; Grounded Retrieval</span>
        </div>
        {status_badge}
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Control Plane
with st.sidebar:
    st.markdown("### Retrieval Strategy")
    mode = st.radio(
        "Search Pipeline",
        options=["hybrid", "vector"],
        format_func=lambda m: (
            "Hybrid (Dense + BM25 + Cross-Encoder)"
            if m == "hybrid"
            else "Baseline Dense Vector Only"
        ),
        index=0,
    )
    top_k = st.slider("Evidence Chunks (Top-K)", min_value=2, max_value=10, value=5)

    st.markdown("### Corpus Scope")
    selected_doc = st.selectbox(
        "Filter by Document",
        options=["All Indexed Documents"] + doc_list,
    )

    st.markdown("### Ingest New PDF")
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )
    dept_tag = st.selectbox(
        "Department Tag",
        options=["esg", "research", "finance", "legal", "hr", "engineering"],
        index=0,
    )
    if uploaded_file is not None:
        if st.button("Index Document", use_container_width=True):
            with st.spinner(f"Parsing and indexing {uploaded_file.name}..."):
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "application/pdf",
                    )
                }
                data = {"department": dept_tag, "doc_version": "v1"}
                try:
                    res = requests.post(
                        f"{API_BASE_URL}/ingest", files=files, data=data, timeout=120
                    )
                    if res.ok:
                        info = res.json()
                        st.success(
                            f"Indexed {info['pages_parsed']} pages ({info['chunks_indexed']} chunks)."
                        )
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed: {res.text}")
                except requests.RequestException as exc:
                    st.error(f"Connection error: {exc}")

    st.markdown("---")
    if st.button("Clear Ledger History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# Session State
if "history" not in st.session_state:
    st.session_state.history = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = ""

# Starter Prompts when Empty
if not st.session_state.history:
    st.markdown(
        "<div style='font-size:0.86rem;color:#52525B;margin-bottom:0.55rem;'>"
        "Select a verification prompt or enter your own query below:"
        "</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    starters = [
        "What is Clicks Group's B-BBEE contributor level and transformation scorecard status?",
        "What are Sasol's Scope 1 and Scope 2 greenhouse gas emissions targets in FY23?",
        "How is OCR evaluation performed in Document Image Processing?",
    ]
    for col, sample in zip([c1, c2, c3], starters):
        if col.button(sample, use_container_width=True):
            st.session_state.pending_query = sample
            st.rerun()

# Search Bar Form
with st.form("query_form", clear_on_submit=True):
    q_col, btn_col = st.columns([6, 1])
    user_input = q_col.text_input(
        "Ask your documents",
        value=st.session_state.pending_query,
        placeholder="Ask a question about your indexed documents...",
        label_visibility="collapsed",
    )
    submitted = btn_col.form_submit_button("Search", use_container_width=True)

if st.session_state.pending_query:
    active_query = st.session_state.pending_query
    st.session_state.pending_query = ""
    submitted = True
else:
    active_query = user_input.strip()

if submitted and active_query:
    if not backend_online:
        st.error(
            "The FastAPI backend is unavailable. Start it with "
            "`uvicorn src.api.main:app --reload --port 8000`."
        )
    else:
        with st.spinner("Searching the knowledge base and preparing an evidence-based answer..."):
            payload = {
                "query": active_query,
                "top_k": top_k,
                "mode": mode,
                "doc_name": None if selected_doc == "All Indexed Documents" else selected_doc,
            }
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/query",
                    json=payload,
                    timeout=60,
                )
                if resp.ok:
                    st.session_state.history.insert(0, resp.json())
                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")

# Results: Answer on Left, Evidence Ledger on Right
for item in st.session_state.history:
    ans_col, src_col = st.columns([1.35, 1.0], gap="large")

    with ans_col:
        formatted_answer = highlight_citations(item.get("answer", ""))
        safe_query = html.escape(item.get("query", ""))
        retrieval_mode = html.escape(str(item.get("retrieval_mode", "unknown")).upper())

        st.markdown(
            f"""
            <div class="answer-card">
                <div class="answer-kicker">Veritas response&nbsp; / &nbsp;Grounded answer</div>
                <div class="query-header">{safe_query}</div>
                <div class="answer-body">{formatted_answer}</div>
                <div class="telemetry-strip">
                    <span class="telemetry-chip">MODE&nbsp; {retrieval_mode}</span>
                    <span class="telemetry-chip">RETRIEVAL&nbsp; {item.get("retrieval_ms", 0)} ms</span>
                    <span class="telemetry-chip">GENERATION&nbsp; {item.get("generation_ms", 0)} ms</span>
                    <span class="telemetry-chip">SOURCES&nbsp; {len(item.get("sources", []))}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with src_col:
        st.markdown(
            """
            <div class="evidence-heading">Evidence ledger</div>
            <div class="evidence-subheading">
                Retrieved passages used to construct this response
            </div>
            """,
            unsafe_allow_html=True,
        )

        sources = item.get("sources", [])
        if not sources:
            st.markdown(
                '<div class="empty-note">No evidence passages were returned for this response.</div>',
                unsafe_allow_html=True,
            )

        for idx, src in enumerate(sources, start=1):
            raw_text = src.get("text", "")
            snippet = html.escape(raw_text[:340] + ("..." if len(raw_text) > 340 else ""))
            doc_clean = html.escape(str(src.get("doc_name", "Unknown document")))
            source_type = html.escape(str(src.get("source", "retrieval")))
            page_number = html.escape(str(src.get("page_number", "—")))
            score = src.get("score", 0)

            try:
                score_text = f"{float(score):.3f}"
            except (TypeError, ValueError):
                score_text = html.escape(str(score))

            st.markdown(
                f"""
                <div class="evidence-card">
                    <div class="evidence-header">
                        <span class="evidence-doc">[{idx}] {doc_clean} · p.{page_number}</span>
                        <span class="evidence-meta">{source_type} · {score_text}</span>
                    </div>
                    <div class="evidence-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="result-divider">', unsafe_allow_html=True)
