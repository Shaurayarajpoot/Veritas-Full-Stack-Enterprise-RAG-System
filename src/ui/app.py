import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise Knowledge Intelligence",
    page_icon="📚",
    layout="wide",
)

st.title("Enterprise Knowledge Intelligence System")
st.caption("Hybrid RAG (Qdrant Dense + BM25 + RRF + Cross-Encoder Reranking + Gemini)")

# Sidebar controls
with st.sidebar:
    st.header("Retrieval Controls")
    mode = st.radio(
        "Retrieval Strategy",
        options=["hybrid", "vector"],
        format_func=lambda m: "Hybrid + Cross-Encoder Rerank" if m == "hybrid" else "Baseline Vector Only",
        index=0,
    )
    top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=10, value=5)

    # Fetch indexed document list for metadata filtering
    doc_options = ["All Documents"]
    try:
        docs_resp = requests.get(f"{API_BASE_URL}/documents", timeout=5)
        if docs_resp.ok:
            doc_options.extend(docs_resp.json().get("documents", []))
    except requests.RequestException:
        st.warning("FastAPI backend offline. Start uvicorn first.")

    selected_doc = st.selectbox("Filter by Document", options=doc_options)

    st.divider()
    st.header("Upload New PDF")
    uploaded_file = st.file_uploader("Add PDF to Knowledge Base", type=["pdf"])
    dept_input = st.text_input("Department Tag", value="esg")
    if uploaded_file is not None and st.button("Ingest Document"):
        with st.spinner(f"Parsing & indexing {uploaded_file.name}..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            data = {"department": dept_input, "doc_version": "v1"}
            res = requests.post(f"{API_BASE_URL}/ingest", files=files, data=data, timeout=120)
            if res.ok:
                info = res.json()
                st.success(f"Indexed {info['pages_parsed']} pages ({info['chunks_indexed']} chunks)!")
            else:
                st.error(f"Ingestion failed: {res.text}")

# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "meta" in msg:
            meta = msg["meta"]
            st.caption(
                f"Mode: `{meta['retrieval_mode']}` | "
                f"Retrieval: `{meta['retrieval_ms']} ms` | "
                f"Generation: `{meta['generation_ms']} ms`"
            )
            with st.expander("View Retrieved Sources & Citations"):
                for idx, src in enumerate(meta["sources"], start=1):
                    st.markdown(
                        f"**[{idx}] {src['doc_name']} — Page {src['page_number']}** "
                        f"(`{src['source']}`, score: `{src['score']:.4f}`)"
                    )
                    st.text(src["text"][:450] + ("..." if len(src["text"]) > 450 else ""))

if prompt := st.chat_input("Ask a question across your corporate documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating grounded answer..."):
            payload = {
                "query": prompt,
                "top_k": top_k,
                "mode": mode,
                "doc_name": None if selected_doc == "All Documents" else selected_doc,
            }
            try:
                resp = requests.post(f"{API_BASE_URL}/query", json=payload, timeout=60)
                if resp.ok:
                    data = resp.json()
                    st.markdown(data["answer"])
                    st.caption(
                        f"Mode: `{data['retrieval_mode']}` | "
                        f"Retrieval: `{data['retrieval_ms']} ms` | "
                        f"Generation: `{data['generation_ms']} ms`"
                    )
                    with st.expander("View Retrieved Sources & Citations"):
                        for idx, src in enumerate(data["sources"], start=1):
                            st.markdown(
                                f"**[{idx}] {src['doc_name']} — Page {src['page_number']}** "
                                f"(`{src['source']}`, score: `{src['score']:.4f}`)"
                            )
                            st.text(src["text"][:450] + ("..." if len(src["text"]) > 450 else ""))

                    st.session_state.messages.append(
                        {"role": "assistant", "content": data["answer"], "meta": data}
                    )
                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Could not connect to FastAPI backend at {API_BASE_URL}: {exc}")
