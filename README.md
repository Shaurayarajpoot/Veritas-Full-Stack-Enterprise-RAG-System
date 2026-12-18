Here is a clean, human-written, recruiter-ready `README.md` tailored to your exact repository (`enterprise-knowledge-rag`). You can copy and paste this directly into your `README.md` file, commit it, and push it to GitHub.

```markdown
# Enterprise Knowledge RAG

A modular, production-style Hybrid Retrieval-Augmented Generation (RAG) system built for accurate question answering over enterprise PDF documents. It combines dense vector search, BM25 keyword search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and Gemini generation behind a FastAPI backend and Streamlit interface.

> **Demo Video:** *[Add your 2-minute unlisted YouTube or Loom demo link here once recorded]*

---

## Why This Project Exists

Standard vector-only RAG setups often struggle with exact terminology, acronyms, and multi-part enterprise queries. This project solves that by pairing semantic search with lexical matching and a second-pass Cross-Encoder reranker, returning grounded answers with source citations and per-request latency metrics.

---

## Architecture

```mermaid
flowchart TD
    A[User / Streamlit UI] -->|HTTP Requests| B[FastAPI Backend]
    
    subgraph Ingestion Pipeline
        B -->|/ingest PDF| C[PDF Parser]
        C --> D[Recursive Text Chunker]
        D --> E[SentenceTransformers<br/>all-MiniLM-L6-v2]
        E --> F[(Vector Store<br/>Pinecone / Qdrant)]
        D --> G[(BM25 Index)]
    end

    subgraph Hybrid Retrieval & Generation
        B -->|/query| H[Query Embedder<br/>all-MiniLM-L6-v2]
        H --> F
        B -->|/query| G
        F --> I[Reciprocal Rank Fusion<br/>RRF]
        G --> I
        I --> J{ENABLE_RERANKER<br/>= true?}
        J -->|Yes| K[Cross-Encoder Reranker]
        J -->|No| L[Top-K Candidates]
        K --> M[Gemini LLM]
        L --> M
        M -->|Grounded Answer + Citations| A
    end

```

### Core Concepts Used

* **Hybrid Retrieval (Dense + Lexical):** Dense embeddings (`all-MiniLM-L6-v2`) capture semantic meaning, while BM25 catches exact keywords, codes, and product terms.
* **Reciprocal Rank Fusion (RRF):** Merges rankings from both retrievers into a single unified candidate list without needing arbitrary score normalization.
* **Cross-Encoder Reranking:** Jointly scores `(query, passage)` pairs to re-order the top candidates for higher precision before passing context to the LLM.
* **Feature-Flagged Deployment (`ENABLE_RERANKER`):** Defaults to `true` for full local accuracy. Can be set to `false` via an environment variable on memory-constrained cloud environments without altering the codebase.
* **Observability:** Returns `retrieval_mode`, `retrieval_ms`, and `generation_ms` on every query for easy performance inspection.

---

## Tech Stack

* **Backend:** Python, FastAPI, Uvicorn
* **Frontend:** Streamlit
* **Retrieval & ML:** SentenceTransformers (`all-MiniLM-L6-v2`), Cross-Encoder, BM25, RRF, PyTorch (CPU)
* **Vector Database:** Pinecone / Qdrant
* **LLM:** Google Gemini
* **Containerization:** Docker & Docker Compose

---

## Quick Start (One-Command Local Setup)

### Prerequisites

* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
* A Google **Gemini API Key**
* Your vector store credentials (e.g., **Pinecone API Key** and index name)

### 1. Clone the Repository

```bash
git clone [https://github.com/Shaurayarajpoot/enterprise-knowledge-rag.git](https://github.com/Shaurayarajpoot/enterprise-knowledge-rag.git)
cd enterprise-knowledge-rag

```

### 2. Configure Environment Variables

Copy the example file and add your API keys:

```bash
cp .env.example .env

```

*(Never commit your `.env` file to version control.)*

By default, `ENABLE_RERANKER` is set to `true` so the full Hybrid RAG + Cross-Encoder pipeline runs automatically.

### 3. Run with Docker Compose

```bash
docker compose up --build

```

Once the containers are up:

* **Streamlit UI:** `http://localhost:8501`
* **FastAPI Docs (Swagger):** `http://localhost:8000/docs`
* **Health Check:** `http://localhost:8000/health`

---

## How to Use

1. **Upload a Document:** Open the Streamlit UI, upload a PDF, and specify optional metadata (`department`, `doc_version`). The backend parses, chunks, embeds, and indexes it into both the vector store and BM25.
2. **Ask a Question:** Enter your question in the chat/query interface. You can optionally filter by a specific document name (`doc_name`) and choose the retrieval mode.
3. **Inspect the Response:** Review the generated answer, cited source chunks, and timing breakdown (`retrieval_ms` and `generation_ms`).

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | `GET` | Confirms the FastAPI service is running. |
| `/documents` | `GET` | Lists all ingested PDF files stored in `data/raw_pdfs`. |
| `/ingest` | `POST` | Accepts a PDF upload, chunks and embeds it, and updates the vector store + BM25 index. |
| `/query` | `POST` | Runs retrieval, optional Cross-Encoder reranking, and Gemini generation. |

### Example `/query` Request

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the key compliance requirements mentioned in the document?",
    "top_k": 5,
    "mode": "hybrid"
  }'

```

---

## Project Structure

```text
enterprise-knowledge-rag/
├── src/
│   ├── api/
│   │   ├── main.py            # FastAPI app, routes, ENABLE_RERANKER flag
│   │   └── schemas.py         # Pydantic request/response models
│   ├── ingestion/
│   │   ├── parser.py          # PDF text extraction
│   │   └── chunker.py         # Recursive text chunking
│   ├── retrieval/
│   │   ├── embedder.py        # SentenceTransformer wrapper
│   │   ├── reranker.py        # Cross-Encoder reranking
│   │   └── vector_store.py    # Vector store operations
│   ├── generation/
│   │   └── rag_pipeline.py    # End-to-end RAG orchestration
│   ├── ui/
│   │   └── app.py             # Streamlit frontend
│   └── config.py              # Environment & app configuration
├── data/raw_pdfs/             # Uploaded source PDFs
├── Dockerfile                 # CPU-only PyTorch container build
├── docker-compose.yml         # Multi-service local setup
└── .env.example               # Template for required environment variables

```

---

## Design Note: Running Locally vs. Free Cloud Tiers

The full stack loads both `all-MiniLM-L6-v2` and a Cross-Encoder model via PyTorch. Because combining two transformer models with FastAPI exceeds standard **512 MB** free-tier memory limits, the API includes an `ENABLE_RERANKER` environment variable flag:

* **Local / High-RAM servers (default):** `ENABLE_RERANKER=true` (full Cross-Encoder reranking).
* **Low-RAM environments:** `ENABLE_RERANKER=false` (skips loading the Cross-Encoder model on startup).

For the cleanest evaluation, run it locally with Docker Compose as shown above.

```

### How to Add It to Your Repo
1. Paste this into `README.md` in your project folder (`C:\Users\shaur\Desktop\enterprise-knowledge-rag\README.md`).
2. When you finish recording your video later, replace the `[Add your 2-minute unlisted YouTube or Loom demo link here once recorded]` line with your real link.
3. Commit and push:
   ```powershell
   git add README.md
   git commit -m "docs: add professional README with architecture diagram and Docker guide"
   git push

```
