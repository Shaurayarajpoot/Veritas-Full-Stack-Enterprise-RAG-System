# VERITAS
### Enterprise Knowledge Intelligence System

**An end-to-end, full-stack Advanced RAG application for intelligent document retrieval, evidence-grounded question answering, and enterprise knowledge discovery.**

Veritas transforms static enterprise documents into an interactive knowledge system. Users can upload PDF documents, ask natural-language questions, retrieve relevant information through hybrid search, and receive AI-generated answers supported by document-level evidence and page citations.

Built with Python, FastAPI, Streamlit, Qdrant, Sentence Transformers, BM25, Cross-Encoder reranking, and Google Gemini.

<p align="center">
  <strong>Advanced RAG · Hybrid Search · Evidence-Based Answers · Full-Stack AI Engineering</strong>
</p>

---

## 1. The Problem

Organizations maintain enormous amounts of information across PDF reports, internal policies, technical manuals, compliance documents, research papers, and operational guidelines.

Finding a reliable answer inside these documents is often difficult.

Traditional keyword search struggles with semantic questions, while basic vector-only RAG systems can overlook exact terminology, acronyms, technical identifiers, and important keyword matches.

Veritas addresses these limitations by combining multiple retrieval strategies into one unified knowledge system.

### What Veritas provides

- **Document Intelligence:** Extracts and processes information from enterprise PDF documents.
- **Hybrid Retrieval:** Combines semantic vector search with traditional BM25 keyword retrieval.
- **Intelligent Ranking:** Uses Reciprocal Rank Fusion and Cross-Encoder reranking to improve candidate selection.
- **Grounded Generation:** Uses Gemini to generate answers from retrieved document evidence.
- **Source Transparency:** Returns supporting passages, document names, and page references.
- **Performance Visibility:** Measures retrieval and generation latency.
- **Quantitative Evaluation:** Benchmarks retrieval and answer quality using RAG evaluation metrics.

---

## 2. System Architecture

Veritas is designed as a modular application with separate ingestion, retrieval, generation, API, and presentation layers.

### High-Level Architecture

```mermaid
flowchart TB
    USER([User])

    subgraph FRONTEND["Presentation Layer"]
        UI["Streamlit Web Interface"]
        CHAT["Conversational Query Interface"]
        UPLOAD["PDF Upload & Document Filters"]
        EVIDENCE["Answer & Evidence Viewer"]
    end

    subgraph BACKEND["Application Layer"]
        API["FastAPI Backend"]
        ROUTES["REST API Endpoints"]
        SCHEMAS["Pydantic Request / Response Models"]
    end

    subgraph AI["AI Intelligence Layer"]
        INGEST["Document Ingestion Pipeline"]
        RETRIEVE["Hybrid Retrieval Engine"]
        GENERATE["RAG Generation Pipeline"]
    end

    subgraph STORAGE["Storage & Model Layer"]
        PDF["Original PDF Documents"]
        QDRANT[("Qdrant Vector Database")]
        BM25[("BM25 Keyword Index")]
        EMBED["Sentence Transformer"]
        RERANK["Cross-Encoder Reranker"]
        LLM["Google Gemini"]
    end

    USER --> UI
    UI --> CHAT
    UI --> UPLOAD
    UI --> EVIDENCE

    UI <-->|HTTP / JSON| API
    API --> ROUTES
    API --> SCHEMAS

    ROUTES --> INGEST
    ROUTES --> RETRIEVE

    INGEST --> PDF
    INGEST --> EMBED
    EMBED --> QDRANT
    INGEST --> BM25

    RETRIEVE --> EMBED
    RETRIEVE --> QDRANT
    RETRIEVE --> BM25
    RETRIEVE --> RERANK
    RETRIEVE --> GENERATE

    GENERATE --> LLM
    GENERATE --> API
    API --> UI
```

### Architecture Overview

| Layer | Responsibility |
|---|---|
| Presentation | User interaction, document uploads, chat interface, and evidence visualization |
| API | Request validation, endpoint management, and communication between frontend and backend |
| Ingestion | PDF parsing, text cleaning, chunking, embedding, and indexing |
| Retrieval | Dense search, BM25, rank fusion, metadata filtering, and reranking |
| Generation | Context construction, LLM interaction, and grounded answer generation |
| Storage | Original documents, vector embeddings, and searchable text indexes |
| Evaluation | Retrieval quality, answer quality, faithfulness, and performance benchmarking |

---

## 3. Document Ingestion Pipeline

Before documents can be searched, Veritas converts unstructured PDF content into searchable representations.

```mermaid
flowchart TD
    A["PDF Upload"] --> B["FastAPI /ingest"]
    B --> C["PDF Parsing - PyMuPDF"]
    C --> D["Page-Level Text Extraction"]
    D --> E["Text Cleaning & Normalization"]
    E --> F["Recursive Text Chunking"]
    F --> G["Document Chunks + Metadata"]

    G --> H["Sentence Transformer"]
    H --> I["384-Dimensional Embeddings"]
    I --> J[("Qdrant Vector Database")]

    G --> K["BM25 Indexing"]
    K --> L[("Keyword Search Index")]

    J --> M["Searchable Knowledge Base"]
    L --> M
```

### Ingestion Workflow

1. **PDF Parsing:** Extracts text page by page using PyMuPDF.
2. **Text Cleaning:** Normalizes whitespace and handles common PDF extraction artifacts.
3. **Recursive Chunking:** Splits documents into manageable text segments while preserving document provenance.
4. **Metadata Preservation:** Associates chunks with document names, page numbers, departments, and document versions.
5. **Embedding Generation:** Converts chunks into dense semantic vectors using `all-MiniLM-L6-v2`.
6. **Vector Indexing:** Stores embeddings and metadata in Qdrant.
7. **Keyword Indexing:** Updates the BM25 index for lexical retrieval.

The result is a searchable knowledge base that supports both semantic and keyword-based retrieval.

---

## 4. Advanced Hybrid Retrieval Engine

The central feature of Veritas is its hybrid retrieval architecture.

Rather than relying exclusively on vector similarity, the system combines two complementary retrieval approaches.

### Retrieval Architecture

```mermaid
flowchart TD
    Q["User Query"]

    Q --> A["Query Embedding"]
    Q --> B["BM25 Keyword Search"]

    A --> C["Dense Vector Search"]
    C --> D[("Qdrant")]

    D --> E["Dense Results"]
    B --> F["BM25 Results"]

    E --> G["Reciprocal Rank Fusion"]
    F --> G

    G --> H["Unified Candidate Ranking"]

    H --> I{"Reranking Enabled?"}

    I -->|Yes| J["Cross-Encoder Reranking"]
    I -->|No| K["Fused Candidate Ranking"]

    J --> L["Final Top-K Context"]
    K --> L

    L --> M["Context Construction"]
    M --> N["LLM Generation"]
    N --> O["Grounded Answer + Sources"]
```

### Retrieval Components

**1. Dense Vector Retrieval**

Uses Sentence Transformers to convert queries into embeddings and retrieve semantically similar document chunks from Qdrant.

Model: `all-MiniLM-L6-v2`

Embedding dimension: `384`

**2. BM25 Keyword Retrieval**

Uses the BM25 ranking algorithm to identify relevant documents based on lexical matching.

Particularly useful for:
- Exact terminology
- Acronyms
- Technical identifiers
- Product names
- Policy codes
- Rare keywords

**3. Reciprocal Rank Fusion (RRF)**

Combines the rankings produced by dense retrieval and BM25 into one unified candidate list.

RRF uses ranking positions instead of directly comparing raw retrieval scores.

This allows the system to combine different retrieval strategies without requiring their scores to share the same scale.

**4. Cross-Encoder Reranking**

The Cross-Encoder evaluates query-passage pairs jointly to produce more context-aware relevance scores.

Unlike a Bi-Encoder, which independently embeds queries and documents, a Cross-Encoder processes both together.

It reranks the retrieved candidates before the most relevant passages are passed to the generation model.

**5. Metadata Filtering**

Supports document-level filtering so users can restrict retrieval to a selected document.

---

## 5. Grounded Answer Generation

After retrieval and reranking, Veritas constructs a context from the selected document passages.

The context is provided to Google Gemini along with the user's question and instructions to ground the response in the available evidence.

```mermaid
flowchart TD
    A["User Question"] --> B["Retrieved Document Chunks"]
    B --> C["Context Construction"]
    C --> D["Prompt Assembly"]
    D --> E["Google Gemini"]
    E --> F["Generated Answer"]
    B --> G["Source Metadata"]
    F --> H["Answer + Citations"]
    G --> H
    H --> I["Streamlit Evidence Viewer"]
```

The generation pipeline is designed to provide:

- Context-aware answers.
- Supporting document references.
- Page-level source attribution.
- Separation between retrieval and generation latency.
- Evidence that users can inspect instead of relying solely on generated text.

---

## 6. Full-Stack Application Architecture

Veritas separates the user interface from the AI backend.

This allows the retrieval and generation system to operate independently of the presentation layer.

```mermaid
flowchart LR
    U["User"] --> S["Streamlit Frontend"]

    S -->|"HTTP Requests"| F["FastAPI Backend"]

    F --> Q["/query"]
    F --> I["/ingest"]
    F --> D["/documents"]
    F --> H["/health"]

    Q --> R["RAG Pipeline"]
    I --> P["Ingestion Pipeline"]
    D --> DB["Document Storage"]

    R --> V[("Qdrant")]
    R --> B["BM25"]
    R --> G["Gemini"]

    P --> V
    P --> B

    R --> F
    F -->|"JSON Response"| S
    S --> U
```

### Backend — FastAPI

The backend exposes REST API endpoints for the application.

| Endpoint | Method | Function |
|---|---|---|
| `/health` | GET | Checks API availability |
| `/documents` | GET | Lists available PDF documents |
| `/ingest` | POST | Uploads and indexes PDF documents |
| `/query` | POST | Executes the RAG retrieval and generation pipeline |

FastAPI handles request validation, endpoint execution, and structured responses using Pydantic schemas.

Uvicorn runs the API application.

### Frontend — Streamlit

The Streamlit interface provides:

- Document upload functionality.
- Natural-language question answering.
- Retrieval-mode selection.
- Top-K configuration.
- Document-level filters.
- Evidence and citation inspection.
- Retrieval and generation performance indicators.

The frontend communicates with FastAPI over HTTP.

---

## 7. Evaluation & Benchmarking

A RAG system should not be evaluated only by whether it generates an answer.

Its retrieval quality, answer relevance, faithfulness, and execution performance also matter.

Veritas includes a quantitative evaluation workflow that compares two retrieval configurations using the same eight test questions.

### Experimental Configurations

| Configuration | Retrieval Pipeline |
|---|---|
| Baseline | Dense Vector Search |
| Advanced | Dense Search + BM25 + RRF + Cross-Encoder |

Gemini is used as an LLM-based evaluator to assess generated answers and retrieved context against reference answers.

### Benchmark Results

| Evaluation Metric | Dense Vector Baseline | Hybrid + Reranking |
|---|---:|---:|
| Context Precision | 0.3875 | 0.5250 |
| Answer Relevancy | 0.6250 | 0.8625 |
| Faithfulness | 1.0000 | 1.0000 |
| Retrieval Latency | 53.26 ms | 628.61 ms |

### Key Observations

- **Context Precision:** Increased from 0.3875 to 0.5250, approximately a 35.5% relative improvement.
- **Answer Relevancy:** Increased from 0.6250 to 0.8625, approximately a 38% relative improvement.
- **Faithfulness:** Both configurations received a score of 1.0 on the evaluated examples.
- **Retrieval Latency:** The advanced pipeline required additional processing time because of hybrid retrieval and Cross-Encoder reranking.

These results illustrate the quality-performance trade-off between lightweight dense retrieval and more sophisticated hybrid retrieval.

**Evaluation note:** The benchmark uses eight questions and LLM-as-a-Judge scoring. Results are preliminary and should not be interpreted as proof of universal accuracy or zero hallucinations. Larger evaluation datasets and independent human validation are needed for stronger conclusions.

---

## 8. Automated Testing & Reliability

Veritas includes an automated testing suite using Pytest.

The purpose is to verify important system behaviors and catch regressions when individual components change.

### Tested Components

| Test Area | Validation |
|---|---|
| Chunking | Chunk creation, metadata preservation, and deterministic identifiers |
| BM25 | Keyword retrieval, acronym handling, and metadata filtering |
| RRF | Correct rank fusion across retrieval result lists |
| Prompt Builder | Inclusion of document and page citation information |
| FastAPI | API health and query endpoint response structure |

External dependencies are mocked where appropriate to keep unit tests fast and independent of live API calls.

### Run Tests

```bash
pytest tests/ -v
```

**Current test status:** 5 tests passing.

---

## 9. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Frontend | Streamlit |
| PDF Processing | PyMuPDF |
| Data Validation | Pydantic |
| Text Chunking | Recursive Text Chunking |
| Embedding Model | Sentence Transformers — all-MiniLM-L6-v2 |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 — rank-bm25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder — ms-marco-MiniLM-L-6-v2 |
| LLM | Google Gemini |
| Evaluation | Custom RAG Evaluator / LLM-as-a-Judge |
| Testing | Pytest |

---

## 10. Project Structure

```text
enterprise-knowledge-rag/
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   ├── ingestion/
│   │   ├── parser.py
│   │   └── chunker.py
│   │
│   ├── retrieval/
│   │   ├── embedder.py
│   │   ├── vector_store.py
│   │   └── reranker.py
│   │
│   ├── generation/
│   │   └── rag_pipeline.py
│   │
│   ├── evaluation/
│   │   └── evaluator.py
│   │
│   ├── ui/
│   │   └── app.py
│   │
│   └── config.py
│
├── tests/
│   └── test_rag_system.py
│
├── scripts/
│   └── run_evaluation.py
│
├── data/
│   ├── raw_pdfs/
│   └── processed/
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 11. Getting Started

### Prerequisites

- Python 3.11
- Git
- Google Gemini API key
- Internet connection for downloading models and accessing the Gemini API

Qdrant can run locally, so a hosted vector database is not required for the default local setup.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Shaurayarajpoot/enterprise-knowledge-rag.git

cd enterprise-knowledge-rag
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables

Create a `.env` file using `.env.example` as a template.

Add the required Gemini API configuration and other project settings.

Never commit API keys or other secrets to GitHub.

### Step 5 — Start the Backend

```bash
uvicorn src.api.main:app --reload
```

The FastAPI backend will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 6 — Start the Frontend

Open another terminal and activate the same virtual environment.

```bash
streamlit run src/ui/app.py
```

Open the local Streamlit address displayed in your terminal, usually:

```text
http://localhost:8501
```

---

## 12. Example API Request

### Query the Knowledge Base

**Endpoint:** `POST /query`

```json
{
  "query": "What are the company's greenhouse gas emission targets?",
  "top_k": 5,
  "mode": "hybrid"
}
```

The API returns a structured response containing:

- Original query.
- Generated answer.
- Retrieval mode.
- Retrieval latency.
- Generation latency.
- Supporting source information.

The exact request and response fields are defined by the Pydantic schemas.

---

## 13. Engineering Decisions

### Why Hybrid Retrieval?

Dense retrieval captures semantic relationships, while BM25 identifies exact lexical matches.

Combining them provides a more flexible retrieval strategy for enterprise documents containing both natural-language descriptions and technical terminology.

### Why Qdrant?

Qdrant provides vector storage, similarity search, metadata filtering, and approximate nearest-neighbor indexing.

It supports local development without requiring a paid hosted vector database.

### Why a Cross-Encoder?

Initial retrieval systems prioritize speed and candidate recall.

A Cross-Encoder provides a more detailed relevance assessment over a smaller candidate set, improving ranking at the cost of additional computation.

### Why FastAPI?

FastAPI separates the AI backend from the frontend and exposes reusable REST endpoints.

This makes it easier to integrate other clients and independently evolve the application.

### Why Streamlit?

Streamlit provides a practical way to build and iterate on an interactive AI application without spending most of the development effort on frontend infrastructure.

### Why Separate Evaluation?

A working chatbot does not necessarily imply a good retrieval system.

Benchmarking helps identify whether changes improve answer relevance and retrieval quality, and what additional latency they introduce.

---

## 14. Future Engineering Roadmap

The current implementation establishes the core Advanced RAG and full-stack application.

Potential next improvements include:

- [ ] Query rewriting and multi-query retrieval.
- [ ] Context compression and selection.
- [ ] Improved abstention for unsupported questions.
- [ ] Expanded evaluation dataset and human-reviewed ground truth.
- [ ] Detailed tracing and observability.
- [ ] Authentication and document-level access control.
- [ ] Persistent conversation history.
- [ ] Docker and Docker Compose deployment.
- [ ] Continuous Integration with GitHub Actions.
- [ ] MCP integration and Agentic RAG workflows.
- [ ] Cloud deployment and production monitoring.

---

## 15. Limitations

Veritas is an evolving AI engineering project and should not yet be treated as a fully hardened enterprise production service.

Current considerations include:

- Retrieval and generation quality depend on document extraction, chunking, embedding quality, and the underlying LLM.
- Cross-Encoder reranking introduces additional latency, especially on CPU.
- The current evaluation benchmark is relatively small.
- LLM-based evaluation is not a substitute for independent human validation.
- Production use would require stronger authentication, authorization, document isolation, upload validation, monitoring, and deployment hardening.

These are important engineering considerations rather than problems that can be solved by retrieval quality alone.

---

## 16. Demo

**Video Demonstration:** Coming soon.

The demonstration will cover:

1. Uploading enterprise PDF documents.
2. Document ingestion and indexing.
3. Asking questions through the Streamlit interface.
4. Comparing dense and hybrid retrieval.
5. Inspecting Cross-Encoder reranking and source citations.
6. Reviewing evaluation and latency metrics.

---

## 17. Author

**Shauraya Rajpoot**

Integrated B.Tech + M.Tech — Data Science & Artificial Intelligence

Rajiv Gandhi Institute of Petroleum Technology (RGIPT)

- GitHub: https://github.com/Shaurayarajpoot
- LinkedIn: https://linkedin.com/in/shauraya

---

<p align="center">
  <strong>Veritas — Turning Enterprise Documents into Searchable, Evidence-Grounded Knowledge.</strong>
</p>
