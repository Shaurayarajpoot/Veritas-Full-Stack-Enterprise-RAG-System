import os
from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.api.schemas import IngestResponse, QueryRequest, QueryResponse
from src.config import get_settings
from src.generation.rag_pipeline import EnterpriseRAGPipeline
from src.ingestion.chunker import RecursiveTextChunker
from src.ingestion.parser import parse_pdf

rag_pipeline: EnterpriseRAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_pipeline
    enable_reranker = os.getenv("ENABLE_RERANKER", "true").lower() in {"1", "true", "yes"}
    rag_pipeline = EnterpriseRAGPipeline(use_reranker=enable_reranker)
    yield


app = FastAPI(
    title="Enterprise Knowledge Intelligence API",
    description="Modular Hybrid RAG System (Pinecone/Qdrant + BM25 + RRF + Cross-Encoder + Gemini)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "enterprise-knowledge-rag"}


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    pdf_dir = Path("data/raw_pdfs")
    docs = sorted([p.name for p in pdf_dir.glob("*.pdf")]) if pdf_dir.exists() else []
    return {"documents": docs}


@app.post("/query", response_model=QueryResponse)
def query_knowledge_base(request: QueryRequest) -> QueryResponse:
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    filters = {"doc_name": request.doc_name} if request.doc_name else None
    result = rag_pipeline.ask(
        query=request.query,
        top_k=request.top_k,
        filters=filters,
        mode=request.mode,
    )
    return QueryResponse(
        query=result.query,
        answer=result.answer,
        retrieval_mode=result.retrieval_mode,
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
        sources=result.sources,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    department: str = Form(default="esg"),
    doc_version: str = Form(default="v1"),
) -> IngestResponse:
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    settings = get_settings()
    save_dir = Path("data/raw_pdfs")
    save_dir.mkdir(parents=True, exist_ok=True)
    dest_path = save_dir / file.filename

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pages = parse_pdf(dest_path, department=department, doc_version=doc_version)
    if not pages:
        raise HTTPException(status_code=422, detail="No extractable text found in PDF")

    chunker = RecursiveTextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = chunker.chunk_pages(pages)
    embeddings = rag_pipeline.embedder.embed_texts([c.text for c in chunks])
    rag_pipeline.vector_store.upsert_chunks(chunks, embeddings)
    rag_pipeline.hybrid_retriever.refresh_bm25()

    return IngestResponse(
        filename=file.filename,
        pages_parsed=len(pages),
        chunks_indexed=len(chunks),
        message="Document parsed, embedded, and indexed into vector store + BM25.",
    )
