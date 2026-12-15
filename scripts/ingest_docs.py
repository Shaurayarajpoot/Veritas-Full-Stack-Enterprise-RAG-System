from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.ingestion.chunker import RecursiveTextChunker
from src.ingestion.parser import parse_pdf
from src.retrieval.embedder import EmbeddingService
from src.retrieval.vector_store import get_vector_store


def run_ingestion() -> None:
    settings = get_settings()
    pdf_dir = PROJECT_ROOT / "data" / "raw_pdfs"
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}")
        return

    chunker = RecursiveTextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    embedder = EmbeddingService()
    vector_store = get_vector_store(dimension=embedder.dimension)

    all_chunks = []
    for pdf_path in pdf_files:
        pages = parse_pdf(pdf_path, department="esg", doc_version="v1")
        chunks = chunker.chunk_pages(pages)
        all_chunks.extend(chunks)

    print(f"Embedding {len(all_chunks)} chunks with '{embedder.model_name}' (dim={embedder.dimension})...")
    t0 = time.perf_counter()
    embeddings = embedder.embed_texts([c.text for c in all_chunks])
    print(f"Embedding completed in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    vector_store.upsert_chunks(all_chunks, embeddings)
    print(f"Stored {len(all_chunks)} vectors in Qdrant in {time.perf_counter() - t1:.2f}s\n")

    # Test 1: Global semantic search across all 7 reports
    query = "What are the Scope 1 and Scope 2 greenhouse gas emissions reduction targets?"
    t2 = time.perf_counter()
    q_emb = embedder.embed_query(query)
    hits = vector_store.search(q_emb, top_k=3)
    search_ms = (time.perf_counter() - t2) * 1000

    print(f"=== GLOBAL SEMANTIC SEARCH ({search_ms:.1f} ms) ===")
    print(f"Query: {query}\n")
    for rank, hit in enumerate(hits, start=1):
        print(f"[{rank}] {hit.doc_name} (Page {hit.page_number}) | Cosine Score: {hit.score:.4f}")
        print(f"    Snippet: {hit.text[:160].replace(chr(10), ' ')}...\n")

    # Test 2: Metadata-filtered search restricted to a single report
    filtered_hits = vector_store.search(
        q_emb,
        top_k=2,
        filters={"doc_name": "SASOL Sustainability Report 2023 20-09_0.pdf"},
    )
    print("=== METADATA-FILTERED SEARCH (SASOL 2023 ONLY) ===")
    for rank, hit in enumerate(filtered_hits, start=1):
        print(f"[{rank}] {hit.doc_name} (Page {hit.page_number}) | Cosine Score: {hit.score:.4f}")


if __name__ == "__main__":
    run_ingestion()
