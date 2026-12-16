from fastapi.testclient import TestClient

from src.api import main as api_main
from src.generation.prompts import build_user_prompt
from src.ingestion.chunker import RecursiveTextChunker
from src.ingestion.models import PageContent
from src.retrieval.bm25_retriever import BM25Retriever, tokenize
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
from src.retrieval.vector_store import RetrievedChunk


def test_recursive_chunker_preserves_metadata_and_overlap() -> None:
    page = PageContent(
        doc_id="doc123",
        doc_name="sample_esg.pdf",
        page_number=4,
        text="Sentence one about emissions. " * 40,
        department="esg",
        doc_version="v1",
    )
    chunker = RecursiveTextChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_pages([page])

    assert len(chunks) > 1
    assert all(c.doc_name == "sample_esg.pdf" for c in chunks)
    assert all(c.page_number == 4 for c in chunks)
    assert all(c.department == "esg" for c in chunks)
    assert chunks[0].chunk_id == "doc123_p4_c0"


def test_bm25_retriever_filters_and_matches_acronyms() -> None:
    corpus = [
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "doc_name": "Clicks.pdf",
            "page_number": 14,
            "text": "Clicks Group maintained a Level 4 B-BBEE contributor rating.",
            "department": "esg",
            "doc_version": "v1",
        },
        {
            "chunk_id": "c2",
            "doc_id": "d2",
            "doc_name": "Sasol.pdf",
            "page_number": 41,
            "text": "Sasol reduced Scope 1 and Scope 2 greenhouse gas emissions.",
            "department": "esg",
            "doc_version": "v1",
        },
        {
            "chunk_id": "c3",
            "doc_id": "d3",
            "doc_name": "Distell.pdf",
            "page_number": 9,
            "text": "Distell improved water stewardship efficiency across bottling plants.",
            "department": "esg",
            "doc_version": "v1",
        },
    ]
    assert "b-bbee" in tokenize("Level 4 B-BBEE status")
    retriever = BM25Retriever(corpus)

    hits = retriever.search("B-BBEE rating", top_k=2)
    assert len(hits) == 1
    assert hits[0].doc_name == "Clicks.pdf"

    filtered_empty = retriever.search("B-BBEE rating", top_k=2, filters={"doc_name": "Sasol.pdf"})
    assert filtered_empty == []


def test_reciprocal_rank_fusion_boosts_shared_documents() -> None:
    c_shared = RetrievedChunk(
        chunk_id="shared", doc_id="d1", doc_name="A.pdf", page_number=1, text="x", score=0.5, source="vector"
    )
    c_vec_only = RetrievedChunk(
        chunk_id="vec1", doc_id="d1", doc_name="A.pdf", page_number=2, text="y", score=0.9, source="vector"
    )
    c_bm25_only = RetrievedChunk(
        chunk_id="bm1", doc_id="d2", doc_name="B.pdf", page_number=1, text="z", score=12.0, source="bm25"
    )

    fused = reciprocal_rank_fusion(
        [
            [c_vec_only, c_shared],
            [c_bm25_only, c_shared.model_copy(update={"source": "bm25"})],
        ]
    )
    assert fused[0].chunk_id == "shared"
    assert fused[0].source == "bm25+vector"


def test_prompt_builder_formats_citations() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_name="Sasol.pdf",
        page_number=41,
        text="Target is 30% reduction by 2030.",
        score=0.88,
    )
    prompt = build_user_prompt("What is the target?", [chunk])
    assert "Document: Sasol.pdf | Page: 41" in prompt
    assert "Target is 30% reduction by 2030." in prompt


def test_fastapi_health_and_query_endpoints(monkeypatch) -> None:
    class DummyResponse:
        query = "Test query"
        answer = "Grounded answer [Sasol.pdf, Page 41]."
        retrieval_mode = "hybrid"
        retrieval_ms = 45.2
        generation_ms = 310.5
        sources = [
            RetrievedChunk(
                chunk_id="c1",
                doc_id="d1",
                doc_name="Sasol.pdf",
                page_number=41,
                text="Sample evidence text",
                score=1.42,
                source="bm25+vector+reranked",
            )
        ]

    class DummyPipeline:
        def ask(self, query, top_k=5, filters=None, mode="hybrid"):
            return DummyResponse()

    monkeypatch.setattr(api_main, "rag_pipeline", DummyPipeline())
    client = TestClient(api_main.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post("/query", json={"query": "Test query", "top_k": 3, "mode": "hybrid"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Grounded answer [Sasol.pdf, Page 41]."
    assert body["sources"][0]["page_number"] == 41
