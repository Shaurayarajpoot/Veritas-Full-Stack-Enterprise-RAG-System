import re
from typing import Any
from rank_bm25 import BM25Okapi

from src.retrieval.vector_store import RetrievedChunk


def tokenize(text: str) -> list[str]:
    """Lowercases and splits alphanumeric tokens while preserving hyphenated codes like B-BBEE."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class BM25Retriever:
    """Sparse keyword retriever using BM25Okapi with metadata filtering support."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(c.get("text", "")) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not self.bm25 or not self.chunks:
            return []

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        # Pair indices with BM25 scores and filter out zero-match or metadata-mismatched chunks
        scored_indices: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            payload = self.chunks[idx]
            if filters and any(
                v is not None and payload.get(k) != v for k, v in filters.items()
            ):
                continue
            scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, score in scored_indices[:top_k]:
            payload = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=payload.get("chunk_id", ""),
                    doc_id=payload.get("doc_id", ""),
                    doc_name=payload.get("doc_name", ""),
                    page_number=int(payload.get("page_number", 0)),
                    text=payload.get("text", ""),
                    score=score,
                    department=payload.get("department", "general"),
                    doc_version=payload.get("doc_version", "v1"),
                    source="bm25",
                )
            )
        return results
