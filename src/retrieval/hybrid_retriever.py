from typing import Any
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedder import EmbeddingService
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import BaseVectorStore, QdrantVectorStore, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merges multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF)."""
    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}
    sources_map: dict[str, set[str]] = {}

    for result_list in ranked_lists:
        for rank, chunk in enumerate(result_list, start=1):
            cid = chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunk_map[cid] = chunk
            sources_map.setdefault(cid, set()).add(chunk.source)

    fused: list[RetrievedChunk] = []
    for cid, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        base = chunk_map[cid]
        source_label = "+".join(sorted(sources_map[cid]))
        fused.append(base.model_copy(update={"score": score, "source": source_label}))

    return fused


class HybridRetriever:
    """Combines Dense Vector Search + Sparse BM25 + RRF + Cross-Encoder Reranking."""

    def __init__(
        self,
        embedder: EmbeddingService,
        vector_store: BaseVectorStore,
        use_reranker: bool = True,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.use_reranker = use_reranker
        self.reranker = CrossEncoderReranker() if use_reranker else None
        self.bm25 = self._build_bm25_from_store()

    def _build_bm25_from_store(self) -> BM25Retriever:
        """Loads stored payloads from Qdrant so BM25 stays synchronized with the vector DB."""
        payloads: list[dict[str, Any]] = []
        if isinstance(self.vector_store, QdrantVectorStore):
            offset = None
            while True:
                points, offset = self.vector_store.client.scroll(
                    collection_name=self.vector_store.collection_name,
                    limit=500,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points:
                    if pt.payload:
                        payloads.append(pt.payload)
                if offset is None:
                    break
        return BM25Retriever(payloads)

    def refresh_bm25(self) -> None:
        """Rebuilds BM25 index after new documents are ingested."""
        self.bm25 = self._build_bm25_from_store()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        # 1. Dense Vector Search
        query_emb = self.embedder.embed_query(query)
        vector_hits = self.vector_store.search(query_emb, top_k=candidate_k, filters=filters)

        # 2. Sparse BM25 Keyword Search
        bm25_hits = self.bm25.search(query, top_k=candidate_k, filters=filters)

        # 3. Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion([vector_hits, bm25_hits])

        # 4. Cross-Encoder Reranking on top candidates
        if self.use_reranker and self.reranker is not None:
            return self.reranker.rerank(query, fused[: max(top_k * 2, 10)], top_k=top_k)

        return fused[:top_k]
