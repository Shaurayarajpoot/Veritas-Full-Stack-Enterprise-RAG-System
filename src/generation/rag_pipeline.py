from typing import Any, Literal
import time
from pydantic import BaseModel

from src.generation.llm_provider import BaseLLMProvider, get_llm_provider
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.retrieval.embedder import EmbeddingService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import BaseVectorStore, RetrievedChunk, get_vector_store


class RAGResponse(BaseModel):
    """Structured output returned by the RAG pipeline."""

    query: str
    answer: str
    sources: list[RetrievedChunk]
    retrieval_ms: float
    generation_ms: float
    retrieval_mode: str = "hybrid"


class EnterpriseRAGPipeline:
    """End-to-end RAG supporting both Baseline Vector Search and Hybrid + Reranked Search."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: BaseVectorStore | None = None,
        llm_provider: BaseLLMProvider | None = None,
        use_reranker: bool = True,
    ) -> None:
        self.embedder = embedder or EmbeddingService()
        self.vector_store = vector_store or get_vector_store(dimension=self.embedder.dimension)
        self.llm = llm_provider or get_llm_provider()
        self.hybrid_retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            use_reranker=use_reranker,
        )

    def ask(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        mode: Literal["hybrid", "vector"] = "hybrid",
    ) -> RAGResponse:
        t0 = time.perf_counter()
        if mode == "hybrid":
            retrieved = self.hybrid_retriever.retrieve(query, top_k=top_k, filters=filters)
        else:
            query_emb = self.embedder.embed_query(query)
            retrieved = self.vector_store.search(query_emb, top_k=top_k, filters=filters)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        user_prompt = build_user_prompt(query, retrieved)
        answer = self.llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
        generation_ms = (time.perf_counter() - t1) * 1000

        return RAGResponse(
            query=query,
            answer=answer.strip(),
            sources=retrieved,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            retrieval_mode=mode,
        )


# Backward-compatible alias
BasicRAGPipeline = EnterpriseRAGPipeline
