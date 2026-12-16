from sentence_transformers import CrossEncoder
from src.config import get_settings
from src.retrieval.vector_store import RetrievedChunk


class CrossEncoderReranker:
    """Re-scores (query, passage) pairs jointly using a Cross-Encoder model."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model
        self.model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for chunk, score in zip(candidates, scores):
            updated = chunk.model_copy(
                update={"score": float(score), "source": f"{chunk.source}+reranked"}
            )
            reranked.append(updated)

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k]
