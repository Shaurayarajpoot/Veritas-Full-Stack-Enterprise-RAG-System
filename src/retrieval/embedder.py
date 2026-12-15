from sentence_transformers import SentenceTransformer
from src.config import get_settings


class EmbeddingService:
    """Wrapper around local SentenceTransformer models for dense vector generation."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.model = SentenceTransformer(self.model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Generates L2-normalized dense embeddings for a list of strings."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 50,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generates a single L2-normalized embedding for a search query."""
        return self.embed_texts([query])[0]
