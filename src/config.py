from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application configuration loaded from .env."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    vector_db_provider: str = "qdrant"
    qdrant_path: str = "./data/processed/qdrant_db"
    qdrant_collection: str = "enterprise_docs"

    pinecone_api_key: str = ""
    pinecone_index_name: str = "enterprise-knowledge"

    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chunk_size: int = 800
    chunk_overlap: int = 150

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Returns a cached singleton instance of Settings."""
    return Settings()
