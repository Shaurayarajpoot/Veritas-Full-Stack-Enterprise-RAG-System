from abc import ABC, abstractmethod
from typing import Any
import uuid

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.config import get_settings
from src.ingestion.models import DocumentChunk


class RetrievedChunk(BaseModel):
    """Standardized search result returned by any retriever."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    text: str
    score: float
    department: str = "general"
    doc_version: str = "v1"
    source: str = "vector"


class BaseVectorStore(ABC):
    """Abstract interface allowing seamless switching between Qdrant and Pinecone."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        pass


class QdrantVectorStore(BaseVectorStore):
    """Local persistent Qdrant vector database implementation."""

    def __init__(self, dimension: int = 384) -> None:
        settings = get_settings()
        self.collection_name = settings.qdrant_collection
        self.client = QdrantClient(path=settings.qdrant_path)
        self.dimension = dimension
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )

    @staticmethod
    def _to_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        points = [
            PointStruct(
                id=self._to_uuid(chunk.chunk_id),
                vector=emb,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "department": chunk.department,
                    "doc_version": chunk.doc_version,
                },
            )
            for chunk, emb in zip(chunks, embeddings)
        ]

        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        query_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
                if v is not None
            ]
            if conditions:
                query_filter = Filter(must=conditions)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
        )

        results: list[RetrievedChunk] = []
        for hit in response.points:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=payload.get("chunk_id", ""),
                    doc_id=payload.get("doc_id", ""),
                    doc_name=payload.get("doc_name", ""),
                    page_number=payload.get("page_number", 0),
                    text=payload.get("text", ""),
                    score=float(hit.score),
                    department=payload.get("department", "general"),
                    doc_version=payload.get("doc_version", "v1"),
                    source="vector",
                )
            )
        return results


class PineconeVectorStore(BaseVectorStore):
    """Optional Pinecone cloud vector store adapter using the same interface."""

    def __init__(self, dimension: int = 384) -> None:
        from pinecone import Pinecone, ServerlessSpec

        settings = get_settings()
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is missing in .env")

        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index_name = settings.pinecone_index_name
        existing = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = self.pc.Index(self.index_name)

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        vectors = [
            {
                "id": chunk.chunk_id,
                "values": emb,
                "metadata": {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "department": chunk.department,
                    "doc_version": chunk.doc_version,
                },
            }
            for chunk, emb in zip(chunks, embeddings)
        ]
        for i in range(0, len(vectors), 100):
            self.index.upsert(vectors=vectors[i : i + 100])

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        pinecone_filter = {k: {"$eq": v} for k, v in (filters or {}).items() if v is not None}
        res = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=pinecone_filter or None,
        )
        results: list[RetrievedChunk] = []
        for match in res.get("matches", []):
            meta = match.get("metadata", {})
            results.append(
                RetrievedChunk(
                    chunk_id=meta.get("chunk_id", match["id"]),
                    doc_id=meta.get("doc_id", ""),
                    doc_name=meta.get("doc_name", ""),
                    page_number=int(meta.get("page_number", 0)),
                    text=meta.get("text", ""),
                    score=float(match["score"]),
                    department=meta.get("department", "general"),
                    doc_version=meta.get("doc_version", "v1"),
                    source="vector",
                )
            )
        return results


def get_vector_store(dimension: int = 384) -> BaseVectorStore:
    """Factory function returning the configured VectorStore implementation."""
    settings = get_settings()
    if settings.vector_db_provider.lower() == "pinecone":
        return PineconeVectorStore(dimension=dimension)
    return QdrantVectorStore(dimension=dimension)
