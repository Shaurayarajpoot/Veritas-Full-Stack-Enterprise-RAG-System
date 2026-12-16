from typing import Literal
from pydantic import BaseModel, Field
from src.retrieval.vector_store import RetrievedChunk


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="User question to ask the knowledge base")
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["hybrid", "vector"] = Field(default="hybrid")
    doc_name: str | None = Field(default=None, description="Optional document filename filter")


class QueryResponse(BaseModel):
    query: str
    answer: str
    retrieval_mode: str
    retrieval_ms: float
    generation_ms: float
    sources: list[RetrievedChunk]


class IngestResponse(BaseModel):
    filename: str
    pages_parsed: int
    chunks_indexed: int
    message: str
