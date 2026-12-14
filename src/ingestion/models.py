from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Represents cleaned text extracted from a single PDF page."""

    doc_id: str
    doc_name: str
    page_number: int  # 1-indexed for human-readable citations
    text: str
    department: str = "general"
    doc_version: str = "v1"


class DocumentChunk(BaseModel):
    """Represents a single retrievable text chunk with full provenance metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    text: str
    department: str = "general"
    doc_version: str = "v1"
    char_count: int = Field(default=0)

    def model_post_init(self, __context) -> None:
        self.char_count = len(self.text)