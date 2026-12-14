from src.ingestion.models import DocumentChunk, PageContent


class RecursiveTextChunker:
    """Splits text recursively along natural boundaries while preserving overlap."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively splits text until every piece is <= chunk_size."""
        if len(text) <= self.chunk_size:
            return [text]

        # Find the first separator that actually exists in this text
        sep = separators[-1]
        remaining_seps = []
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                sep = candidate
                remaining_seps = separators[idx + 1 :]
                break

        raw_splits = text.split(sep) if sep else list(text)
        chunks: list[str] = []
        current_piece = ""

        for piece in raw_splits:
            piece_with_sep = piece if not sep else piece + sep
            if len(current_piece) + len(piece_with_sep) <= self.chunk_size:
                current_piece += piece_with_sep
            else:
                if current_piece.strip():
                    chunks.append(current_piece.strip())

                # If a single piece is still larger than chunk_size, split it deeper
                if len(piece_with_sep) > self.chunk_size and remaining_seps:
                    chunks.extend(self._split_text(piece_with_sep.strip(), remaining_seps))
                    current_piece = ""
                else:
                    # Apply overlap from the tail of the previous chunk
                    overlap_prefix = current_piece[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
                    current_piece = (overlap_prefix + piece_with_sep).lstrip()

        if current_piece.strip():
            chunks.append(current_piece.strip())

        return chunks

    def chunk_pages(self, pages: list[PageContent]) -> list[DocumentChunk]:
        """Converts parsed PDF pages into metadata-rich DocumentChunk objects."""
        all_chunks: list[DocumentChunk] = []
        global_chunk_idx = 0

        for page in pages:
            text_chunks = self._split_text(page.text, self.separators)
            for chunk_text in text_chunks:
                chunk_id = f"{page.doc_id}_p{page.page_number}_c{global_chunk_idx}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=page.doc_id,
                        doc_name=page.doc_name,
                        page_number=page.page_number,
                        chunk_index=global_chunk_idx,
                        text=chunk_text,
                        department=page.department,
                        doc_version=page.doc_version,
                    )
                )
                global_chunk_idx += 1

        return all_chunks