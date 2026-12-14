import hashlib
import re
from pathlib import Path
import fitz  # PyMuPDF

from src.ingestion.models import PageContent


def generate_doc_id(file_path: Path) -> str:
    """Creates a deterministic short hash ID based on file name and size."""
    raw = f"{file_path.name}_{file_path.stat().st_size}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def clean_page_text(raw_text: str) -> str:
    """Normalizes PDF extraction artifacts while preserving paragraph breaks."""
    # Fix words broken across line breaks (e.g., 'organi-\nzation' -> 'organization')
    text = re.sub(r"-\s*\n\s*", "", raw_text)
    # Normalize Windows/Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ consecutive newlines into a clean double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces/tabs on the same line
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_pdf(
    file_path: str | Path,
    department: str = "general",
    doc_version: str = "v1",
) -> list[PageContent]:
    """Extracts and cleans text page-by-page from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at: {path}")

    doc_id = generate_doc_id(path)
    pages: list[PageContent] = []

    with fitz.open(path) as pdf_doc:
        for page_idx, page in enumerate(pdf_doc):
            raw_text = page.get_text("text")
            cleaned = clean_page_text(raw_text)

            # Skip blank or image-only pages with no extractable text
            if not cleaned:
                continue

            pages.append(
                PageContent(
                    doc_id=doc_id,
                    doc_name=path.name,
                    page_number=page_idx + 1,  # Convert 0-based index to 1-based page number
                    text=cleaned,
                    department=department,
                    doc_version=doc_version,
                )
            )

    return pages