from pathlib import Path
import sys

# Ensure project root is on Python's module search path regardless of how the script is invoked
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.parser import parse_pdf
from src.ingestion.chunker import RecursiveTextChunker


def main() -> None:
    pdf_dir = PROJECT_ROOT / "data" / "raw_pdfs"
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw_pdfs/")
        return

    chunker = RecursiveTextChunker(chunk_size=800, chunk_overlap=150)
    total_pages = 0
    total_chunks = 0

    print(f"Found {len(pdf_files)} PDFs in {pdf_dir}:\n" + "-" * 72)

    for pdf_path in pdf_files:
        pages = parse_pdf(pdf_path, department="esg", doc_version="v1")
        chunks = chunker.chunk_pages(pages)
        total_pages += len(pages)
        total_chunks += len(chunks)
        print(f"{pdf_path.name:<48} | Pages: {len(pages):>3} | Chunks: {len(chunks):>4}")

    print("-" * 72)
    print(f"TOTAL -> {total_pages} pages | {total_chunks} chunks\n")

    # Inspect a sample chunk from the first non-empty PDF
    for pdf_path in pdf_files:
        pages = parse_pdf(pdf_path, department="esg", doc_version="v1")
        chunks = chunker.chunk_pages(pages)
        if chunks:
            sample = chunks[min(2, len(chunks) - 1)]
            print("=== SAMPLE CHUNK PREVIEW ===")
            print(f"Chunk ID : {sample.chunk_id}")
            print(f"Doc Name : {sample.doc_name}")
            print(f"Page Num : {sample.page_number}")
            print(f"Length   : {sample.char_count} chars")
            print(f"Text     :\n{sample.text[:400]}...")
            break


if __name__ == "__main__":
    main()
