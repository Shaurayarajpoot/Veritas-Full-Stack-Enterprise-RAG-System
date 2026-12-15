from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_pipeline import BasicRAGPipeline


def main() -> None:
    rag = BasicRAGPipeline()

    queries = [
        "What sustainability, energy, or greenhouse gas emissions targets are reported in the documents?",
        "What is the company's maternity leave policy?",
    ]

    for q in queries:
        print("=" * 75)
        print(f"QUESTION: {q}\n")
        result = rag.ask(q, top_k=5)
        print(f"ANSWER:\n{result.answer}\n")
        print(f"LATENCY -> Retrieval: {result.retrieval_ms} ms | Generation: {result.generation_ms} ms")
        print("SOURCES RETRIEVED:")
        for s in result.sources:
            print(f"  - {s.doc_name} (Page {s.page_number}) | Score: {s.score:.4f}")
        print()


if __name__ == "__main__":
    main()
