from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_pipeline import EnterpriseRAGPipeline


def main() -> None:
    rag = EnterpriseRAGPipeline(use_reranker=True)
    query = "What is Clicks Group's B-BBEE contributor level and transformation scorecard status?"

    print(f"QUERY: {query}\n")

    for mode in ("vector", "hybrid"):
        res = rag.ask(query, top_k=3, mode=mode)
        print("=" * 75)
        print(f"MODE: {mode.upper()} | Retrieval Latency: {res.retrieval_ms} ms")
        print("TOP 3 SOURCES:")
        for idx, s in enumerate(res.sources, start=1):
            print(f"  [{idx}] {s.doc_name} (Page {s.page_number}) | Source: {s.source} | Score: {s.score:.4f}")
        print(f"\nANSWER:\n{res.answer}\n")


if __name__ == "__main__":
    main()
