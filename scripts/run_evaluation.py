import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluator import RAGEvaluator
from src.generation.rag_pipeline import EnterpriseRAGPipeline

BENCHMARK_QUERIES = [
    {
        "question": "What is Clicks Group's B-BBEE contributor level and transformation scorecard status?",
        "ground_truth": "Clicks Group maintained a Level 4 B-BBEE rating and remained the top B-BBEE and gender-empowered company in the health, pharmaceutical, and retail sector.",
    },
    {
        "question": "What are Sasol's Scope 1 and Scope 2 greenhouse gas emissions performance and targets in FY23?",
        "ground_truth": "Sasol reports direct Scope 1 CO2e emissions and Scope 2 emissions with a 30% GHG reduction target by 2030.",
    },
    {
        "question": "What is the paid maternity leave duration for risk occupations versus non-risk occupations?",
        "ground_truth": "Employees in risk occupations qualify for five months of paid maternity leave, whereas surface and services employees in non-risk occupations qualify for four months.",
    },
    {
        "question": "How is OCR evaluation performed in Document Image Processing according to the IEEE Insurance Document Intelligence paper?",
        "ground_truth": "OCR evaluation quantitatively assesses Document Image Processing by benchmarking local Tesseract OCR output against ground truth document transcriptions using distance metrics.",
    },
    {
        "question": "What renewable energy or solar PV initiatives did Pick n Pay implement in 2023?",
        "ground_truth": "Pick n Pay expanded rooftop solar PV installations and renewable energy wheeling agreements to reduce grid electricity dependency.",
    },
    {
        "question": "How does Distell manage water stewardship and water consumption efficiency?",
        "ground_truth": "Distell tracks water usage ratios per litre of beverage produced and implements water recycling and effluent treatment targets.",
    },
    {
        "question": "What governance board committees oversee ESG and climate risk in Absa Group?",
        "ground_truth": "Absa Group oversees ESG and climate risk through its Social, Sustainability and Ethics Committee and Group Risk and Capital Management Committee.",
    },
    {
        "question": "What is the company's software engineering on-call SEV-1 incident escalation SLA?",
        "ground_truth": "I cannot find the answer to this question in the available documents.",
    },
]


def main() -> None:
    pipeline = EnterpriseRAGPipeline(use_reranker=True)
    evaluator = RAGEvaluator(pipeline)

    vec_summary, vec_details = evaluator.evaluate_dataset(BENCHMARK_QUERIES, mode="vector", top_k=5)
    hyb_summary, hyb_details = evaluator.evaluate_dataset(BENCHMARK_QUERIES, mode="hybrid", top_k=5)

    print("\n" + "=" * 78)
    print("BENCHMARK RESULTS: BASELINE VECTOR vs. HYBRID + CROSS-ENCODER RERANKING")
    print("=" * 78)
    print(f"{'Metric':<26} | {'Baseline Vector':>16} | {'Hybrid + Rerank':>16} | {'Delta':>10}")
    print("-" * 78)
    for key in [
        "avg_context_precision",
        "avg_faithfulness",
        "avg_answer_relevancy",
        "avg_retrieval_ms",
    ]:
        v_val = vec_summary[key]
        h_val = hyb_summary[key]
        delta = h_val - v_val
        sign = "+" if delta >= 0 else ""
        print(f"{key:<26} | {v_val:>16} | {h_val:>16} | {sign}{delta:>9.4f}")
    print("=" * 78)

    out_path = PROJECT_ROOT / "data" / "processed" / "eval_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": {"vector": vec_summary, "hybrid": hyb_summary},
        "details": {
            "vector": [r.model_dump() for r in vec_details],
            "hybrid": [r.model_dump() for r in hyb_details],
        },
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
