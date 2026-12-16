import json
import re
import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from src.generation.rag_pipeline import EnterpriseRAGPipeline

JUDGE_SYSTEM_PROMPT = """You are an objective RAG Evaluation Judge.
Given a USER QUESTION, a GENERATED ANSWER, and RETRIEVED CONTEXTS, score the system strictly on a 0.0 to 1.0 scale.

Return ONLY a valid JSON object with these exact keys:
{
  "context_precision": <float 0.0 to 1.0: proportion of retrieved contexts useful for answering the question, rewarding higher rank>,
  "faithfulness": <float 0.0 to 1.0: proportion of claims in the generated answer directly supported by the retrieved contexts>,
  "answer_relevancy": <float 0.0 to 1.0: how directly and accurately the answer resolves the user question>,
  "reasoning": "<one concise sentence explaining the scores>"
}
Do not include markdown fences or extra text outside the JSON object.
"""


class EvalSampleResult(BaseModel):
    question: str
    ground_truth: str = ""
    mode: str
    answer: str
    context_precision: float
    faithfulness: float
    answer_relevancy: float
    retrieval_ms: float
    generation_ms: float
    top_source: str
    reasoning: str


class RAGEvaluator:
    """Evaluates Baseline Vector vs. Hybrid+Reranked RAG across faithfulness, precision, and latency."""

    def __init__(self, pipeline: EnterpriseRAGPipeline) -> None:
        self.pipeline = pipeline

    def _judge_sample(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str = "",
    ) -> dict[str, Any]:
        formatted_ctx = "\n\n".join(
            [f"[Chunk {i + 1}]: {ctx}" for i, ctx in enumerate(contexts)]
        )
        user_prompt = (
            f"USER QUESTION:\n{question}\n\n"
            f"REFERENCE GROUND TRUTH (if provided):\n{ground_truth or 'N/A'}\n\n"
            f"RETRIEVED CONTEXTS:\n{formatted_ctx}\n\n"
            f"GENERATED ANSWER:\n{answer}"
        )
        raw = self.pipeline.llm.generate(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {
                "context_precision": 0.0,
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "reasoning": f"Judge parse fallback: {cleaned[:100]}",
            }

    def evaluate_dataset(
        self,
        eval_items: list[dict[str, str]],
        mode: Literal["vector", "hybrid"] = "hybrid",
        top_k: int = 5,
        sleep_between_calls: float = 2.0,
    ) -> tuple[dict[str, float], list[EvalSampleResult]]:
        results: list[EvalSampleResult] = []

        for idx, item in enumerate(eval_items, start=1):
            question = item["question"]
            ground_truth = item.get("ground_truth", "")
            print(f"[{mode.upper()}] ({idx}/{len(eval_items)}) Evaluating: {question[:65]}...")

            rag_out = self.pipeline.ask(query=question, top_k=top_k, mode=mode)
            contexts = [s.text for s in rag_out.sources]
            top_src = (
                f"{rag_out.sources[0].doc_name} (p.{rag_out.sources[0].page_number})"
                if rag_out.sources
                else "None"
            )

            scores = self._judge_sample(
                question=question,
                answer=rag_out.answer,
                contexts=contexts,
                ground_truth=ground_truth,
            )

            results.append(
                EvalSampleResult(
                    question=question,
                    ground_truth=ground_truth,
                    mode=mode,
                    answer=rag_out.answer,
                    context_precision=float(scores.get("context_precision", 0.0)),
                    faithfulness=float(scores.get("faithfulness", 0.0)),
                    answer_relevancy=float(scores.get("answer_relevancy", 0.0)),
                    retrieval_ms=rag_out.retrieval_ms,
                    generation_ms=rag_out.generation_ms,
                    top_source=top_src,
                    reasoning=str(scores.get("reasoning", "")),
                )
            )
            time.sleep(sleep_between_calls)

        summary = {
            "avg_context_precision": round(float(np.mean([r.context_precision for r in results])), 4),
            "avg_faithfulness": round(float(np.mean([r.faithfulness for r in results])), 4),
            "avg_answer_relevancy": round(float(np.mean([r.answer_relevancy for r in results])), 4),
            "avg_retrieval_ms": round(float(np.mean([r.retrieval_ms for r in results])), 2),
            "avg_generation_ms": round(float(np.mean([r.generation_ms for r in results])), 2),
        }
        return summary, results
