"""RAGAS evaluation over the RAG-routed subset of `benchmark_50.json`.

Computes Faithfulness, Answer Relevancy, Context Precision, and Context Recall
via `ragas` when an LLM judge is available, or reports deterministic ground-truth
citation/context metrics when run with `--mock-llm` / without a RAGAS judge key.

Usage:
    python -m eval.run_ragas [--mock-llm]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from eval.run_benchmark import DeterministicMockLLMClient
from src.database import DatabaseManager
from src.llm_client import LLMClient
from src.pipeline import ReimburseIQPipeline
from src.schemas import QueryRequest


def run_ragas_eval(mock_llm: bool = False) -> dict:
    settings = get_settings()
    items = json.loads((_ROOT / "data" / "benchmark" / "benchmark_50.json").read_text(encoding="utf-8"))
    rag_items = [it for it in items if it["expected_tier"] in (2, 3)]

    llm_client: LLMClient = DeterministicMockLLMClient(settings) if mock_llm else LLMClient(settings)
    if not mock_llm and not llm_client.configured_providers():
        raise RuntimeError("No LLM API keys configured. Set keys in `.env` or pass `--mock-llm`.")

    samples = []
    with tempfile.TemporaryDirectory() as tmpdir:
        pipe = ReimburseIQPipeline(
            settings=settings,
            db=DatabaseManager(Path(tmpdir) / "ragas.db"),
            llm_client=llm_client,
        )
        for it in rag_items:
            res = pipe.run(QueryRequest(query=it["query"], conversation_id=it["conversation_id"]))
            contexts = [c.text for c in res.retrieved_chunks]
            samples.append(
                {
                    "id": it["id"],
                    "question": it["query"],
                    "answer": res.answer,
                    "contexts": contexts,
                    "ground_truth": it["ground_truth"],
                    "expected_section": it["expected_section"],
                    "retrieved_sections": [c.section for c in res.retrieved_chunks],
                    "citations": res.citations,
                }
            )

    # Attempt official RAGAS evaluation if OpenAI-compatible judge key is set and not in mock mode
    ragas_scores: dict[str, float] = {}
    ragas_mode = "deterministic_proxy"
    if not mock_llm and os.getenv("OPENAI_API_KEY"):
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

            ds = Dataset.from_dict(
                {
                    "question": [s["question"] for s in samples],
                    "answer": [s["answer"] for s in samples],
                    "contexts": [s["contexts"] for s in samples],
                    "ground_truth": [s["ground_truth"] for s in samples],
                }
            )
            result = evaluate(
                ds,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            )
            ragas_scores = {k: round(float(v), 4) for k, v in result.items()}
            ragas_mode = "ragas_llm_judge"
        except Exception as exc:
            ragas_scores["ragas_error"] = str(exc)  # type: ignore[assignment]

    # Always compute deterministic retrieval/citation verification metrics
    sec_recall = sum(
        1 for s in samples if s["expected_section"] in s["retrieved_sections"]
    ) / max(len(samples), 1)
    cite_precision = sum(
        1 for s in samples if s["expected_section"] in s["citations"]
    ) / max(len(samples), 1)

    report = {
        "mode": ragas_mode,
        "evaluated_queries": len(samples),
        "context_section_recall": round(sec_recall, 4),
        "citation_precision": round(cite_precision, 4),
        "ragas_metrics": ragas_scores,
    }
    out_path = _ROOT / "eval" / "results" / "ragas_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on Tier 2/3 RAG queries")
    parser.add_argument("--mock-llm", action="store_true", help="Run with offline mock LLM")
    args = parser.parse_args()
    report = run_ragas_eval(mock_llm=args.mock_llm)
    print("=== ReimburseIQ RAGAS Evaluation ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
