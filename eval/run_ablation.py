"""Run ablation study quantifying each cost-governance layer's contribution.

Variants evaluated on `benchmark_50.json`:
1. `full_reimburseiq`: All 5 tiers + gated FlashRank + compact slot memory
2. `no_semantic_cache`: Tier 0 Semantic Cache disabled
3. `no_rules_engine`: Tier 1 JSON Rules Engine disabled
4. `unconditional_rerank`: FlashRank forced on every RAG query
5. `naive_baseline`: No cache, no rules, top-10 vector, forced FlashRank, full history, Large LLM

Usage:
    python -m eval.run_ablation [--mock-llm]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from eval.run_benchmark import DeterministicMockLLMClient
from src.database import DatabaseManager
from src.gated_reranker import GatedReranker
from src.llm_client import LLMClient
from src.pipeline import ReimburseIQPipeline
from src.rules_engine import RuleEvalResult
from src.schemas import QueryRequest


class _DisabledRulesEngine:
    def evaluate(self, query_masked, slots):
        return RuleEvalResult(matched=False, reason="Disabled in ablation")


def run_ablation(mock_llm: bool = False) -> pd.DataFrame:
    settings = get_settings()
    items = json.loads((_ROOT / "data" / "benchmark" / "benchmark_50.json").read_text(encoding="utf-8"))
    llm_client: LLMClient = DeterministicMockLLMClient(settings) if mock_llm else LLMClient(settings)

    if not mock_llm and not llm_client.configured_providers():
        raise RuntimeError("No LLM API keys configured. Set keys in `.env` or pass `--mock-llm`.")

    variants = [
        "full_reimburseiq",
        "no_semantic_cache",
        "no_rules_engine",
        "unconditional_rerank",
        "naive_baseline",
    ]
    records = []

    # Share embedder/retriever weights across variants for fast execution
    shared_pipe = ReimburseIQPipeline(settings=settings, llm_client=llm_client)

    for variant in variants:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = DatabaseManager(Path(tmpdir) / f"{variant}.db")
            reranker = (
                GatedReranker(margin=999.0)
                if variant == "unconditional_rerank"
                else shared_pipe.reranker
            )
            pipe = ReimburseIQPipeline(
                settings=settings,
                db=db,
                llm_client=llm_client,
                embedder=shared_pipe.embedder,
                retriever=shared_pipe.retriever,
                reranker=reranker,
            )
            if variant == "no_rules_engine":
                pipe.rules = _DisabledRulesEngine()  # type: ignore[assignment]

            total_cost = 0.0
            total_latency = 0.0
            total_tokens = 0

            for item in items:
                req = QueryRequest(
                    query=item["query"],
                    conversation_id=f"{variant}_{item['conversation_id']}",
                    cost_optimization_enabled=(variant != "naive_baseline"),
                    bypass_cache=(variant == "no_semantic_cache"),
                )
                res = pipe.run(req)
                total_cost += res.cost_receipt.total_cost_inr
                total_latency += res.latency_ms
                total_tokens += res.cost_receipt.total_input_tokens + res.cost_receipt.total_output_tokens

            records.append(
                {
                    "variant": variant,
                    "queries": len(items),
                    "total_cost_inr": round(total_cost, 4),
                    "avg_cost_inr": round(total_cost / len(items), 5),
                    "avg_latency_ms": round(total_latency / len(items), 2),
                    "total_tokens": total_tokens,
                }
            )

    df = pd.DataFrame(records)
    naive_total = float(df.loc[df["variant"] == "naive_baseline", "total_cost_inr"].iloc[0])
    df["savings_vs_naive_pct"] = (
        ((naive_total - df["total_cost_inr"]) / naive_total) * 100.0 if naive_total else 0.0
    ).round(2)

    out_path = _ROOT / "eval" / "results" / "ablation_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ReimburseIQ ablation study")
    parser.add_argument("--mock-llm", action="store_true", help="Use offline deterministic mock LLM")
    args = parser.parse_args()
    df = run_ablation(mock_llm=args.mock_llm)
    print("=== ReimburseIQ Ablation Results ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
