"""Stage 8: Shadow FinOps cost accounting, receipt builder, and SQLite ledger."""

from __future__ import annotations

import json
from typing import Any

from config.settings import get_settings
from src.database import DatabaseManager
from src.schemas import CostReceipt, StageTelemetry


class CostLedger:
    """Computes shadow INR costs per stage and persists FinOps telemetry in SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.pricing = get_settings().load_shadow_pricing()

    def stage_fixed_cost(self, key: str) -> float:
        return float(self.pricing["fixed_stage_costs_inr"].get(key, 0.0))

    def llm_cost(self, tier_key: str, input_tokens: int, output_tokens: int) -> float:
        rates = self.pricing["llm_token_rates_inr_per_1k"][tier_key]
        cost = (input_tokens / 1000.0) * float(rates["input"]) + (
            output_tokens / 1000.0
        ) * float(rates["output"])
        return round(cost, 6)

    def naive_reference_cost(self) -> float:
        ref = self.pricing["naive_baseline_reference"]
        return round(float(ref["typical_total_inr"]), 4)

    def build_receipt(
        self,
        stages: list[StageTelemetry],
        tier_resolved: int,
        tier_label: str,
        model_used: str,
        mode: str,
        naive_override_cost: float | None = None,
    ) -> CostReceipt:
        """Aggregate stage telemetry into an itemized receipt with `"What it didn't cost"`."""
        total_cost = round(sum(s.cost_inr for s in stages), 6)
        total_in = sum(s.input_tokens for s in stages)
        total_out = sum(s.output_tokens for s in stages)

        naive_cost = (
            round(naive_override_cost, 6)
            if naive_override_cost is not None
            else (total_cost if mode == "naive_baseline" else self.naive_reference_cost())
        )
        savings = round(max(0.0, naive_cost - total_cost), 6)
        savings_pct = round((savings / naive_cost) * 100.0, 2) if naive_cost > 0 else 0.0

        didnt_cost: list[str] = []
        if mode == "optimized":
            for s in stages:
                if not s.ran and s.skipped_reason:
                    didnt_cost.append(f"Skipped {s.stage}: {s.skipped_reason}")
            if tier_resolved in (0, 1, 4):
                didnt_cost.append("Avoided Small LLM (approx. ₹0.020) and Large LLM (approx. ₹0.500) token spend")
            elif tier_resolved == 2:
                didnt_cost.append("Avoided Large LLM escalation (approx. ₹0.480 saved vs Tier 3)")
            didnt_cost.append(
                f"Passed compact slots instead of full unpruned history (saved approx. ₹{savings:.4f} vs Naive RAG)"
            )

        return CostReceipt(
            total_cost_inr=round(total_cost, 4),
            naive_baseline_cost_inr=round(naive_cost, 4),
            savings_inr=round(savings, 4),
            savings_pct=savings_pct,
            tier_resolved=tier_resolved,
            tier_label=tier_label,
            model_used=model_used,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            what_it_didnt_cost=didnt_cost,
            stages=stages,
        )

    def record(
        self,
        conversation_id: str,
        query_masked: str,
        mode: str,
        receipt: CostReceipt,
        latency_ms: float,
        cache_hit: bool,
        rerank_ran: bool,
        escalated_to_hr: bool,
        confidence: float,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO cost_ledger (
                    conversation_id, query_masked, mode, tier, tier_label, model_used,
                    input_tokens, output_tokens, cost_inr, naive_baseline_cost_inr,
                    savings_inr, latency_ms, cache_hit, rerank_ran, escalated_to_hr,
                    confidence, stages_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    query_masked,
                    mode,
                    receipt.tier_resolved,
                    receipt.tier_label,
                    receipt.model_used,
                    receipt.total_input_tokens,
                    receipt.total_output_tokens,
                    receipt.total_cost_inr,
                    receipt.naive_baseline_cost_inr,
                    receipt.savings_inr,
                    round(latency_ms, 2),
                    1 if cache_hit else 0,
                    1 if rerank_ran else 0,
                    1 if escalated_to_hr else 0,
                    round(confidence, 4),
                    json.dumps([s.model_dump() for s in receipt.stages]),
                ),
            )

    def get_summary(self) -> dict[str, Any]:
        """Return aggregate FinOps metrics and tier distribution from SQLite."""
        with self.db.connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(SUM(cost_inr), 0.0) AS total_cost_inr,
                    COALESCE(SUM(naive_baseline_cost_inr), 0.0) AS total_naive_cost_inr,
                    COALESCE(SUM(savings_inr), 0.0) AS total_savings_inr,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits,
                    COALESCE(SUM(rerank_ran), 0) AS rerank_runs,
                    COALESCE(SUM(escalated_to_hr), 0) AS hr_escalations
                FROM cost_ledger
                WHERE mode = 'optimized'
                """
            ).fetchone()
            tier_rows = conn.execute(
                """
                SELECT tier, tier_label, COUNT(*) AS count, COALESCE(SUM(cost_inr), 0.0) AS cost_inr
                FROM cost_ledger
                WHERE mode = 'optimized'
                GROUP BY tier, tier_label
                ORDER BY tier ASC
                """
            ).fetchall()
            recent_rows = conn.execute(
                """
                SELECT id, conversation_id, query_masked, mode, tier, tier_label,
                       model_used, input_tokens, output_tokens, cost_inr,
                       naive_baseline_cost_inr, savings_inr, latency_ms, confidence, created_at
                FROM cost_ledger
                ORDER BY id DESC
                LIMIT 25
                """
            ).fetchall()

        total_naive = float(agg["total_naive_cost_inr"])
        total_savings = float(agg["total_savings_inr"])
        return {
            "total_queries": int(agg["total_queries"]),
            "total_cost_inr": round(float(agg["total_cost_inr"]), 4),
            "total_naive_cost_inr": round(total_naive, 4),
            "total_savings_inr": round(total_savings, 4),
            "overall_savings_pct": round((total_savings / total_naive) * 100.0, 2) if total_naive > 0 else 0.0,
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 2),
            "cache_hits": int(agg["cache_hits"]),
            "rerank_runs": int(agg["rerank_runs"]),
            "hr_escalations": int(agg["hr_escalations"]),
            "tier_breakdown": [dict(r) for r in tier_rows],
            "recent_entries": [dict(r) for r in recent_rows],
        }
