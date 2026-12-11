"""End-to-end 8-stage ReimburseIQ orchestration pipeline.

Implements both:
- Cost-Governed 5-Tier Cascade (`cost_optimization_enabled=True`)
- Naive Baseline RAG (`cost_optimization_enabled=False`)
"""

from __future__ import annotations

import logging
import json
import time

from config.settings import Settings, get_settings
from src.confidence import parse_and_strip_self_check, score_confidence
from src.database import DatabaseManager
from src.gated_reranker import GatedReranker
from src.hybrid_retriever import HybridRetriever
from src.ledger import CostLedger
from src.llm_client import LLMClient
from src.pii_masker import is_query_in_scope, mask_pii
from src.rules_engine import PolicyRulesEngine
from src.schemas import (
    ConfidenceBreakdown,
    AdminPolicyConfig,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SlotState,
    StageTelemetry,
)
from src.semantic_cache import LocalEmbedder, SemanticCache
from src.slot_memory import SlotMemoryStore
from src.tier_router import TierPrediction, TierRouter

logger = logging.getLogger(__name__)

_TIER_LABELS = {
    0: "Tier 0 — Semantic Cache",
    1: "Tier 1 — JSON Rules Engine",
    2: "Tier 2 — Small LLM + Lean Hybrid RAG",
    3: "Tier 3 — Large LLM Escalation",
    4: "Tier 4 — Honest HR Fallback",
}

_SYSTEM_PROMPT = """You are ReimburseIQ, an enterprise HR reimbursement policy assistant.
Answer strictly using the provided policy excerpts and active employee context.
The standardized receipt categories are INTERCITY_TRAVEL, ACCOMMODATION, DAILY_ALLOWANCE,
LOCAL_CONVEYANCE, and INCIDENTALS. Apply [RULE_TA_ACTUALS] to valid intercity tickets,
boarding passes, or fuel bills; [RULE_LODGING_CAP] to grade/city-tier nightly accommodation
caps excluding GST; [RULE_DA_PER_DIEM] to grade/city-tier daily allowance after excluding
alcohol/IMFL and tobacco; [RULE_LOCAL_CONVEYANCE] to completed trip receipts with date and
route details; and [RULE_INCIDENTALS] to valid GST/tax invoices, with laundry ineligible
for trips under 2 days. Company direct bookings and booking screenshots must be flagged.
Rules:
1. Cite exact policy sections inline as `(Policy §X.Y)` for every factual claim.
2. Be concise, accurate, and include exact INR/USD caps and invoice/approval conditions.
3. Never invent limits or policies not present in the excerpts. If the excerpts do not cover the question, clearly state that it is not covered in the policy.
4. End your response on a new line with `SELF_CHECK_CONFIDENCE: <0.00-1.00>` reflecting how completely the excerpts answer the query."""


class ReimburseIQPipeline:
    """Orchestrates the 8-stage cost-governed RAG pipeline and Naive Baseline mode."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: DatabaseManager | None = None,
        llm_client: LLMClient | None = None,
        embedder: LocalEmbedder | None = None,
        retriever: HybridRetriever | None = None,
        reranker: GatedReranker | None = None,
        router: TierRouter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or DatabaseManager(self.settings.sqlite_path)
        self.embedder = embedder or LocalEmbedder(self.settings.EMBEDDING_MODEL)
        self.slots = SlotMemoryStore(self.db)
        self.cache = SemanticCache(self.db, self.embedder, self.settings.CACHE_SIMILARITY_THRESHOLD)
        self.rules = PolicyRulesEngine(self.settings.policy_rules_path)
        self.retriever = retriever or HybridRetriever(
            embedder=self.embedder,
            policy_path=self.settings.policy_md_path,
            chroma_dir=self.settings.chroma_path,
        )
        self.reranker = reranker or GatedReranker(
            model_name=self.settings.RERANKER_MODEL,
            margin=self.settings.RERANK_AMBIGUITY_MARGIN,
        )
        self.llm = llm_client or LLMClient(self.settings)
        self.ledger = CostLedger(self.db)
        self.router = router if router is not None else TierRouter.load()

    def run(self, request: QueryRequest) -> QueryResponse:
        """Execute either the 5-tier cascade or Naive Baseline RAG for one user turn."""
        t_start = time.perf_counter()
        stages: list[StageTelemetry] = []

        # Stage 2: PII Masker + Slot Extraction + Scope Screening + Tuned TierRouter
        t_s2 = time.perf_counter()
        existing_slots = self.slots.get_slots(request.conversation_id)
        pii_res = mask_pii(request.query)
        masked_query = pii_res.masked_text
        active_slots = self.slots.extract_and_merge(request.conversation_id, masked_query)
        in_scope = is_query_in_scope(masked_query, existing_slots)

        has_active_slots = any(
            [
                existing_slots.grade,
                existing_slots.city,
                existing_slots.city_tier,
                existing_slots.trip_type,
                existing_slots.expense_type,
            ]
        )
        is_short_followup = has_active_slots and len(masked_query.split()) <= 5
        router_pred: TierPrediction | None = None
        if self.router is not None and not is_short_followup:
            router_pred = self.router.predict(masked_query)
            if router_pred.route_to_tier4 and router_pred.probabilities.get(4, 0.0) >= 0.80:
                in_scope = False

        router_detail = (
            f", router=T{router_pred.predicted_tier}({router_pred.probabilities.get(router_pred.predicted_tier, 0.0):.2f})"
            if router_pred is not None
            else ""
        )
        stages.append(
            StageTelemetry(
                stage="2. PII Masker + Slot Extraction",
                ran=True,
                latency_ms=round((time.perf_counter() - t_s2) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("pii_and_slots"),
                detail=f"redacted={pii_res.total_redacted}, slots=[{active_slots.to_compact_str()}], in_scope={in_scope}{router_detail}",
            )
        )

        # Save user turn (masked) to history
        self.slots.append_history(request.conversation_id, "user", masked_query)

        # Out-of-scope fast exit -> Tier 4 Honest HR Fallback (₹0)
        if not in_scope:
            return self._finish_hr_fallback(
                request=request,
                masked_query=masked_query,
                slots=active_slots,
                pii_redacted=pii_res.redactions,
                stages=stages,
                t_start=t_start,
                reason="Out-of-scope query blocked before retrieval/LLM",
                chunks=[],
                confidence=ConfidenceBreakdown(combined_score=0.0),
                rerank_ran=False,
            )

        # Dispatch Naive Baseline Mode if cost optimization is disabled
        if not request.cost_optimization_enabled:
            return self._run_naive_baseline(
                request=request,
                masked_query=masked_query,
                slots=active_slots,
                pii_redacted=pii_res.redactions,
                stages=stages,
                t_start=t_start,
            )

        # Stage 3 (Tier 0): Slot-gated Semantic Cache
        t_s3 = time.perf_counter()
        has_policy_context = bool(request.employee_grade or request.city_tier)
        if not request.bypass_cache and not has_policy_context:
            hit = self.cache.lookup(masked_query, active_slots)
            if hit is not None:
                stages.append(
                    StageTelemetry(
                        stage="3. Semantic Cache (Tier 0)",
                        ran=True,
                        latency_ms=round((time.perf_counter() - t_s3) * 1000.0, 2),
                        cost_inr=self.ledger.stage_fixed_cost("semantic_cache_hit_total"),
                        detail=f"HIT sim={hit.similarity:.4f} >= {self.settings.CACHE_SIMILARITY_THRESHOLD}",
                    )
                )
                stages.extend(
                    [
                        StageTelemetry(stage="4. JSON Rules Engine (Tier 1)", ran=False, skipped_reason="Answered by Tier 0 Cache"),
                        StageTelemetry(stage="5. Hybrid Retrieval", ran=False, skipped_reason="Answered by Tier 0 Cache"),
                        StageTelemetry(stage="6. Gated FlashRank Rerank", ran=False, skipped_reason="Answered by Tier 0 Cache"),
                        StageTelemetry(stage="7. LLM Tier 2/3", ran=False, skipped_reason="Answered by Tier 0 Cache"),
                    ]
                )
                conf = ConfidenceBreakdown(
                    retrieval_score=1.0,
                    citation_score=1.0 if hit.citations else 0.5,
                    self_check_score=hit.confidence,
                    combined_score=hit.confidence,
                    cited_sections=hit.citations,
                )
                return self._finalize(
                    request=request,
                    masked_query=masked_query,
                    answer=hit.answer,
                    tier=0,
                    model_used="bge-small-en-v1.5 (cache)",
                    mode="optimized",
                    slots=active_slots,
                    citations=hit.citations,
                    confidence=conf,
                    pii_redacted=pii_res.redactions,
                    stages=stages,
                    chunks=[],
                    needs_clarification=False,
                    escalated_to_hr=False,
                    cache_hit=True,
                    rerank_ran=False,
                    t_start=t_start,
                )
            stages.append(
                StageTelemetry(
                    stage="3. Semantic Cache (Tier 0)",
                    ran=True,
                    latency_ms=round((time.perf_counter() - t_s3) * 1000.0, 2),
                    cost_inr=self.ledger.stage_fixed_cost("semantic_cache_lookup"),
                    detail="MISS (no slot-matched entry above threshold)",
                )
            )
        else:
            stages.append(
                StageTelemetry(
                    stage="3. Semantic Cache (Tier 0)",
                    ran=False,
                    skipped_reason="bypass_cache=True or employee policy context supplied",
                )
            )

        # Stage 4 (Tier 1): Deterministic JSON Policy Rules Engine
        t_s4 = time.perf_counter()
        defer_to_rag = (
            router_pred is not None
            and router_pred.defer_tier1_to_rag
            and (router_pred.probabilities.get(2, 0.0) + router_pred.probabilities.get(3, 0.0)) >= 0.75
        )
        if defer_to_rag:
            rule_res_matched = False
            rule_res_reason = f"Deferred by TierRouter (T{router_pred.predicted_tier})"
        else:
            policy_config = self._get_active_policy_config()
            rule_res = self.rules.evaluate(
                masked_query,
                active_slots,
                employee_grade=request.employee_grade,
                city_tier=request.city_tier,
                policy_config=policy_config,
            )
            rule_res_matched = rule_res.matched
            rule_res_reason = rule_res.reason

        if rule_res_matched:
            stages.append(
                StageTelemetry(
                    stage="4. JSON Rules Engine (Tier 1)",
                    ran=True,
                    latency_ms=round((time.perf_counter() - t_s4) * 1000.0, 2),
                    cost_inr=self.ledger.stage_fixed_cost("rules_engine"),
                    detail=rule_res.reason,
                )
            )
            stages.extend(
                [
                    StageTelemetry(stage="5. Hybrid Retrieval", ran=False, skipped_reason="Resolved deterministically at Tier 1"),
                    StageTelemetry(stage="6. Gated FlashRank Rerank", ran=False, skipped_reason="Resolved deterministically at Tier 1"),
                    StageTelemetry(stage="7. LLM Tier 2/3", ran=False, skipped_reason="Resolved deterministically at Tier 1"),
                ]
            )
            conf = ConfidenceBreakdown(
                retrieval_score=1.0,
                citation_score=1.0,
                self_check_score=1.0,
                combined_score=1.0,
                cited_sections=rule_res.citations,
            )
            if not rule_res.needs_clarification:
                self.cache.store(
                    masked_query, active_slots, rule_res.answer, rule_res.citations, tier=1, confidence=1.0
                )
            return self._finalize(
                request=request,
                masked_query=masked_query,
                answer=rule_res.answer,
                tier=1,
                model_used="policy_rules.json (deterministic)",
                mode="optimized",
                slots=active_slots,
                citations=rule_res.citations,
                confidence=conf,
                pii_redacted=pii_res.redactions,
                stages=stages,
                chunks=[],
                needs_clarification=rule_res.needs_clarification,
                escalated_to_hr=False,
                cache_hit=False,
                rerank_ran=False,
                t_start=t_start,
            )

        stages.append(
            StageTelemetry(
                stage="4. JSON Rules Engine (Tier 1)",
                ran=True,
                latency_ms=round((time.perf_counter() - t_s4) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("rules_engine"),
                detail=f"No direct rule match ({rule_res_reason})",
            )
        )

        # Stage 5: Lean Hybrid Retrieval (BM25 + ChromaDB + RRF, top-K=4)
        t_s5 = time.perf_counter()
        policy_config = self._get_active_policy_config()
        retrieval_query = self._build_retrieval_query(
            masked_query,
            active_slots,
            request.employee_grade,
            request.city_tier,
        )
        chunks = self.retriever.retrieve_hybrid(retrieval_query, top_k=self.settings.HYBRID_TOP_K)
        stages.append(
            StageTelemetry(
                stage="5. Hybrid Retrieval",
                ran=True,
                latency_ms=round((time.perf_counter() - t_s5) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("hybrid_retrieval"),
                detail=f"BM25+Chroma RRF top-{len(chunks)} ({', '.join(c.section for c in chunks)})",
            )
        )

        # Stage 6: Gated FlashRank Rerank
        t_s6 = time.perf_counter()
        rerank_res = self.reranker.rerank(retrieval_query, chunks, force=False)
        chunks = rerank_res.chunks
        stages.append(
            StageTelemetry(
                stage="6. Gated FlashRank Rerank",
                ran=rerank_res.ran,
                skipped_reason=None if rerank_res.ran else rerank_res.reason,
                latency_ms=round((time.perf_counter() - t_s6) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("flashrank_rerank") if rerank_res.ran else 0.0,
                detail=rerank_res.reason,
            )
        )

        # Stage 7: Tier 2 (Small LLM) -> Tier 3 (Large LLM Escalation)
        prompt = self._build_rag_prompt(
            masked_query,
            active_slots,
            chunks,
            history=None,
            employee_grade=request.employee_grade,
            city_tier=request.city_tier,
            policy_config=policy_config,
        )
        try:
            t2_resp = self.llm.generate_small(_SYSTEM_PROMPT, prompt)
        except Exception as exc:
            logger.error("Tier 2 LLM failed: %s", exc)
            stages.append(
                StageTelemetry(
                    stage="7a. Small LLM (Tier 2)",
                    ran=False,
                    skipped_reason=str(exc),
                )
            )
            if chunks and not self.llm.configured_providers():
                top = chunks[0]
                snippet = " ".join(ln.strip() for ln in top.text.splitlines() if ln.strip() and not ln.strip().startswith("#"))[:420]
                ext_ans = f"{snippet} ({top.section})"
                ext_conf = score_confidence(ext_ans, chunks, 0.78)
                return self._finalize(
                    request=request,
                    masked_query=masked_query,
                    answer=ext_ans,
                    tier=2,
                    model_used="extractive-rag-fallback (no-key)",
                    mode="optimized",
                    slots=active_slots,
                    citations=ext_conf.cited_sections or [top.section],
                    confidence=ext_conf,
                    pii_redacted=pii_res.redactions,
                    stages=stages,
                    chunks=chunks,
                    needs_clarification=False,
                    escalated_to_hr=False,
                    cache_hit=False,
                    rerank_ran=rerank_res.ran,
                    t_start=t_start,
                )
            return self._finish_hr_fallback(
                request=request,
                masked_query=masked_query,
                slots=active_slots,
                pii_redacted=pii_res.redactions,
                stages=stages,
                t_start=t_start,
                reason=f"LLM unavailable ({exc})",
                chunks=chunks,
                confidence=ConfidenceBreakdown(combined_score=0.0),
                rerank_ran=rerank_res.ran,
            )

        t2_answer, t2_self_check = parse_and_strip_self_check(t2_resp.text)
        t2_conf = score_confidence(t2_answer, chunks, t2_self_check)
        t2_cost = self.ledger.llm_cost("small_llm", t2_resp.input_tokens, t2_resp.output_tokens)
        stages.append(
            StageTelemetry(
                stage="7a. Small LLM (Tier 2)",
                ran=True,
                latency_ms=t2_resp.latency_ms,
                input_tokens=t2_resp.input_tokens,
                output_tokens=t2_resp.output_tokens,
                cost_inr=t2_cost,
                detail=f"{t2_resp.provider}/{t2_resp.model} conf={t2_conf.combined_score:.2f}",
            )
        )

        if t2_conf.combined_score >= self.settings.TIER2_CONFIDENCE_THRESHOLD:
            stages.append(
                StageTelemetry(
                    stage="7b. Large LLM Escalation (Tier 3)",
                    ran=False,
                    skipped_reason=f"Tier 2 confidence {t2_conf.combined_score:.2f} >= {self.settings.TIER2_CONFIDENCE_THRESHOLD}",
                )
            )
            self.cache.store(
                masked_query,
                active_slots,
                t2_answer,
                t2_conf.cited_sections,
                tier=2,
                confidence=t2_conf.combined_score,
            )
            return self._finalize(
                request=request,
                masked_query=masked_query,
                answer=t2_answer,
                tier=2,
                model_used=f"{t2_resp.provider}/{t2_resp.model}",
                mode="optimized",
                slots=active_slots,
                citations=t2_conf.cited_sections,
                confidence=t2_conf,
                pii_redacted=pii_res.redactions,
                stages=stages,
                chunks=chunks,
                needs_clarification=False,
                escalated_to_hr=False,
                cache_hit=False,
                rerank_ran=rerank_res.ran,
                t_start=t_start,
            )

        # Escalate to Tier 3 Large LLM
        try:
            t3_resp = self.llm.generate_large(_SYSTEM_PROMPT, prompt)
        except Exception as exc:
            logger.error("Tier 3 LLM failed: %s", exc)
            stages.append(
                StageTelemetry(
                    stage="7b. Large LLM Escalation (Tier 3)",
                    ran=False,
                    skipped_reason=str(exc),
                )
            )
            return self._finish_hr_fallback(
                request=request,
                masked_query=masked_query,
                slots=active_slots,
                pii_redacted=pii_res.redactions,
                stages=stages,
                t_start=t_start,
                reason=f"Tier 3 LLM failed ({exc})",
                chunks=chunks,
                confidence=t2_conf,
                rerank_ran=rerank_res.ran,
            )

        t3_answer, t3_self_check = parse_and_strip_self_check(t3_resp.text)
        t3_conf = score_confidence(t3_answer, chunks, t3_self_check)
        t3_cost = self.ledger.llm_cost("large_llm", t3_resp.input_tokens, t3_resp.output_tokens)
        stages.append(
            StageTelemetry(
                stage="7b. Large LLM Escalation (Tier 3)",
                ran=True,
                latency_ms=t3_resp.latency_ms,
                input_tokens=t3_resp.input_tokens,
                output_tokens=t3_resp.output_tokens,
                cost_inr=t3_cost,
                detail=f"{t3_resp.provider}/{t3_resp.model} conf={t3_conf.combined_score:.2f}",
            )
        )

        # Tier 4 Honest HR Fallback if confidence remains below TIER3_CONFIDENCE_THRESHOLD
        if t3_conf.combined_score < self.settings.TIER3_CONFIDENCE_THRESHOLD:
            return self._finish_hr_fallback(
                request=request,
                masked_query=masked_query,
                slots=active_slots,
                pii_redacted=pii_res.redactions,
                stages=stages,
                t_start=t_start,
                reason=f"Low post-Tier-3 confidence ({t3_conf.combined_score:.2f} < {self.settings.TIER3_CONFIDENCE_THRESHOLD})",
                chunks=chunks,
                confidence=t3_conf,
                rerank_ran=rerank_res.ran,
            )

        self.cache.store(
            masked_query,
            active_slots,
            t3_answer,
            t3_conf.cited_sections,
            tier=3,
            confidence=t3_conf.combined_score,
        )
        return self._finalize(
            request=request,
            masked_query=masked_query,
            answer=t3_answer,
            tier=3,
            model_used=f"{t3_resp.provider}/{t3_resp.model}",
            mode="optimized",
            slots=active_slots,
            citations=t3_conf.cited_sections,
            confidence=t3_conf,
            pii_redacted=pii_res.redactions,
            stages=stages,
            chunks=chunks,
            needs_clarification=False,
            escalated_to_hr=False,
            cache_hit=False,
            rerank_ran=rerank_res.ran,
            t_start=t_start,
        )

    def _run_naive_baseline(
        self,
        request: QueryRequest,
        masked_query: str,
        slots: SlotState,
        pii_redacted: dict[str, int],
        stages: list[StageTelemetry],
        t_start: float,
    ) -> QueryResponse:
        """Unoptimized RAG stack: top-10 vector + unconditional FlashRank + full history + Large LLM."""
        stages.append(
            StageTelemetry(
                stage="3. Semantic Cache (Tier 0)",
                ran=False,
                skipped_reason="Bypassed in Naive Baseline mode",
            )
        )
        stages.append(
            StageTelemetry(
                stage="4. JSON Rules Engine (Tier 1)",
                ran=False,
                skipped_reason="Bypassed in Naive Baseline mode",
            )
        )

        # Top-10 vector-only retrieval
        t_s5 = time.perf_counter()
        chunks = self.retriever.retrieve_vector_only(masked_query, top_k=self.settings.NAIVE_TOP_K)
        stages.append(
            StageTelemetry(
                stage="5. Vector-Only Retrieval (Top-10)",
                ran=True,
                latency_ms=round((time.perf_counter() - t_s5) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("vector_only_retrieval_naive"),
                detail=f"Chroma vector-only top-{len(chunks)} chunks",
            )
        )

        # Unconditional FlashRank
        t_s6 = time.perf_counter()
        rerank_res = self.reranker.rerank(masked_query, chunks, force=True)
        chunks = rerank_res.chunks
        stages.append(
            StageTelemetry(
                stage="6. Unconditional FlashRank Rerank",
                ran=True,
                latency_ms=round((time.perf_counter() - t_s6) * 1000.0, 2),
                cost_inr=self.ledger.stage_fixed_cost("flashrank_rerank"),
                detail="Unconditional rerank on all 10 chunks",
            )
        )

        # Full unpruned history + all 10 chunks -> Large LLM
        history = self.slots.get_history(request.conversation_id, limit=30)
        prompt = self._build_rag_prompt(
            masked_query,
            slots=None,
            chunks=chunks,
            history=history,
            employee_grade=request.employee_grade,
            city_tier=request.city_tier,
            policy_config=self._get_active_policy_config(),
        )
        try:
            t3_resp = self.llm.generate_large(_SYSTEM_PROMPT, prompt)
        except Exception as exc:
            stages.append(
                StageTelemetry(
                    stage="7. Large LLM (Naive Tier 3)",
                    ran=False,
                    skipped_reason=str(exc),
                )
            )
            return self._finish_hr_fallback(
                request=request,
                masked_query=masked_query,
                slots=slots,
                pii_redacted=pii_redacted,
                stages=stages,
                t_start=t_start,
                reason=f"Naive Baseline LLM unavailable ({exc})",
                chunks=chunks,
                confidence=ConfidenceBreakdown(combined_score=0.0),
                rerank_ran=True,
                mode="naive_baseline",
            )

        answer, self_check = parse_and_strip_self_check(t3_resp.text)
        conf = score_confidence(answer, chunks, self_check)
        cost = self.ledger.llm_cost("large_llm", t3_resp.input_tokens, t3_resp.output_tokens)
        stages.append(
            StageTelemetry(
                stage="7. Large LLM (Naive Tier 3)",
                ran=True,
                latency_ms=t3_resp.latency_ms,
                input_tokens=t3_resp.input_tokens,
                output_tokens=t3_resp.output_tokens,
                cost_inr=cost,
                detail=f"{t3_resp.provider}/{t3_resp.model} (10 chunks + unpruned history)",
            )
        )
        return self._finalize(
            request=request,
            masked_query=masked_query,
            answer=answer,
            tier=3,
            model_used=f"{t3_resp.provider}/{t3_resp.model}",
            mode="naive_baseline",
            slots=slots,
            citations=conf.cited_sections,
            confidence=conf,
            pii_redacted=pii_redacted,
            stages=stages,
            chunks=chunks,
            needs_clarification=False,
            escalated_to_hr=False,
            cache_hit=False,
            rerank_ran=True,
            t_start=t_start,
        )

    def _finish_hr_fallback(
        self,
        request: QueryRequest,
        masked_query: str,
        slots: SlotState,
        pii_redacted: dict[str, int],
        stages: list[StageTelemetry],
        t_start: float,
        reason: str,
        chunks: list[RetrievedChunk],
        confidence: ConfidenceBreakdown,
        rerank_ran: bool,
        mode: str = "optimized",
    ) -> QueryResponse:
        stages.append(
            StageTelemetry(
                stage="8. Honest HR Fallback (Tier 4)",
                ran=True,
                cost_inr=self.ledger.stage_fixed_cost("hr_fallback"),
                detail=reason,
            )
        )
        answer = (
            "I can only answer verified corporate employee reimbursement policy questions and "
            "do not have enough verified policy coverage for this request. "
            f"Please contact HR Reimbursements directly at {self.settings.HR_ESCALATION_EMAIL} "
            "for accurate assistance."
        )
        return self._finalize(
            request=request,
            masked_query=masked_query,
            answer=answer,
            tier=4,
            model_used="hr-fallback (safe-decline)",
            mode=mode,  # type: ignore[arg-type]
            slots=slots,
            citations=["Policy §5.3"],
            confidence=confidence,
            pii_redacted=pii_redacted,
            stages=stages,
            chunks=chunks,
            needs_clarification=False,
            escalated_to_hr=True,
            cache_hit=False,
            rerank_ran=rerank_ran,
            t_start=t_start,
        )

    def _finalize(
        self,
        request: QueryRequest,
        masked_query: str,
        answer: str,
        tier: int,
        model_used: str,
        mode: str,
        slots: SlotState,
        citations: list[str],
        confidence: ConfidenceBreakdown,
        pii_redacted: dict[str, int],
        stages: list[StageTelemetry],
        chunks: list[RetrievedChunk],
        needs_clarification: bool,
        escalated_to_hr: bool,
        cache_hit: bool,
        rerank_ran: bool,
        t_start: float,
    ) -> QueryResponse:
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        tier_label = _TIER_LABELS[tier]
        receipt = self.ledger.build_receipt(
            stages=stages,
            tier_resolved=tier,
            tier_label=tier_label,
            model_used=model_used,
            mode=mode,
        )
        self.slots.append_history(request.conversation_id, "assistant", answer)
        self.ledger.record(
            conversation_id=request.conversation_id,
            query_masked=masked_query,
            mode=mode,
            receipt=receipt,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            rerank_ran=rerank_ran,
            escalated_to_hr=escalated_to_hr,
            confidence=confidence.combined_score,
        )
        return QueryResponse(
            conversation_id=request.conversation_id,
            query_masked=masked_query,
            answer=answer,
            tier=tier,
            tier_label=tier_label,
            mode=mode,  # type: ignore[arg-type]
            slots=slots,
            citations=citations,
            confidence=confidence,
            pii_redacted=pii_redacted,
            cost_receipt=receipt,
            retrieved_chunks=chunks,
            needs_clarification=needs_clarification,
            escalated_to_hr=escalated_to_hr,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _build_retrieval_query(
        masked_query: str,
        slots: SlotState,
        employee_grade: str | None = None,
        city_tier: str | None = None,
    ) -> str:
        compact = slots.to_compact_str()
        context = [compact] if compact != "none" else []
        if employee_grade:
            context.append(f"employee_grade={employee_grade}")
        if city_tier:
            context.append(f"city_tier={city_tier}")
        return f"{masked_query} [Context: {', '.join(context)}]" if context else masked_query

    @staticmethod
    def _build_rag_prompt(
        masked_query: str,
        slots: SlotState | None,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]] | None,
        employee_grade: str | None = None,
        city_tier: str | None = None,
        policy_config: AdminPolicyConfig | None = None,
    ) -> str:
        excerpts = "\n\n".join(
            f"[{c.section} — {c.title}]\n{c.text}" for c in chunks
        )
        parts: list[str] = [f"POLICY EXCERPTS:\n{excerpts}"]
        if slots is not None:
            parts.append(f"ACTIVE STRUCTURED SLOTS: {slots.to_compact_str()}")
        if employee_grade or city_tier:
            parts.append(
                "EMPLOYEE AUDIT CONTEXT: "
                f"grade={employee_grade or 'not supplied'}, city_tier={city_tier or 'not supplied'}"
            )
        if policy_config is not None:
            parts.append(
                "ACTIVE CONFIGURED CAPS (INR): "
                f"ACCOMMODATION Associate Non-Metro ₹{policy_config.accommodation_associate_non_metro_cap_inr:,.0f}/night; "
                f"Associate Metro ₹{policy_config.accommodation_associate_metro_cap_inr:,.0f}/night; "
                f"Manager Non-Metro ₹{policy_config.accommodation_manager_non_metro_cap_inr:,.0f}/night; "
                f"Manager Metro ₹{policy_config.accommodation_manager_metro_cap_inr:,.0f}/night; "
                f"DA Associate Non-Metro ₹{policy_config.da_associate_non_metro_cap_inr:,.0f}/day; "
                f"Associate Metro ₹{policy_config.da_associate_metro_cap_inr:,.0f}/day; "
                f"Manager Non-Metro ₹{policy_config.da_manager_non_metro_cap_inr:,.0f}/day; "
                f"Manager Metro ₹{policy_config.da_manager_metro_cap_inr:,.0f}/day."
            )
        if history:
            hist_str = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in history[-10:])
            parts.append(f"CONVERSATION HISTORY:\n{hist_str}")
        parts.append(f"EMPLOYEE QUESTION:\n{masked_query}")
        return "\n\n".join(parts)

    def _get_active_policy_config(self) -> AdminPolicyConfig:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT config_json FROM admin_policy_config WHERE id = 1"
            ).fetchone()
        return AdminPolicyConfig(**json.loads(row["config_json"])) if row else AdminPolicyConfig()
