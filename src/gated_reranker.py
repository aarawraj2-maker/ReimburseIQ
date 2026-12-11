"""Stage 6: Margin-gated local CPU reranker using FlashRank (`ms-marco-MiniLM-L-12-v2`).

In optimized mode, FlashRank executes ONLY when `top1_score - top2_score < RERANK_AMBIGUITY_MARGIN`.
In Naive Baseline mode (`force=True`), FlashRank executes unconditionally on every query.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config.settings import get_settings
from src.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Result of gated FlashRank execution."""

    chunks: list[RetrievedChunk]
    ran: bool
    reason: str
    score_margin: float


class GatedReranker:
    """Margin-gated cross-encoder reranker backed by FlashRank."""

    _shared_ranker = None
    _shared_model_name: str | None = None

    def __init__(self, model_name: str | None = None, margin: float | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL
        self.margin = margin if margin is not None else settings.RERANK_AMBIGUITY_MARGIN

    def _get_ranker(self):
        if GatedReranker._shared_ranker is not None and GatedReranker._shared_model_name == self.model_name:
            return GatedReranker._shared_ranker
        try:
            from flashrank import Ranker

            ranker = Ranker(model_name=self.model_name)
            GatedReranker._shared_ranker = ranker
            GatedReranker._shared_model_name = self.model_name
            return ranker
        except Exception as exc:  # pragma: no cover - fallback if offline without cached model
            logger.warning("FlashRank model '%s' unavailable, falling back to lexical overlap: %s", self.model_name, exc)
            return None

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        force: bool = False,
    ) -> RerankResult:
        """Conditionally rerank chunks based on top1 - top2 score margin."""
        if len(chunks) <= 1:
            return RerankResult(
                chunks=chunks,
                ran=False,
                reason="Single or empty chunk list",
                score_margin=1.0,
            )

        margin_observed = round(chunks[0].rrf_score - chunks[1].rrf_score, 4)
        if not force and margin_observed >= self.margin:
            return RerankResult(
                chunks=chunks,
                ran=False,
                reason=f"Skipped: margin {margin_observed:.4f} >= {self.margin:.4f}",
                score_margin=margin_observed,
            )

        ranker = self._get_ranker()
        if ranker is not None:
            from flashrank import RerankRequest

            passages = [{"id": c.chunk_id, "text": c.text, "meta": {"section": c.section}} for c in chunks]
            ranked_items = ranker.rerank(RerankRequest(query=query, passages=passages))
            chunk_map = {c.chunk_id: c for c in chunks}
            reordered: list[RetrievedChunk] = []
            for item in ranked_items:
                c = chunk_map[item["id"]].model_copy()
                c.rerank_score = round(float(item["score"]), 4)
                reordered.append(c)
            return RerankResult(
                chunks=reordered,
                ran=True,
                reason="Forced (Naive Baseline)" if force else f"Ambiguous margin {margin_observed:.4f} < {self.margin:.4f}",
                score_margin=margin_observed,
            )

        # Fallback lexical overlap reranker if FlashRank weights couldn't be fetched offline
        q_terms = set(query.lower().split())
        reordered = []
        for c in chunks:
            copy_c = c.model_copy()
            c_terms = set(c.text.lower().split())
            overlap = len(q_terms & c_terms) / max(len(q_terms), 1)
            copy_c.rerank_score = round(0.5 * c.rrf_score + 0.5 * overlap, 4)
            reordered.append(copy_c)
        reordered.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return RerankResult(
            chunks=reordered,
            ran=True,
            reason="Forced (lexical fallback)" if force else f"Ambiguous margin {margin_observed:.4f} (lexical fallback)",
            score_margin=margin_observed,
        )
