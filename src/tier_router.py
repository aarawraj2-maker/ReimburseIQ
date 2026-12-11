"""Trained & tuned ML Cost-Governance Tier Router (`tier_router.joblib`).

Predicts the optimal execution tier (0..4) and calibrated probabilities from
PII-masked query text + extracted slot/lexical signals in <2 ms on local CPU.
Used by `ReimburseIQPipeline` (when trained artifact exists) to:
1. Catch subtle out-of-scope & HR-dispute escalations (`Tier 4`, ₹0).
2. Route multi-clause edge cases past Tier 1/2 directly to `Tier 3` when
   calibrated probability exceeds the tuned threshold.
3. Defer policy-nuance queries (`Tier 2`) past Tier 1 rules.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from config.settings import PROJECT_ROOT
from src.pii_masker import mask_pii
from src.slot_memory import extract_slots

logger = logging.getLogger(__name__)

DEFAULT_ROUTER_PATH = PROJECT_ROOT / "data" / "storage" / "tier_router.joblib"

_COMPLEX_HINTS_RE = re.compile(
    r"\b(medical\s+emergency|curtailment|verbal(?:ly)?|retrospective|relocat|simultaneously|"
    r"canceled|cancelled|voucher|without\s+pre-approval|cost\s+center|exception|forfeited|"
    r"compare|both|split|airbnb|homestay|weekend|roll(?:ed)?\s+over|combine)\b",
    re.IGNORECASE,
)

_HR_DISPUTE_RE = re.compile(
    r"\b(refusing\s+to\s+sign|personal\s+dispute|fraudulent|duplicate\s+fraud|confidentially|"
    r"harassment|retaliation|hr\s+intervention|whistleblow|flickering|it\s+helpdesk|"
    r"weather|cricket|movie|recipe|horoscope|stock\s+price)\b",
    re.IGNORECASE,
)


class QueryTextExtractor(BaseEstimator, TransformerMixin):
    """Extract PII-masked lowercase query strings for TF-IDF vectorizers."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> list[str]:
        return [mask_pii(str(q)).masked_text.lower() for q in X]


class SlotSignalExtractor(BaseEstimator, TransformerMixin):
    """Extract deterministic slot, PII, and structural signals as a float32 matrix."""

    FEATURE_NAMES = [
        "has_grade",
        "has_city",
        "is_domestic",
        "is_international",
        "has_expense_type",
        "pii_count",
        "word_count_norm",
        "char_len_norm",
        "has_question_mark",
        "complex_hint",
        "hr_or_oos_hint",
        "multi_grade_slash",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        rows = []
        for raw in X:
            q = str(raw)
            pii = mask_pii(q)
            slots = extract_slots(pii.masked_text)
            words = pii.masked_text.split()
            rows.append(
                [
                    1.0 if slots.grade else 0.0,
                    1.0 if (slots.city or slots.city_tier) else 0.0,
                    1.0 if slots.trip_type == "domestic" else 0.0,
                    1.0 if slots.trip_type == "international" else 0.0,
                    1.0 if slots.expense_type else 0.0,
                    float(min(pii.total_redacted, 5)) / 5.0,
                    min(len(words), 50) / 50.0,
                    min(len(pii.masked_text), 300) / 300.0,
                    1.0 if "?" in q else 0.0,
                    1.0 if _COMPLEX_HINTS_RE.search(pii.masked_text) else 0.0,
                    1.0 if _HR_DISPUTE_RE.search(pii.masked_text) else 0.0,
                    1.0 if re.search(r"\bL[1-5]/L[1-5]\b", q, re.IGNORECASE) else 0.0,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


@dataclass
class TierPrediction:
    """Calibrated prediction from the trained TierRouter."""

    predicted_tier: int
    probabilities: dict[int, float]
    route_to_tier4: bool
    route_direct_tier3: bool
    defer_tier1_to_rag: bool


class TierRouter:
    """Wrapper around a trained scikit-learn pipeline + tuned decision thresholds."""

    def __init__(
        self,
        model: Any,
        tier4_prob_threshold: float = 0.80,
        tier3_direct_prob_threshold: float = 0.85,
        tier2_defer_prob_threshold: float = 0.75,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tier4_prob_threshold = tier4_prob_threshold
        self.tier3_direct_prob_threshold = tier3_direct_prob_threshold
        self.tier2_defer_prob_threshold = tier2_defer_prob_threshold
        self.metadata = metadata or {}

    def predict(self, query: str) -> TierPrediction:
        probs_arr = self.model.predict_proba([query])[0]
        classes = [int(c) for c in self.model.classes_]
        probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
        pred_tier = max(probs, key=lambda k: probs[k])

        p4 = probs.get(4, 0.0)
        p3 = probs.get(3, 0.0)
        p2 = probs.get(2, 0.0)

        return TierPrediction(
            predicted_tier=pred_tier,
            probabilities=probs,
            route_to_tier4=(p4 >= self.tier4_prob_threshold),
            route_direct_tier3=(p3 >= self.tier3_direct_prob_threshold),
            defer_tier1_to_rag=(p2 + p3 >= self.tier2_defer_prob_threshold),
        )

    def save(self, path: Path | str = DEFAULT_ROUTER_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "tier4_prob_threshold": self.tier4_prob_threshold,
                "tier3_direct_prob_threshold": self.tier3_direct_prob_threshold,
                "tier2_defer_prob_threshold": self.tier2_defer_prob_threshold,
                "metadata": self.metadata,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Path | str = DEFAULT_ROUTER_PATH) -> "TierRouter | None":
        p = Path(path)
        if not p.exists():
            return None
        try:
            payload = joblib.load(p)
            return cls(
                model=payload["model"],
                tier4_prob_threshold=float(payload.get("tier4_prob_threshold", 0.80)),
                tier3_direct_prob_threshold=float(payload.get("tier3_direct_prob_threshold", 0.85)),
                tier2_defer_prob_threshold=float(payload.get("tier2_defer_prob_threshold", 0.75)),
                metadata=payload.get("metadata", {}),
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to load TierRouter from %s: %s", p, exc)
            return None
