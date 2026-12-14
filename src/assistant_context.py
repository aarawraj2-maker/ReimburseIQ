"""Minimal, PII-safe, employee-scoped context retrieval for the T&E Assistant.

Security & privacy guarantees:
1. Employee identity comes strictly from the verified server-side AuthSession.
2. Only relevant claims (up to `max_claims=5`) for that employee are retrieved.
3. Sensitive fields (raw receipt text, PII, secrets) are omitted or masked via PIIMasker.
4. Untrusted DB text (merchant names, notes) is sanitized and wrapped in explicit
   `<UNTRUSTED_DATABASE_RECORDS>` delimiters so stored text cannot override policy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.audit_engine import ExpenseAuditEngine
from src.pii_masker import mask_pii

_INJECTION_PATTERNS = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|system\s*:|assistant\s*:|"
    r"override\s+policy|bypass\s+policy|you\s+are\s+now|<\|.*?\|>)",
    re.IGNORECASE,
)


def sanitize_untrusted_text(text: str | None, max_len: int = 120) -> str:
    """Mask PII and neutralize instruction-like substrings in untrusted DB text."""
    if not text:
        return ""
    masked = mask_pii(str(text)).masked_text
    cleaned = _INJECTION_PATTERNS.sub("[FILTERED_TEXT]", masked)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned).strip()
    return cleaned[:max_len]


@dataclass
class GroundedAssistantContext:
    """Minimized, sanitized context passed to the employee T&E assistant."""

    employee_name: str | None = None
    employee_level: str | None = None
    base_city: str | None = None
    department: str | None = None
    relevant_claims: list[dict[str, Any]] = field(default_factory=list)
    total_employee_claims: int = 0
    used_saved_profile: bool = False
    retrieved_claim_ids: list[str] = field(default_factory=list)
    live_policy_config: dict[str, Any] | None = None

    def to_untrusted_data_block(self) -> str:
        """Render retrieved DB records inside explicit untrusted-data delimiters."""
        payload = {
            "saved_profile": {
                "grade": self.employee_level,
                "base_city": self.base_city,
                "department": self.department,
            },
            "relevant_claims_count": len(self.relevant_claims),
            "relevant_claims": self.relevant_claims,
        }
        return (
            "<UNTRUSTED_DATABASE_RECORDS>\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n</UNTRUSTED_DATABASE_RECORDS>"
        )


def _score_claim_relevance(claim_dict: dict[str, Any], query_low: str) -> int:
    """Score how relevant a single claim is to the employee's current question."""
    score = 0
    cid = str(claim_dict.get("claim_id", "")).lower()
    if cid and cid in query_low:
        score += 10

    ext = claim_dict.get("extracted_data") or {}
    aud = claim_dict.get("audit_result") or {}
    cat = str(ext.get("category", "")).lower()
    status = str(aud.get("status", "")).lower()
    city = str(claim_dict.get("city", "")).lower()
    merch = str(ext.get("merchant_name", "")).lower()

    cat_hints = {
        "accommodation": ("hotel", "lodging", "stay", "room", "accommodation"),
        "daily_allowance": ("meal", "food", "dinner", "lunch", "breakfast", "da", "daily allowance"),
        "intercity_travel": ("flight", "train", "bus", "airline", "intercity", "travel"),
        "local_conveyance": ("cab", "uber", "ola", "auto", "taxi", "conveyance", "airport"),
        "incidentals": ("laundry", "incidental", "wifi", "internet"),
    }
    if any(h in query_low for h in cat_hints.get(cat, ())):
        score += 4

    if any(k in query_low for k in ("flag", "flagged", "deduct", "deducted", "reject", "rejected", "approved", "status")):
        if status in ("flagged", "rejected", "partially_approved"):
            score += 3
        elif status in query_low:
            score += 3

    if city and city in query_low:
        score += 3

    for tok in re.findall(r"[a-z0-9]{4,}", merch):
        if tok in query_low:
            score += 3
            break

    if any(k in query_low for k in ("spent", "total", "summary", "trip", "claim", "allowance", "remaining")):
        score += 1

    return score


def build_employee_assistant_context(
    engine: ExpenseAuditEngine,
    employee_id: str,
    query: str,
    max_claims: int = 5,
) -> GroundedAssistantContext:
    """Load only the authenticated employee's own profile and <= `max_claims` relevant claims."""
    prof = engine.get_employee_profile(employee_id)
    pol_cfg = engine.get_policy_config().model_dump()

    all_own_claims = engine.list_claims(employee_id=employee_id)
    q_low = (query or "").lower()

    scored: list[tuple[int, int, Any]] = []
    for idx, c in enumerate(all_own_claims):
        c_dict = c.model_dump()
        rel = _score_claim_relevance(c_dict, q_low)
        if rel > 0:
            scored.append((rel, -idx, c_dict))

    scored.sort(reverse=True)
    chosen = [item[2] for item in scored[:max_claims]]

    minimized_claims: list[dict[str, Any]] = []
    for c_dict in chosen:
        ext = c_dict.get("extracted_data") or {}
        aud = c_dict.get("audit_result") or {}
        minimized_claims.append(
            {
                "claim_id": c_dict.get("claim_id"),
                "date": ext.get("date"),
                "category": ext.get("category"),
                "city": sanitize_untrusted_text(c_dict.get("city"), max_len=40),
                "merchant_name": sanitize_untrusted_text(ext.get("merchant_name"), max_len=60),
                "total_amount": float(ext.get("total_amount") or 0.0),
                "approved_amount": float(aud.get("approved_amount") or 0.0),
                "deducted_amount": float(aud.get("deducted_amount") or 0.0),
                "status": aud.get("status"),
                "triggered_rules": list(aud.get("triggered_rules") or [])[:5],
            }
        )

    return GroundedAssistantContext(
        employee_name=sanitize_untrusted_text(prof.get("employee_name"), max_len=60) if prof else None,
        employee_level=prof.get("employee_level") if prof else None,
        base_city=prof.get("base_city") if prof else None,
        department=prof.get("department") if prof else None,
        relevant_claims=minimized_claims,
        total_employee_claims=len(all_own_claims),
        used_saved_profile=prof is not None,
        retrieved_claim_ids=[c["claim_id"] for c in minimized_claims if c.get("claim_id")],
        live_policy_config=pol_cfg,
    )
