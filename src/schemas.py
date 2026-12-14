"""Pydantic schemas shared across the 8-stage ReimburseIQ pipeline, API, and UI."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class SlotState(BaseModel):
    """Structured employee and expense context persisted per conversation."""

    grade: str | None = None          # L1..L5
    city: str | None = None           # e.g., "Pune", "Mumbai"
    city_tier: str | None = None      # "tier_1", "tier_2", "tier_3"
    trip_type: str | None = None      # "domestic", "international"
    expense_type: str | None = None   # "hotel", "meal", "internet", etc.

    def slots_key(self) -> str:
        """Canonical deterministic key for slot-gated semantic cache matching."""
        parts = [
            f"grade={self.grade or '*'}",
            f"city={(self.city or '*').lower()}",
            f"city_tier={self.city_tier or '*'}",
            f"trip_type={self.trip_type or '*'}",
            f"expense_type={self.expense_type or '*'}",
        ]
        return "|".join(parts)

    def to_compact_str(self) -> str:
        """Compact representation passed to Tier 2/3 LLMs instead of full raw history."""
        active = []
        if self.grade:
            active.append(f"grade={self.grade}")
        if self.city:
            active.append(f"city={self.city}")
        if self.city_tier:
            active.append(f"city_tier={self.city_tier}")
        if self.trip_type:
            active.append(f"trip_type={self.trip_type}")
        if self.expense_type:
            active.append(f"expense_type={self.expense_type}")
        return ", ".join(active) if active else "none"


class PIIMaskResult(BaseModel):
    """Output of deterministic PII redaction prior to storage or LLM calls."""

    masked_text: str
    redactions: dict[str, int] = Field(default_factory=dict)
    total_redacted: int = 0


class StageTelemetry(BaseModel):
    """Per-stage execution trace and INR shadow compute cost."""

    stage: str
    ran: bool
    skipped_reason: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_inr: float = 0.0
    detail: str | None = None


class CostReceipt(BaseModel):
    """Itemized INR cost receipt comparing ReimburseIQ vs Naive Baseline."""

    total_cost_inr: float
    naive_baseline_cost_inr: float
    savings_inr: float
    savings_pct: float
    tier_resolved: int
    tier_label: str
    model_used: str
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    what_it_didnt_cost: list[str] = Field(default_factory=list)
    stages: list[StageTelemetry] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """Policy chunk returned by hybrid retrieval and optional FlashRank reranking."""

    chunk_id: str
    section: str
    title: str
    text: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None


class ConfidenceBreakdown(BaseModel):
    """Three-signal confidence evaluation for Tier 2 -> Tier 3 escalation."""

    retrieval_score: float = 0.0
    citation_score: float = 0.0
    self_check_score: float = 0.0
    combined_score: float = 0.0
    cited_sections: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """Incoming API query payload."""

    query: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str = Field(default="default", min_length=1, max_length=128)
    cost_optimization_enabled: bool = True
    bypass_cache: bool = False
    employee_grade: Literal["ASSOCIATE", "MANAGER"] | None = None
    city_tier: Literal["METRO", "NON_METRO"] | None = None


class QueryResponse(BaseModel):
    """Full response returned by `/query` with answer, slots, citations, and cost receipt."""

    conversation_id: str
    query_masked: str
    answer: str
    tier: int
    tier_label: str
    mode: Literal["optimized", "naive_baseline"]
    slots: SlotState
    citations: list[str] = Field(default_factory=list)
    confidence: ConfidenceBreakdown
    pii_redacted: dict[str, int] = Field(default_factory=dict)
    cost_receipt: CostReceipt
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    needs_clarification: bool = False
    escalated_to_hr: bool = False
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ==============================================================================
# Deterministic Receipt Audit & Enterprise FinOps Schemas
# ==============================================================================


StandardCategory = Literal[
    "INTERCITY_TRAVEL",
    "ACCOMMODATION",
    "DAILY_ALLOWANCE",
    "LOCAL_CONVEYANCE",
    "INCIDENTALS",
]


class ReceiptLineItem(BaseModel):
    """Single extracted line item from a corporate receipt."""

    date: str | None = None
    description: str = Field(default="")
    debit: float | None = None
    credit: float | None = None
    item_name: str = Field(default="")
    item: str = Field(default="")
    amount: float = 0.0
    is_restricted: bool = False

    def model_post_init(self, __context: Any) -> None:
        label = self.description or self.item_name or self.item
        if label:
            self.description = label
            self.item_name = label
            self.item = label
        if self.debit is not None and self.amount == 0.0:
            self.amount = float(self.debit)
        elif self.amount != 0.0 and self.debit is None and self.credit is None:
            self.debit = float(self.amount)


class ReceiptExtraction(BaseModel):
    """Constrained multimodal extraction schema (`temperature=0.0`, JSON mode)."""

    merchant: str | None = None
    merchant_name: str | None = None
    supplier_gstin: str | None = None
    buyer_gstin: str | None = None
    invoice_no: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    date: str | None = None
    check_in: str | None = None
    check_out: str | None = None
    nights: int | None = None
    receipt_time: str | None = None
    category: StandardCategory = "INCIDENTALS"
    city: str | None = None
    is_direct_company_billed: bool = False
    is_booking_screenshot_only: bool = False
    is_blurry: bool = False
    line_items: list[ReceiptLineItem] = Field(default_factory=list)
    subtotal: float = 0.0
    tax_total: float | None = None
    tax_gst: float = 0.0
    grand_total: float | None = None
    total_amount: float = 0.0
    amount_in_words: str | None = None
    refund_amount: float | None = None
    gstin: str | None = None
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    def model_post_init(self, __context: Any) -> None:
        if self.merchant and not self.merchant_name:
            self.merchant_name = self.merchant
        elif self.merchant_name and not self.merchant:
            self.merchant = self.merchant_name
        if self.supplier_gstin and not self.gstin:
            self.gstin = self.supplier_gstin
        elif self.gstin and not self.supplier_gstin:
            self.supplier_gstin = self.gstin
        if self.invoice_no and not self.invoice_number:
            self.invoice_number = self.invoice_no
        elif self.invoice_number and not self.invoice_no:
            self.invoice_no = self.invoice_number
        if self.tax_total is not None and self.tax_gst == 0.0:
            self.tax_gst = float(self.tax_total)
        elif self.tax_gst != 0.0 and self.tax_total is None:
            self.tax_total = float(self.tax_gst)
        if self.grand_total is not None and self.total_amount == 0.0:
            self.total_amount = float(self.grand_total)
        elif self.total_amount != 0.0 and self.grand_total is None:
            self.grand_total = float(self.total_amount)
        # Normalize DD/MM/YYYY invoice_date -> YYYY-MM-DD date if needed
        if self.invoice_date and not self.date:
            d_txt = self.invoice_date.strip()
            if "/" in d_txt and len(d_txt) == 10:
                dd, mm, yyyy = d_txt.split("/", 2)
                if len(yyyy) == 4:
                    self.date = f"{yyyy}-{mm}-{dd}"
            else:
                self.date = d_txt
        elif self.date and not self.invoice_date:
            d_txt = self.date.strip()
            if "-" in d_txt and len(d_txt) == 10:
                yyyy, mm, dd = d_txt.split("-", 2)
                if len(yyyy) == 4:
                    self.invoice_date = f"{dd}/{mm}/{yyyy}"


class ExtractedReceiptData(ReceiptExtraction):
    """Step-1 extracted fields enriched with deterministic math & metadata."""

    employee_grade: str | None = None
    city_tier: Literal["METRO", "NON_METRO", "TIER_1", "TIER_2", "TIER_3"] | None = None
    trip_days: int | None = Field(default=None, ge=1)
    math_verified: bool = True
    tampering_detected: bool = False
    tampering_detector_ran: bool = False
    authenticity_score: float | None = None
    blur_score: float | None = None
    needs_human_review: bool = False
    check_statuses: dict[str, str] = Field(default_factory=dict)


class AuditResult(BaseModel):
    """Strict Step-2 deterministic policy audit outcome."""

    status: Literal["APPROVED", "PARTIALLY_APPROVED", "FLAGGED", "REJECTED"]
    approved_amount: float = 0.0
    deducted_amount: float = 0.0
    non_reimbursable_amount: float = 0.0
    triggered_rules: list[str] = Field(default_factory=list)
    audit_reasoning: str
    confidence_score: float = 0.0


def _default_metro_hotel_caps() -> dict[str, float]:
    return {"L1": 3500.0, "L2": 4500.0, "L3": 6000.0, "L4": 8500.0, "L5": 9500.0}


def _default_non_metro_hotel_caps() -> dict[str, float]:
    return {"L1": 2500.0, "L2": 3000.0, "L3": 4000.0, "L4": 5500.0, "L5": 7000.0}


def _default_metro_da_caps() -> dict[str, float]:
    return {"L1": 1200.0, "L2": 1800.0, "L3": 2400.0, "L4": 3000.0, "L5": 5000.0}


def _default_non_metro_da_caps() -> dict[str, float]:
    return {"L1": 800.0, "L2": 1200.0, "L3": 1600.0, "L4": 2200.0, "L5": 3500.0}


class AdminPolicyConfig(BaseModel):
    """Live no-code Admin Policy Configurator parameters across L1–L5 & City Tiers."""

    max_age_days: int = Field(default=30, ge=1, le=365)
    metro_accommodation_caps: dict[str, float] = Field(default_factory=_default_metro_hotel_caps)
    non_metro_accommodation_caps: dict[str, float] = Field(default_factory=_default_non_metro_hotel_caps)
    metro_da_caps: dict[str, float] = Field(default_factory=_default_metro_da_caps)
    non_metro_da_caps: dict[str, float] = Field(default_factory=_default_non_metro_da_caps)
    # Legacy alias fields kept for backward compatibility
    accommodation_associate_non_metro_cap_inr: float = Field(default=2500.0, ge=500.0, le=50000.0)
    accommodation_associate_metro_cap_inr: float = Field(default=3500.0, ge=500.0, le=50000.0)
    accommodation_manager_non_metro_cap_inr: float = Field(default=4000.0, ge=500.0, le=50000.0)
    accommodation_manager_metro_cap_inr: float = Field(default=6000.0, ge=500.0, le=50000.0)
    da_associate_non_metro_cap_inr: float = Field(default=800.0, ge=100.0, le=10000.0)
    da_associate_metro_cap_inr: float = Field(default=1200.0, ge=100.0, le=10000.0)
    da_manager_non_metro_cap_inr: float = Field(default=1800.0, ge=100.0, le=10000.0)
    da_manager_metro_cap_inr: float = Field(default=3000.0, ge=100.0, le=10000.0)
    hotel_cap_inr: float = Field(default=6000.0, ge=500.0, le=50000.0)
    food_cap_inr: float = Field(default=2400.0, ge=100.0, le=10000.0)
    gst_required_threshold_inr: float = Field(default=2500.0, ge=0.0, le=50000.0)
    small_expense_limit_inr: float = Field(default=100.0, ge=0.0, le=5000.0)
    strict_gst_check: bool = True
    confidence_threshold: float = Field(default=0.85, ge=0.70, le=0.99)
    baseline_manual_cost_inr: float = Field(default=250.0, ge=10.0, le=2000.0)


class AuditSubmitRequest(BaseModel):
    """Request payload for submitting a receipt to the 4-step audit engine."""

    receipt_text: str = Field(..., min_length=5, max_length=12000)
    employee_id: str = Field(default="EMP-1042")
    employee_grade: str = Field(default="L4")
    city: str = Field(default="Bengaluru")
    city_tier: str | None = None
    trip_days: int = Field(default=3, ge=1, le=90)
    trip_id: str | None = None
    trip_name: str | None = None
    submission_date: str | None = None
    sample_id: str | None = None


class AuditClaimRecord(BaseModel):
    """Persisted corporate expense claim with extraction, audit, and FinOps metrics."""

    claim_id: str
    trip_id: str | None = None
    trip_name: str | None = None
    employee_id: str
    employee_level: str = "L4"
    city: str = "Bengaluru"
    city_tier: str = "TIER_1"
    trip_days: int = 3
    raw_receipt_text: str
    extracted_data: ExtractedReceiptData
    audit_result: AuditResult
    claim_status: Literal["Claimed", "Pending HR", "Not Claimed"] = "Claimed"
    employee_response: str
    ai_cost_inr: float = 0.0
    manual_baseline_inr: float = 250.0
    savings_inr: float = 0.0
    latency_ms: float = 0.0
    needs_human_review: bool = False
    reviewer_notes: str | None = None
    duplicate_of_claim_id: str | None = None
    created_at: str | None = None


class HumanReviewAction(BaseModel):
    """Human-in-the-Loop review queue action."""

    action: Literal["approve_override", "reject_claim", "adjust_amount", "request_clarification"]
    adjusted_amount: float | None = None
    reviewer_notes: str = ""
