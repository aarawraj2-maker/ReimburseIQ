"""Deterministic Corporate Expense Audit & Reimbursement AI Agent.

Implements:
1. Pillow (`PIL`) receipt image preprocessing: EXIF auto-orientation
   (`ImageOps.exif_transpose`) and max-1600px longest-edge resizing.
2. Step 1 — Constrained Multimodal Extraction (`temperature=0.0`,
   `response_mime_type="application/json"`, strict `ReceiptExtraction` schema),
   with deterministic Indian corporate receipt parser fallback when offline.
3. Step 2 — `evaluate_receipt_deterministic`: Pure Python policy & math engine
   covering `[RULE_MATH_CHECK]`, `[RULE_05_DUPLICATE]`, `[RULE_TA_DIRECT_BILLING]`,
   `[RULE_INVALID_PROOF]`, `[RULE_RESTRICTED_ITEM]`, L1–L5 Metro/Non-Metro
   `ACCOMMODATION` & `DAILY_ALLOWANCE` caps, `INCIDENTALS` laundry check,
   `[RULE_04_GST_COMPLIANCE]`, and `[RULE_01_DATE]`.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Any

from PIL import Image, ImageFilter, ImageOps, ImageStat

from config.settings import get_settings
from src.database import DatabaseManager
from src.llm_client import LLMClient
from src.schemas import (
    AdminPolicyConfig,
    AuditClaimRecord,
    AuditResult,
    AuditSubmitRequest,
    ExtractedReceiptData,
    HumanReviewAction,
    ReceiptExtraction,
    ReceiptLineItem,
)

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a deterministic Corporate Expense Receipt Extraction Agent.
Extract receipt fields strictly into the JSON schema.
Rules:
1. Never guess or fabricate blurred/cut-off merchant names, dates, GSTINs, or totals — return null and lower `extraction_confidence`.
2. Set `is_blurry=true` if the receipt photo is blurry, out-of-focus, or unreadable so the user can be asked to re-upload a clear photo.
3. Extract `receipt_time` in 24-hour `HH:MM` format if printed on the receipt (else null).
4. Set `is_direct_company_billed=true` if marked Corporate Travel Desk, Central Billing, or Company Paid.
5. Set `is_booking_screenshot_only=true` if the image/text is a cab/hotel booking estimate or ride-scheduled screen rather than a completed tax invoice.
6. In `line_items`, include ONLY actual purchased items. Do NOT include Subtotal, CGST, SGST, IGST, or Total Amount lines as line items.
7. Set `is_restricted=true` ONLY for alcohol/IMFL, beer, wine, tobacco, spa, minibar, or personal entertainment."""

_GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
_RESTRICTED_ITEM_RE = re.compile(
    r"\b(imfl|alcohol|beer|wine|whisky|whiskey|vodka|rum|gin|scotch|liquor|cocktail|"
    r"tobacco|cigarette|vape|minibar|mini-bar|spa|massage|salon|pay-per-view|netflix|bar\s+charge)\b",
    re.IGNORECASE,
)
_SUMMARY_LINE_RE = re.compile(
    r"^\s*(?:subtotal|sub\s*total|cgst|sgst|igst|tax\s*gst|gst\s*tax|total\s*gst|total\s*amount|total\s*payable|grand\s*total|total)\b",
    re.IGNORECASE,
)


def preprocess_receipt_image(image_bytes: bytes, max_edge: int = 1600) -> tuple[bytes, Image.Image]:
    """Apply EXIF auto-orientation and resize longest edge to max `1600px`."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")

    w, h = img.size
    longest = max(w, h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    out_buf = io.BytesIO()
    img.save(out_buf, format="JPEG", quality=92, optimize=True)
    return out_buf.getvalue(), img


def detect_image_blur(img: Image.Image, threshold: float = 25.0) -> tuple[bool, float]:
    """Return `(is_blurry, edge_variance)` using interior Laplacian variance on grayscale."""
    gray = img.convert("L").resize((512, 512), Image.Resampling.BILINEAR)
    laplacian = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)
    edges = gray.filter(laplacian).crop((6, 6, 506, 506))
    stat = ImageStat.Stat(edges)
    variance = float(stat.var[0]) if stat.var else 0.0
    return (variance < threshold), round(variance, 2)


def _normalize_grade(raw_grade: str | None) -> str:
    if not raw_grade:
        return "L4"
    g = raw_grade.strip().upper()
    if g in {"L1", "L2", "L3", "L4", "L5"}:
        return g
    if g == "ASSOCIATE":
        return "L1"
    if g == "MANAGER":
        return "L3"
    return "L4"


def map_city_to_tier(city: str | None) -> tuple[str, str]:
    """Map an Indian city name to `(canonical_city, 'TIER_1'|'TIER_2'|'TIER_3')`."""
    from src.te_assistant import TIER_1_ALIASES, TIER_2_ALIASES

    raw = (city or "Bengaluru").strip()
    key = raw.lower()
    if key in TIER_1_ALIASES:
        return TIER_1_ALIASES[key], "TIER_1"
    if key in TIER_2_ALIASES:
        return TIER_2_ALIASES[key], "TIER_2"
    return raw.title() or "Other", "TIER_3"


def _compute_claim_status(audit_status: str) -> str:
    if audit_status in ("APPROVED", "PARTIALLY_APPROVED"):
        return "Claimed"
    if audit_status == "FLAGGED":
        return "Pending HR"
    return "Not Claimed"


def get_sample_receipts() -> list[dict[str, str]]:
    """Return 6 realistic 1-click Indian corporate receipt edge-case scenarios."""
    recent_date = (date.today() - timedelta(days=4)).isoformat()
    dup_date = (date.today() - timedelta(days=6)).isoformat()
    return [
        {
            "sample_id": "clean_hotel",
            "title": "1. Clean Metro Hotel (₹4,500 + GST)",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"TAX INVOICE\n"
                f"Merchant: Taj Ginger Hotel Bengaluru\n"
                f"Invoice No: INV-BLR-88412\n"
                f"Date: {recent_date}\n"
                f"Category: ACCOMMODATION\n"
                f"GSTIN: 29AABCT1332L1ZZ\n"
                f"Line Items:\n"
                f"- Executive Room Tariff (1 Night): ₹4,500.00\n"
                f"Subtotal: ₹4,500.00\n"
                f"CGST (6%) + SGST (6%): ₹540.00\n"
                f"Total Amount: ₹5,040.00\n"
            ),
        },
        {
            "sample_id": "dinner_restricted",
            "title": "2. Dinner w/ Restricted IMFL",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"RESTAURANT TAX INVOICE\n"
                f"Merchant: Toit Brewpub Indiranagar\n"
                f"Invoice No: INV-TOIT-44109\n"
                f"Date: {recent_date}\n"
                f"Category: DAILY_ALLOWANCE\n"
                f"GSTIN: 29AAACT5120M1Z4\n"
                f"Line Items:\n"
                f"- Wood-Fired Pizza & Pasta: ₹850.00\n"
                f"- IMFL Craft Beer Pitcher (Alcohol): ₹450.00\n"
                f"Subtotal: ₹1,300.00\n"
                f"CGST (2.5%) + SGST (2.5%): ₹65.00\n"
                f"Total Amount: ₹1,365.00\n"
            ),
        },
        {
            "sample_id": "missing_gstin",
            "title": "3. High-Value Missing GSTIN",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"HOTEL BILL SUMMARY\n"
                f"Merchant: Grand Orchid Suites Pune\n"
                f"Invoice No: INV-PNQ-99201\n"
                f"Date: {recent_date}\n"
                f"Category: ACCOMMODATION\n"
                f"GSTIN: MISSING\n"
                f"Line Items:\n"
                f"- Deluxe Room Stay (1 Night): ₹3,500.00\n"
                f"Subtotal: ₹3,500.00\n"
                f"Tax GST: ₹420.00\n"
                f"Total Amount: ₹3,920.00\n"
            ),
        },
        {
            "sample_id": "math_mismatch_cab",
            "title": "4. Math Mismatch Cab Receipt",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"CAB TAX INVOICE\n"
                f"Merchant: Uber India Systems Pvt Ltd\n"
                f"Invoice No: UBR-BLR-55192\n"
                f"Date: {recent_date}\n"
                f"Category: LOCAL_CONVEYANCE\n"
                f"GSTIN: 29AABCU9603R1ZM\n"
                f"Line Items:\n"
                f"- Kempegowda Airport to Indiranagar Ride: ₹600.00\n"
                f"Subtotal: ₹600.00\n"
                f"Tax GST: ₹30.00\n"
                f"Total Amount: ₹750.00\n"
            ),
        },
        {
            "sample_id": "corp_billed_flight",
            "title": "5. Corp Travel Desk Flight",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"TAX INVOICE — CORPORATE TRAVEL DESK (CENTRAL BILLING)\n"
                f"Merchant: Air India Corporate Travel Desk\n"
                f"Invoice No: AI-CORP-90211\n"
                f"Date: {recent_date}\n"
                f"Category: INTERCITY_TRAVEL\n"
                f"Billing Mode: Company Paid / Direct Corporate Billing\n"
                f"GSTIN: 07AABCA1234B1Z2\n"
                f"Line Items:\n"
                f"- Domestic Economy Flight DEL -> BLR: ₹7,400.00\n"
                f"Subtotal: ₹7,400.00\n"
                f"Tax GST: ₹370.00\n"
                f"Total Amount: ₹7,770.00\n"
            ),
        },
        {
            "sample_id": "laundry_folio",
            "title": "6. Multi-Day Laundry Folio",
            "trip_name": "Bengaluru Client Visit - 3 Days",
            "receipt_text": (
                f"HOTEL LAUNDRY FOLIO\n"
                f"Merchant: Taj Ginger Hotel Laundry\n"
                f"Invoice No: LND-BLR-3104\n"
                f"Date: {recent_date}\n"
                f"Category: INCIDENTALS\n"
                f"GSTIN: 29AABCT1332L1ZZ\n"
                f"Line Items:\n"
                f"- Express Shirt & Trouser Pressing (3-Day Trip): ₹600.00\n"
                f"Subtotal: ₹600.00\n"
                f"Tax GST: ₹50.00\n"
                f"Total Amount: ₹650.00\n"
            ),
        },
    ]


def evaluate_receipt_deterministic(
    extracted: ExtractedReceiptData,
    config: AdminPolicyConfig,
    employee_level: str = "L4",
    city_tier: str = "TIER_1",
    trip_days: int = 3,
    duplicate_claim_id: str | None = None,
    duplicate_kind: str | None = None,
    submission_date: date | None = None,
) -> tuple[AuditResult, str, bool]:
    """Step 2: Pure deterministic Python policy & math engine.

    Returns `(audit_result, employee_response, needs_human_review)`.
    """
    sub_date = submission_date or date.today()
    level = _normalize_grade(employee_level)
    raw_tier = str(city_tier or "TIER_1").upper()
    tier = "METRO" if raw_tier in ("METRO", "TIER_1") else "NON_METRO"

    triggered: list[str] = []
    reasons: list[str] = []

    math_verified = abs((extracted.subtotal + extracted.tax_gst) - extracted.total_amount) <= 2.0
    extracted.math_verified = math_verified
    conf = float(extracted.extraction_confidence)
    needs_review = extracted.needs_human_review or (not math_verified) or (conf < config.confidence_threshold)

    # 0. Blurry photo quality check -> Block without processing as valid
    if extracted.is_blurry:
        triggered.append("RULE_BLURRY_PHOTO")
        return (
            AuditResult(
                status="REJECTED",
                approved_amount=0.0,
                deducted_amount=extracted.total_amount,
                non_reimbursable_amount=extracted.total_amount,
                triggered_rules=triggered,
                audit_reasoning="Uploaded receipt photo is too blurry or unreadable to verify [RULE_BLURRY_PHOTO].",
                confidence_score=min(conf, 0.45),
            ),
            "Photo is too blurry. Please upload a clear photo.",
            False,
        )

    # 0b. Small Expense Limit -> Auto-Reject directly (never routed to HR review)
    if 0 < extracted.total_amount < config.small_expense_limit_inr:
        triggered.append("RULE_SMALL_EXPENSE_LIMIT")
        reasoning = (
            f"Expense amount ₹{extracted.total_amount:,.2f} is below the minimum limit of "
            f"₹{config.small_expense_limit_inr:,.2f}. Rejected directly per company policy [RULE_SMALL_EXPENSE_LIMIT]."
        )
        return (
            AuditResult(
                status="REJECTED",
                approved_amount=0.0,
                deducted_amount=extracted.total_amount,
                non_reimbursable_amount=extracted.total_amount,
                triggered_rules=triggered,
                audit_reasoning=reasoning,
                confidence_score=conf,
            ),
            f"Rejected: Expenses below ₹{config.small_expense_limit_inr:,.0f} are not eligible for reimbursement ([RULE_SMALL_EXPENSE_LIMIT]).",
            False,
        )

    # 1. Tampering Detection -> Auto-Reject (never routed to HR)
    if extracted.tampering_detected:
        triggered.append("RULE_TAMPERING_DETECTED")
        reasoning = (
            f"Metadata/tampering anomaly detected (authenticity {extracted.authenticity_score*100:.0f}%). "
            f"Auto-rejected by ML Audit Model [RULE_TAMPERING_DETECTED]."
        )
        return (
            AuditResult(
                status="REJECTED",
                approved_amount=0.0,
                deducted_amount=extracted.total_amount,
                non_reimbursable_amount=extracted.total_amount,
                triggered_rules=triggered,
                audit_reasoning=reasoning,
                confidence_score=conf,
            ),
            "Auto-rejected by ML Audit Model due to document tampering detection ([RULE_TAMPERING_DETECTED]).",
            False,
        )

    # 2. [RULE_05_DUPLICATE] Exact duplicate -> Auto-Reject (not escalated to HR)
    if duplicate_claim_id and duplicate_kind == "EXACT_DUPLICATE":
        triggered.append("RULE_05_DUPLICATE")
        reasoning = (
            f"Exact match on invoice ({extracted.invoice_number}) or GSTIN/merchant/amount/date "
            f"with existing Claim {duplicate_claim_id}. Auto-rejected by ML Model [RULE_05_DUPLICATE]."
        )
        return (
            AuditResult(
                status="REJECTED",
                approved_amount=0.0,
                deducted_amount=extracted.total_amount,
                non_reimbursable_amount=extracted.total_amount,
                triggered_rules=triggered,
                audit_reasoning=reasoning,
                confidence_score=conf,
            ),
            f"Auto-rejected as an exact duplicate of Claim {duplicate_claim_id} ([RULE_05_DUPLICATE]).",
            False,
        )

    # 2b. Time & key-details match or repeat billing anomaly -> Flagged for HR
    if duplicate_claim_id and duplicate_kind in ("REPEAT_BILLING_DIFF_DATE", "TIME_KEY_DETAILS_MATCH"):
        triggered.append("RULE_REPEAT_BILLING_ANOMALY")
        needs_review = True
        reasons.append(
            f"Time and key receipt details match Claim {duplicate_claim_id} (non-exact duplicate) "
            f"— flagged for HR team review [RULE_REPEAT_BILLING_ANOMALY]"
        )

    # 2. [RULE_TA_DIRECT_BILLING]
    if extracted.is_direct_company_billed:
        triggered.append("RULE_TA_DIRECT_BILLING")
        reasoning = (
            f"Receipt is marked Corporate Travel Desk / Direct Company Billing; "
            f"direct reimbursement is blocked to prevent double-claiming [RULE_TA_DIRECT_BILLING]."
        )
        return (
            AuditResult(
                status="REJECTED",
                approved_amount=0.0,
                deducted_amount=extracted.total_amount,
                non_reimbursable_amount=extracted.total_amount,
                triggered_rules=triggered,
                audit_reasoning=reasoning,
                confidence_score=conf,
            ),
            "Blocked: This ticket was billed directly to Corporate Travel Desk ([RULE_TA_DIRECT_BILLING]).",
            False,
        )

    # 3. [RULE_MATH_CHECK]
    if not math_verified:
        triggered.append("RULE_MATH_CHECK")
        needs_review = True
        reasons.append(
            f"Subtotal (₹{extracted.subtotal:,.2f}) + GST (₹{extracted.tax_gst:,.2f}) != "
            f"Total (₹{extracted.total_amount:,.2f}) (> ₹2 tolerance) [RULE_MATH_CHECK]"
        )

    # 4. [RULE_INVALID_PROOF]
    if extracted.is_booking_screenshot_only:
        triggered.append("RULE_INVALID_PROOF")
        needs_review = True
        reasons.append(
            "Uploaded proof is a booking/estimate screenshot rather than a completed tax invoice [RULE_INVALID_PROOF]"
        )

    # 5. [RULE_01_DATE]
    if extracted.date:
        try:
            rec_date = datetime.strptime(extracted.date, "%Y-%m-%d").date()
            age_days = (sub_date - rec_date).days
            if age_days > config.max_age_days:
                triggered.append("RULE_01_DATE")
                needs_review = True
                reasons.append(
                    f"Receipt is {age_days} days old, exceeding the {config.max_age_days}-day window [RULE_01_DATE]"
                )
        except ValueError:
            triggered.append("RULE_01_DATE")
            needs_review = True
            reasons.append("Unparseable receipt date [RULE_01_DATE]")
    else:
        triggered.append("RULE_01_DATE")
        needs_review = True
        reasons.append("Receipt date is missing or unreadable [RULE_01_DATE]")

    # 6. [RULE_RESTRICTED_ITEM] Deduct alcohol/IMFL/tobacco/spa/minibar first
    restricted_total = round(sum(li.amount for li in extracted.line_items if li.is_restricted), 2)
    eligible_subtotal = max(0.0, round(extracted.subtotal - restricted_total, 2))
    non_reimbursable = restricted_total

    if restricted_total > 0:
        triggered.append("RULE_RESTRICTED_ITEM")
        names = ", ".join(li.item_name or li.item for li in extracted.line_items if li.is_restricted)
        reasons.append(f"Deducted restricted item(s) ({names}: ₹{restricted_total:,.2f}) [RULE_RESTRICTED_ITEM]")

    # 7. Standardized Category Caps (L1-L5 x METRO/NON_METRO)
    approved_subtotal = eligible_subtotal
    cat = extracted.category

    if cat == "ACCOMMODATION":
        cap_map = config.metro_accommodation_caps if tier == "METRO" else config.non_metro_accommodation_caps
        hotel_cap = float(cap_map.get(level, 6000.0))
        if eligible_subtotal > hotel_cap:
            excess = round(eligible_subtotal - hotel_cap, 2)
            approved_subtotal = hotel_cap
            non_reimbursable = round(non_reimbursable + excess, 2)
            triggered.append("RULE_ACCOMMODATION_CAP")
            reasons.append(
                f"Room tariff ₹{eligible_subtotal:,.2f} exceeds {level} {tier} cap ₹{hotel_cap:,.2f}/night; "
                f"₹{excess:,.2f} deducted [RULE_ACCOMMODATION_CAP]"
            )
    elif cat == "DAILY_ALLOWANCE":
        da_map = config.metro_da_caps if tier == "METRO" else config.non_metro_da_caps
        da_cap = float(da_map.get(level, 2400.0))
        if eligible_subtotal > da_cap:
            excess = round(eligible_subtotal - da_cap, 2)
            approved_subtotal = da_cap
            non_reimbursable = round(non_reimbursable + excess, 2)
            triggered.append("RULE_DA_CAP")
            reasons.append(
                f"Eligible meal spend ₹{eligible_subtotal:,.2f} exceeds {level} {tier} DA cap ₹{da_cap:,.2f}/day [RULE_DA_CAP]"
            )
    elif cat == "INCIDENTALS":
        is_laundry = any("laundry" in (li.item_name or li.item).lower() for li in extracted.line_items) or (
            extracted.merchant_name and "laundry" in extracted.merchant_name.lower()
        )
        if is_laundry and trip_days < 2:
            triggered.append("RULE_LAUNDRY_MIN_STAY")
            needs_review = True
            reasons.append(
                f"Laundry requires a multi-day trip (>= 2 days); active trip is {trip_days} day(s) [RULE_LAUNDRY_MIN_STAY]"
            )

    # Proportional GST on approved subtotal
    if extracted.subtotal > 0:
        tax_ratio = approved_subtotal / extracted.subtotal
        approved_tax = round(extracted.tax_gst * tax_ratio, 2)
    else:
        approved_tax = 0.0

    approved_amount = round(approved_subtotal + approved_tax, 2)
    deducted_amount = round(max(0.0, extracted.total_amount - approved_amount), 2)

    # 8. [RULE_04_GST_COMPLIANCE]
    gst_invalid = (
        config.strict_gst_check
        and extracted.total_amount > config.gst_required_threshold_inr
        and (not extracted.gstin or not _GSTIN_RE.fullmatch(extracted.gstin.strip()))
    )
    if gst_invalid:
        triggered.append("RULE_04_GST_COMPLIANCE")
        needs_review = True
        reasons.append(
            f"Invoice total ₹{extracted.total_amount:,.2f} > ₹{config.gst_required_threshold_inr:,.2f} "
            f"requires a valid 15-char GSTIN [RULE_04_GST_COMPLIANCE]"
        )

    if conf < config.confidence_threshold:
        needs_review = True
        reasons.append(
            f"Extraction confidence {conf:.2f} below {config.confidence_threshold:.2f} auto-approval threshold"
        )

    # Final status
    if needs_review or gst_invalid or not math_verified:
        status = "FLAGGED"
        emp_msg = (
            f"Flagged for Finance review ({extracted.merchant_name or 'Receipt'}, ₹{extracted.total_amount:,.2f}): "
            f"{'; '.join(reasons)}."
        )
    elif deducted_amount > 0.01:
        status = "PARTIALLY_APPROVED"
        emp_msg = (
            f"Partially approved ₹{approved_amount:,.2f} of ₹{extracted.total_amount:,.2f} "
            f"(deducted ₹{deducted_amount:,.2f}). {'; '.join(reasons)}."
        )
    else:
        status = "APPROVED"
        reasons.append(f"All checks passed ({level} • {tier} • {cat})")
        emp_msg = f"Approved! ₹{approved_amount:,.2f} for {extracted.merchant_name} is cleared for payout."

    return (
        AuditResult(
            status=status,  # type: ignore[arg-type]
            approved_amount=approved_amount,
            deducted_amount=deducted_amount,
            non_reimbursable_amount=round(non_reimbursable, 2),
            triggered_rules=triggered,
            audit_reasoning=". ".join(reasons) + ".",
            confidence_score=round(conf, 4),
        ),
        emp_msg,
        needs_review,
    )


class ExpenseAuditEngine:
    """Two-step multimodal/deterministic receipt extractor + policy rule evaluator."""

    def __init__(
        self,
        db: DatabaseManager | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        settings = get_settings()
        self.db = db or DatabaseManager(settings.sqlite_path)
        self.llm = llm_client or LLMClient(settings)
        self._seed_initial_data()
        self._seed_employee_profiles()

    # ------------------------------------------------------------------
    # Policy Configuration Persistence
    # ------------------------------------------------------------------
    def get_policy_config(self) -> AdminPolicyConfig:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT config_json FROM admin_policy_config WHERE id = 1"
            ).fetchone()
        if not row:
            cfg = AdminPolicyConfig()
            self.save_policy_config(cfg)
            return cfg
        return AdminPolicyConfig(**json.loads(row["config_json"]))

    def save_policy_config(self, cfg: AdminPolicyConfig) -> AdminPolicyConfig:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO admin_policy_config (id, config_json, updated_at)
                VALUES (1, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    config_json = excluded.config_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (cfg.model_dump_json(),),
            )
        return cfg

    def _seed_initial_data(self) -> None:
        with self.db.connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS c FROM expense_claims").fetchone()["c"]
        if cnt > 0:
            return

        dup_date = (date.today() - timedelta(days=6)).isoformat()
        seed_text = (
            f"TAX INVOICE\n"
            f"Merchant: IndiGo Airlines (InterGlobe Aviation)\n"
            f"Invoice No: 6E-DEL-BLR-7741\n"
            f"Date: {dup_date}\n"
            f"Category: INTERCITY_TRAVEL\n"
            f"GSTIN: 07AABCI2726B1Z2\n"
            f"Line Items:\n"
            f"- Domestic Economy Flight DEL -> BLR: ₹6,200.00\n"
            f"Subtotal: ₹6,200.00\n"
            f"Tax GST: ₹310.00\n"
            f"Total Amount: ₹6,510.00\n"
        )
        self.submit_claim(
            AuditSubmitRequest(
                receipt_text=seed_text,
                employee_id="EMP-1042",
                employee_grade="L3",
                city_tier="METRO",
                trip_days=3,
                trip_id="TRIP-BLR-2026",
                trip_name="Bengaluru Client Visit - 3 Days",
                sample_id="seed_flight",
            ),
            force_claim_id="CLM-1001",
        )

    # ------------------------------------------------------------------
    # Step 1: Constrained Multimodal / Text Extraction
    # ------------------------------------------------------------------
    def _extract_from_image_gemini(self, image_bytes: bytes, filename: str) -> tuple[ReceiptExtraction, float]:
        """Use Gemini Vision (`gemini-2.5-flash`) with `response_mime_type=application/json`."""
        from google import genai
        from google.genai import types

        settings = get_settings()
        processed_bytes, _ = preprocess_receipt_image(image_bytes)
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        resp = client.models.generate_content(
            model=settings.GEMINI_LARGE_MODEL,
            contents=[
                types.Part.from_bytes(data=processed_bytes, mime_type="image/jpeg"),
                f"Extract structured receipt fields from uploaded file '{filename}'.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=EXTRACTION_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ReceiptExtraction,
            ),
        )
        raw_json = resp.text or "{}"
        parsed = ReceiptExtraction.model_validate_json(raw_json)
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 450)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 180)
        ai_cost = round((in_tok / 1000.0) * 0.11 + (out_tok / 1000.0) * 0.33, 4)
        return parsed, max(ai_cost, 1.50)

    def _extract_receipt(
        self,
        receipt_text: str,
        image_bytes: bytes | None = None,
        filename: str = "receipt.jpg",
    ) -> tuple[ExtractedReceiptData, float]:
        """Return `(ExtractedReceiptData, ai_cost_inr)`."""
        settings = get_settings()

        if image_bytes is not None and settings.GEMINI_API_KEY.strip():
            try:
                ext, ai_cost = self._extract_from_image_gemini(image_bytes, filename)
                data = ExtractedReceiptData(**ext.model_dump())
                return data, ai_cost
            except Exception as exc:
                logger.warning("Gemini Vision extraction fallback: %s", exc)

        if image_bytes is not None:
            # Offline/zero-key image preprocessing + metadata fallback
            _, img = preprocess_receipt_image(image_bytes)
            if not receipt_text.strip() or receipt_text.startswith("[Uploaded Image"):
                # Provide deterministic low-confidence extraction so it safely routes to HITL
                return (
                    ExtractedReceiptData(
                        merchant_name=f"Uploaded Receipt ({filename})",
                        invoice_number=None,
                        date=date.today().isoformat(),
                        category="INCIDENTALS",
                        line_items=[ReceiptLineItem(item_name=f"Receipt Image ({img.size[0]}x{img.size[1]})", amount=0.0)],
                        subtotal=0.0,
                        tax_gst=0.0,
                        total_amount=0.0,
                        gstin=None,
                        extraction_confidence=0.62,
                        math_verified=True,
                        needs_human_review=True,
                    ),
                    2.40,
                )

        if self.llm.configured_providers() and not image_bytes:
            try:
                resp = self.llm.generate_small(
                    EXTRACTION_SYSTEM_PROMPT,
                    f"Extract strictly into JSON matching ReceiptExtraction:\n\n{receipt_text}",
                    temperature=0.0,
                )
                m = re.search(r"\{.*\}", resp.text, re.DOTALL)
                if m:
                    ext = ReceiptExtraction.model_validate_json(m.group(0))
                    ai_cost = round(
                        (resp.input_tokens / 1000.0) * 0.012 + (resp.output_tokens / 1000.0) * 0.036,
                        4,
                    )
                    return ExtractedReceiptData(**ext.model_dump()), max(ai_cost, 0.50)
            except Exception as exc:
                logger.warning("LLM extraction fallback to deterministic parser: %s", exc)

        return self._deterministic_extract_receipt(receipt_text), 2.40

    @staticmethod
    def _parse_money(raw: str) -> float:
        cleaned = raw.replace(",", "").replace("₹", "").replace("INR", "").replace("Rs.", "").strip()
        try:
            return round(float(cleaned), 2)
        except ValueError:
            return 0.0

    def _deterministic_extract_receipt(self, text: str) -> ExtractedReceiptData:
        """Deterministic Indian corporate receipt parser with edge-case handling."""
        lowered = text.lower()
        confidence = 0.96
        needs_review = False

        is_blurry = any(tok in lowered for tok in ("blurred", "blurry", "unreadable", "???", "[illegible]"))
        if is_blurry:
            needs_review = False
            confidence = min(confidence, 0.45)

        tampering_detected = any(
            tok in lowered for tok in ("tampered", "photoshop", "edited invoice", "fake gstin", "forged")
        )
        authenticity_score = 0.38 if tampering_detected else 0.98
        if tampering_detected:
            confidence = min(confidence, 0.42)

        is_direct_billed = any(
            k in lowered
            for k in ("corporate travel desk", "central billing", "company paid", "direct corporate billing")
        )
        is_booking_only = (
            any(k in lowered for k in ("booking confirmed", "estimated fare", "ride scheduled", "booking screenshot"))
            and "tax invoice" not in lowered
        )
        if is_booking_only:
            needs_review = True
            confidence = min(confidence, 0.72)

        def _find_field(pattern: str) -> str | None:
            m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if not m:
                return None
            val = m.group(1).strip()
            if val.upper() in {"NULL", "NONE", "N/A", "MISSING", "BLURRED", "???"}:
                return None
            return val

        merchant = _find_field(r"(?:Merchant|Vendor|Hotel|Restaurant)\s*:\s*(.+)$")
        if merchant is None:
            for ln in text.splitlines():
                s = ln.strip()
                if s and not s.upper().startswith("TAX INVOICE"):
                    merchant = s[:80]
                    break

        invoice_no = _find_field(r"(?:Invoice\s*No|Invoice\s*Number|Order\s*No|Order\s*Number|Bill\s*No)\s*:\s*([A-Za-z0-9\-/]+)")
        date_str = _find_field(r"Date\s*:\s*(\d{4}-\d{2}-\d{2})")
        time_str = _find_field(r"Time\s*:\s*(\d{1,2}:\d{2}(?:\s*[AP]M)?)")
        if date_str is None:
            needs_review = True
            confidence = min(confidence, 0.75)

        cat_raw = (_find_field(r"Category\s*:\s*([A-Z_]+)") or "").upper()
        cat_alias = {"HOTEL": "ACCOMMODATION", "FOOD": "DAILY_ALLOWANCE", "TRAVEL": "INTERCITY_TRAVEL"}
        cat_raw = cat_alias.get(cat_raw, cat_raw)
        valid_cats = {"INTERCITY_TRAVEL", "ACCOMMODATION", "DAILY_ALLOWANCE", "LOCAL_CONVEYANCE", "INCIDENTALS"}
        if cat_raw not in valid_cats:
            if any(k in lowered for k in ("hotel", "room", "stay", "suites", "guesthouse")):
                cat_raw = "ACCOMMODATION"
            elif any(k in lowered for k in ("airline", "flight", "indigo", "vistara", "train", "rail")):
                cat_raw = "INTERCITY_TRAVEL"
            elif any(k in lowered for k in ("uber", "ola", "cab", "taxi", "auto", "metro", "airport")):
                cat_raw = "LOCAL_CONVEYANCE"
            elif any(k in lowered for k in ("restaurant", "brewpub", "cafe", "dinner", "lunch", "food", "meal")):
                cat_raw = "DAILY_ALLOWANCE"
            else:
                cat_raw = "INCIDENTALS"

        gstin_line = _find_field(r"(?:GSTIN|GST\s*No\.?)\s*:\s*(.+)$")
        gstin_match = _GSTIN_RE.search(gstin_line or text)
        gstin = gstin_match.group(1) if gstin_match else None

        # Extract line items (strictly excluding Subtotal/CGST/SGST/Total summary lines)
        line_items: list[ReceiptLineItem] = []
        for m in re.finditer(
            r"^\s*[-*•]\s*(.+?)\s*[:\-]\s*(?:₹|INR|Rs\.?)?\s*([\d,]+(?:\.\d{1,2})?)",
            text,
            re.MULTILINE,
        ):
            item_name = m.group(1).strip()
            if _SUMMARY_LINE_RE.match(item_name):
                continue
            amt = self._parse_money(m.group(2))
            restricted = bool(_RESTRICTED_ITEM_RE.search(item_name))
            line_items.append(ReceiptLineItem(item_name=item_name, item=item_name, amount=amt, is_restricted=restricted))

        sub_m = re.search(r"^\s*Subtotal\s*:\s*(?:₹|INR|Rs\.?)?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE | re.MULTILINE)
        tax_m = re.search(
            r"^\s*(?:CGST.*?SGST|Tax\s*GST|GST\s*Tax|Total\s*GST|IGST|Tax)\s*(?:\([^)]*\))?\s*:\s*(?:₹|INR|Rs\.?)?\s*([\d,]+(?:\.\d{1,2})?)",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        tot_m = re.search(
            r"^\s*Total\s*(?:Amount|Payable|Bill)?\s*:\s*(?:₹|INR|Rs\.?)?\s*([\d,]+(?:\.\d{1,2})?)",
            text,
            re.IGNORECASE | re.MULTILINE,
        )

        subtotal = self._parse_money(sub_m.group(1)) if sub_m else round(sum(li.amount for li in line_items), 2)
        tax_gst = self._parse_money(tax_m.group(1)) if tax_m else 0.0
        total_amount = self._parse_money(tot_m.group(1)) if tot_m else round(subtotal + tax_gst, 2)

        if tot_m is None and subtotal == 0.0:
            needs_review = True
            confidence = min(confidence, 0.65)

        math_verified = abs((subtotal + tax_gst) - total_amount) <= 2.0
        if not math_verified:
            needs_review = True
            confidence = min(confidence, 0.74)

        return ExtractedReceiptData(
            merchant_name=merchant,
            invoice_number=invoice_no,
            date=date_str,
            receipt_time=time_str,
            category=cat_raw,  # type: ignore[arg-type]
            is_direct_company_billed=is_direct_billed,
            is_booking_screenshot_only=is_booking_only,
            is_blurry=is_blurry,
            line_items=line_items,
            subtotal=subtotal,
            tax_gst=tax_gst,
            total_amount=total_amount,
            gstin=gstin,
            extraction_confidence=round(confidence, 4),
            math_verified=math_verified,
            tampering_detected=tampering_detected,
            authenticity_score=authenticity_score,
            needs_human_review=needs_review,
        )

    # ------------------------------------------------------------------
    # Duplicate / Repeat-Billing Lookup, Inspect, Submit, Review & ROI
    # ------------------------------------------------------------------
    def _check_duplicate_or_repeat(
        self,
        extracted: ExtractedReceiptData,
        exclude_claim_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Return `(dup_kind, claim_id)` where `dup_kind` is `EXACT_DUPLICATE` or `REPEAT_BILLING_DIFF_DATE`."""
        with self.db.connect() as conn:
            # 1. Exact Invoice / Order Number match -> Auto-Reject
            if extracted.invoice_number:
                rows = conn.execute(
                    """
                    SELECT claim_id FROM expense_claims
                    WHERE LOWER(TRIM(invoice_number)) = LOWER(TRIM(?))
                      AND status != 'REJECTED'
                    ORDER BY created_at ASC LIMIT 1
                    """,
                    (extracted.invoice_number,),
                ).fetchall()
                for r in rows:
                    if r["claim_id"] != exclude_claim_id:
                        return "EXACT_DUPLICATE", str(r["claim_id"])

            # 2. GSTIN + Amount + Date + Time (and Merchant) check
            rows = conn.execute(
                """
                SELECT claim_id, receipt_date, merchant_name, total_amount, extracted_json
                FROM expense_claims
                WHERE status != 'REJECTED'
                ORDER BY created_at ASC
                """,
            ).fetchall()
            cur_gstin = (extracted.gstin or "").strip().upper()
            cur_merch = (extracted.merchant_name or "").strip().lower()
            cur_date = (extracted.date or "").strip()
            cur_time = (extracted.receipt_time or "").strip().lower()

            for r in rows:
                if r["claim_id"] == exclude_claim_id:
                    continue
                prev_ext = json.loads(r["extracted_json"])
                prev_gstin = (prev_ext.get("gstin") or "").strip().upper()
                prev_merch = (r["merchant_name"] or "").strip().lower()
                prev_date = (r["receipt_date"] or "").strip()
                prev_time = (prev_ext.get("receipt_time") or "").strip().lower()
                amt_match = abs(float(r["total_amount"]) - extracted.total_amount) <= 0.01

                # Exact duplicate: GSTIN + Amount + Date (+ Time if present on both)
                if cur_gstin and prev_gstin == cur_gstin and amt_match and cur_date and prev_date == cur_date:
                    if not cur_time or not prev_time or cur_time == prev_time:
                        return "EXACT_DUPLICATE", str(r["claim_id"])

                # Exact duplicate: Merchant + Amount + Date + (matching or empty GSTIN)
                gstin_compatible = (not cur_gstin and not prev_gstin) or (cur_gstin == prev_gstin)
                if cur_merch and prev_merch == cur_merch and amt_match and cur_date and prev_date == cur_date and gstin_compatible:
                    return "EXACT_DUPLICATE", str(r["claim_id"])

                # Time & key-details match (not an exact duplicate) -> Flag for HR Review
                if cur_time and prev_time and cur_time == prev_time:
                    if (cur_gstin and prev_gstin == cur_gstin) or (cur_merch and prev_merch == cur_merch) or amt_match:
                        return "TIME_KEY_DETAILS_MATCH", str(r["claim_id"])

                # Repeat billing on different date with same GSTIN + Merchant + Amount -> Flag for HR Review
                if cur_gstin and prev_gstin == cur_gstin and cur_merch and prev_merch == cur_merch and amt_match and cur_date and prev_date and cur_date != prev_date:
                    return "REPEAT_BILLING_DIFF_DATE", str(r["claim_id"])
        return None, None

    def inspect_receipt(
        self,
        req: AuditSubmitRequest,
        force_claim_id: str | None = None,
        image_bytes: bytes | None = None,
        filename: str = "receipt.jpg",
    ) -> AuditClaimRecord:
        """Run ML extraction & deterministic policy audit WITHOUT writing to SQLite."""
        t0 = time.perf_counter()
        config = self.get_policy_config()
        canon_city, auto_tier = map_city_to_tier(req.city)
        eff_tier = req.city_tier or auto_tier

        extracted, ai_cost = self._extract_receipt(
            req.receipt_text,
            image_bytes=image_bytes,
            filename=filename,
        )
        # Check image blur and EXIF Software tag for tampering tools if image uploaded
        if image_bytes is not None:
            try:
                _, proc_img = preprocess_receipt_image(image_bytes)
                blur_flag, blur_var = detect_image_blur(proc_img)
                extracted.blur_score = blur_var
                if blur_flag:
                    extracted.is_blurry = True
                img_meta = Image.open(io.BytesIO(image_bytes))
                exif_str = str(dict(img_meta.getexif() or {})).lower()
                if any(tool in exif_str for tool in ("photoshop", "gimp", "illustrator", "canva")):
                    extracted.tampering_detected = True
                    extracted.authenticity_score = 0.35
            except Exception:
                pass

        extracted.employee_grade = _normalize_grade(req.employee_grade)
        extracted.city = canon_city
        extracted.city_tier = eff_tier  # type: ignore[assignment]
        extracted.trip_days = req.trip_days

        sub_date = None
        if req.submission_date:
            try:
                sub_date = datetime.strptime(req.submission_date, "%Y-%m-%d").date()
            except ValueError:
                sub_date = None

        dup_kind, dup_id = self._check_duplicate_or_repeat(extracted, exclude_claim_id=force_claim_id)
        audit_res, emp_resp, needs_review = evaluate_receipt_deterministic(
            extracted=extracted,
            config=config,
            employee_level=req.employee_grade,
            city_tier=eff_tier,
            trip_days=req.trip_days,
            duplicate_claim_id=dup_id,
            duplicate_kind=dup_kind,
            submission_date=sub_date,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        claim_id = force_claim_id or f"CLM-{uuid.uuid4().hex[:6].upper()}"
        manual_cost = config.baseline_manual_cost_inr
        return AuditClaimRecord(
            claim_id=claim_id,
            trip_id=req.trip_id,
            trip_name=req.trip_name,
            employee_id=req.employee_id,
            employee_level=extracted.employee_grade or "L4",
            city=canon_city,
            city_tier=eff_tier,
            trip_days=req.trip_days,
            raw_receipt_text=req.receipt_text,
            extracted_data=extracted,
            audit_result=audit_res,
            claim_status=_compute_claim_status(audit_res.status),  # type: ignore[arg-type]
            employee_response=emp_resp,
            ai_cost_inr=ai_cost,
            manual_baseline_inr=manual_cost,
            savings_inr=round(max(0.0, manual_cost - ai_cost), 4),
            latency_ms=latency_ms,
            needs_human_review=needs_review,
            duplicate_of_claim_id=dup_id,
        )

    def submit_claim(
        self,
        req: AuditSubmitRequest,
        force_claim_id: str | None = None,
        image_bytes: bytes | None = None,
        filename: str = "receipt.jpg",
    ) -> AuditClaimRecord:
        preview = self.inspect_receipt(
            req,
            force_claim_id=force_claim_id,
            image_bytes=image_bytes,
            filename=filename,
        )
        extracted = preview.extracted_data
        audit_res = preview.audit_result

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO expense_claims (
                    claim_id, trip_id, trip_name, employee_id, raw_receipt_text,
                    merchant_name, invoice_number, receipt_date, total_amount,
                    status, approved_amount, deducted_amount, extracted_json,
                    audit_json, employee_response, ai_cost_inr, manual_baseline_inr,
                    latency_ms, needs_human_review, duplicate_of_claim_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    preview.claim_id,
                    preview.trip_id,
                    preview.trip_name,
                    preview.employee_id,
                    preview.raw_receipt_text,
                    extracted.merchant_name,
                    extracted.invoice_number,
                    extracted.date,
                    extracted.total_amount,
                    audit_res.status,
                    audit_res.approved_amount,
                    audit_res.deducted_amount,
                    extracted.model_dump_json(),
                    audit_res.model_dump_json(),
                    preview.employee_response,
                    preview.ai_cost_inr,
                    preview.manual_baseline_inr,
                    preview.latency_ms,
                    1 if preview.needs_human_review else 0,
                    preview.duplicate_of_claim_id,
                ),
            )

        return self.get_claim(preview.claim_id)  # type: ignore[return-value]

    def _row_to_claim(self, row) -> AuditClaimRecord:
        ai_cost = float(row["ai_cost_inr"])
        manual = float(row["manual_baseline_inr"])
        raw_ext = json.loads(row["extracted_json"])
        cat_map = {
            "HOTEL": "ACCOMMODATION",
            "FOOD": "DAILY_ALLOWANCE",
            "TRAVEL": "INTERCITY_TRAVEL",
            "OTHER": "INCIDENTALS",
        }
        if raw_ext.get("category") in cat_map:
            raw_ext["category"] = cat_map[raw_ext["category"]]
        ext = ExtractedReceiptData(**raw_ext)
        audit_obj = AuditResult(**json.loads(row["audit_json"]))
        return AuditClaimRecord(
            claim_id=row["claim_id"],
            trip_id=row["trip_id"],
            trip_name=row["trip_name"],
            employee_id=row["employee_id"],
            employee_level=ext.employee_grade or "L4",
            city=ext.city or "Bengaluru",
            city_tier=ext.city_tier or "TIER_1",
            trip_days=ext.trip_days or 3,
            raw_receipt_text=row["raw_receipt_text"],
            extracted_data=ext,
            audit_result=audit_obj,
            claim_status=_compute_claim_status(audit_obj.status),  # type: ignore[arg-type]
            employee_response=row["employee_response"],
            ai_cost_inr=ai_cost,
            manual_baseline_inr=manual,
            savings_inr=round(max(0.0, manual - ai_cost), 4),
            latency_ms=float(row["latency_ms"]),
            needs_human_review=bool(row["needs_human_review"]),
            reviewer_notes=row["reviewer_notes"],
            duplicate_of_claim_id=row["duplicate_of_claim_id"],
            created_at=str(row["created_at"]),
        )

    def get_claim(self, claim_id: str) -> AuditClaimRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM expense_claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
        return self._row_to_claim(row) if row else None

    def list_claims(
        self,
        trip_id: str | None = None,
        only_human_review: bool = False,
        employee_id: str | None = None,
    ) -> list[AuditClaimRecord]:
        sql = "SELECT * FROM expense_claims WHERE 1=1"
        params: list[Any] = []
        if employee_id:
            sql += " AND UPPER(TRIM(employee_id)) = UPPER(TRIM(?))"
            params.append(employee_id)
        if trip_id:
            sql += " AND trip_id = ?"
            params.append(trip_id)
        if only_human_review:
            sql += " AND needs_human_review = 1"
        sql += " ORDER BY created_at DESC, rowid DESC"

        with self.db.connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_claim(r) for r in rows]

    def review_claim(self, claim_id: str, action: HumanReviewAction) -> AuditClaimRecord | None:
        claim = self.get_claim(claim_id)
        if not claim:
            return None

        audit = claim.audit_result.model_copy()
        needs_review = False
        emp_resp = claim.employee_response

        if action.action == "approve_override":
            audit.status = "APPROVED"
            audit.approved_amount = claim.extracted_data.total_amount
            audit.deducted_amount = 0.0
            audit.audit_reasoning += f" [Human Override Approved: {action.reviewer_notes or 'Cleared by Finance'}]"
            emp_resp = f"Finance reviewed and approved your full claim of ₹{audit.approved_amount:,.2f}."
        elif action.action == "reject_claim":
            audit.status = "REJECTED"
            audit.approved_amount = 0.0
            audit.deducted_amount = claim.extracted_data.total_amount
            audit.audit_reasoning += f" [HR Rejected: {action.reviewer_notes or 'Rejected during HR review'}]"
            emp_resp = f"Rejected by HR review: {action.reviewer_notes or 'Policy / verification failure.'}"
        elif action.action == "adjust_amount":
            adj = max(0.0, float(action.adjusted_amount or 0.0))
            audit.status = "PARTIALLY_APPROVED" if adj < claim.extracted_data.total_amount else "APPROVED"
            audit.approved_amount = round(adj, 2)
            audit.deducted_amount = round(max(0.0, claim.extracted_data.total_amount - adj), 2)
            audit.audit_reasoning += f" [Finance Adjusted to ₹{adj:,.2f}: {action.reviewer_notes or 'Manual adjustment'}]"
            emp_resp = f"Finance adjusted your approved payout to ₹{adj:,.2f}."
        elif action.action == "request_clarification":
            audit.status = "FLAGGED"
            needs_review = True
            note = action.reviewer_notes or "Please upload a clearer tax invoice with valid GSTIN."
            audit.audit_reasoning += f" [Clarification Requested: {note}]"
            emp_resp = f"Clarification requested by Finance: {note}"

        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE expense_claims
                SET status = ?, approved_amount = ?, deducted_amount = ?,
                    audit_json = ?, employee_response = ?,
                    needs_human_review = ?, reviewer_notes = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE claim_id = ?
                """,
                (
                    audit.status,
                    audit.approved_amount,
                    audit.deducted_amount,
                    audit.model_dump_json(),
                    emp_resp,
                    1 if needs_review else 0,
                    action.reviewer_notes,
                    claim_id,
                ),
            )
        return self.get_claim(claim_id)

    def rerun_all_claims(self) -> dict[str, Any]:
        """Re-evaluate stored claims against the current AdminPolicyConfig."""
        config = self.get_policy_config()
        claims = self.list_claims()
        updated = 0
        changes: list[dict[str, str]] = []

        for clm in reversed(claims):
            if clm.duplicate_of_claim_id:
                continue
            old_status = clm.audit_result.status
            new_audit, new_resp, needs_rev = evaluate_receipt_deterministic(
                extracted=clm.extracted_data,
                config=config,
                employee_level=clm.employee_level,
                city_tier=clm.city_tier,
                trip_days=clm.trip_days,
                duplicate_claim_id=None,
            )
            with self.db.connect() as conn:
                conn.execute(
                    """
                    UPDATE expense_claims
                    SET status = ?, approved_amount = ?, deducted_amount = ?,
                        audit_json = ?, employee_response = ?,
                        needs_human_review = ?, manual_baseline_inr = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE claim_id = ?
                    """,
                    (
                        new_audit.status,
                        new_audit.approved_amount,
                        new_audit.deducted_amount,
                        new_audit.model_dump_json(),
                        new_resp,
                        1 if needs_rev else 0,
                        config.baseline_manual_cost_inr,
                        clm.claim_id,
                    ),
                )
            updated += 1
            if old_status != new_audit.status:
                changes.append(
                    {"claim_id": clm.claim_id, "from": old_status, "to": new_audit.status}
                )

        return {"re_evaluated": updated, "status_changes": changes}

    def list_trips(self) -> list[dict[str, Any]]:
        claims = self.list_claims()
        bundles: dict[str, dict[str, Any]] = {}
        for c in claims:
            tid = c.trip_id or "UNBUNDLED"
            tname = c.trip_name or "Individual Claims"
            if tid not in bundles:
                bundles[tid] = {
                    "trip_id": tid,
                    "trip_name": tname,
                    "claim_count": 0,
                    "total_claimed_inr": 0.0,
                    "total_approved_inr": 0.0,
                    "total_deducted_inr": 0.0,
                    "flagged_count": 0,
                    "claims": [],
                }
            b = bundles[tid]
            b["claim_count"] += 1
            b["total_claimed_inr"] = round(b["total_claimed_inr"] + c.extracted_data.total_amount, 2)
            b["total_approved_inr"] = round(b["total_approved_inr"] + c.audit_result.approved_amount, 2)
            b["total_deducted_inr"] = round(b["total_deducted_inr"] + c.audit_result.deducted_amount, 2)
            if c.needs_human_review:
                b["flagged_count"] += 1
            b["claims"].append(c.model_dump())
        return list(bundles.values())

    def get_roi_summary(self) -> dict[str, Any]:
        config = self.get_policy_config()
        claims = self.list_claims()
        n = len(claims)
        total_ai = round(sum(c.ai_cost_inr for c in claims), 2)
        total_manual = round(sum(c.manual_baseline_inr for c in claims), 2)
        net_saved = round(max(0.0, total_manual - total_ai), 2)
        pct = round((net_saved / total_manual) * 100.0, 2) if total_manual > 0 else 0.0
        avg_latency_sec = round((sum(c.latency_ms for c in claims) / max(n, 1)) / 1000.0, 2)

        status_counts: dict[str, int] = {}
        for c in claims:
            status_counts[c.audit_result.status] = status_counts.get(c.audit_result.status, 0) + 1

        return {
            "total_claims": n,
            "pending_human_reviews": sum(1 for c in claims if c.needs_human_review),
            "baseline_manual_per_claim_inr": config.baseline_manual_cost_inr,
            "total_manual_cost_inr": total_manual,
            "total_ai_cost_inr": total_ai,
            "avg_ai_cost_per_claim_inr": round(total_ai / max(n, 1), 2),
            "net_money_saved_inr": net_saved,
            "cost_reduction_pct": pct,
            "manual_turnaround_hours": 48,
            "ai_avg_turnaround_sec": avg_latency_sec,
            "status_counts": status_counts,
        }

    # ------------------------------------------------------------------
    # HR-Only Employee Directory & Edit Audit Log
    # ------------------------------------------------------------------
    def _seed_employee_profiles(self) -> None:
        with self.db.connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS c FROM employee_profiles").fetchone()["c"]
            if cnt > 0:
                return
            seed_rows = [
                ("EMP-1042", "Aarav Sharma", "L4 (Senior Manager)", "L4", "Bengaluru", "Engineering"),
                ("EMP-1088", "Rohan Verma", "L3 (Team Lead)", "L3", "Mumbai", "Product"),
                ("EMP-1104", "Meera Iyer", "L2 (Associate)", "L2", "Pune", "Sales"),
            ]
            conn.executemany(
                """
                INSERT INTO employee_profiles (employee_id, employee_name, employee_label, employee_level, base_city, department)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                seed_rows,
            )

    def get_employee_profile(self, employee_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, base_city, department, updated_at FROM employee_profiles WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_employee_profiles(self, caller_role: str) -> list[dict[str, Any]]:
        if caller_role != "HR_ADMIN":
            raise PermissionError("HR_ADMIN role required to view employee directory.")
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, base_city, department, updated_at FROM employee_profiles ORDER BY employee_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_own_profile(
        self,
        employee_id: str,
        employee_level: str | None = None,
        base_city: str | None = None,
        department: str | None = None,
    ) -> dict[str, Any]:
        """Allow an authenticated employee to update only their own approved assistant fields."""
        updates: dict[str, str] = {}
        if employee_level is not None:
            lv = employee_level.strip().upper()
            if lv not in {"L1", "L2", "L3", "L4", "L5"}:
                raise ValueError("employee_level must be one of L1, L2, L3, L4, L5.")
            updates["employee_level"] = lv
        if base_city is not None:
            raw_city = base_city.strip()
            if not raw_city or len(raw_city) > 60:
                raise ValueError("base_city must be between 1 and 60 characters.")
            canon_city, _ = map_city_to_tier(raw_city)
            updates["base_city"] = canon_city
        if department is not None:
            dept = department.strip()
            if not dept or len(dept) > 60:
                raise ValueError("department must be between 1 and 60 characters.")
            updates["department"] = dept

        if not updates:
            raise ValueError("No valid profile fields provided.")

        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, base_city, department FROM employee_profiles WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
            if not existing:
                raise KeyError(f"Employee {employee_id} not found")

            for field, new_val in updates.items():
                old_val = str(existing[field])
                if old_val != new_val:
                    conn.execute(
                        """
                        INSERT INTO employee_edit_logs (employee_id, edited_by, field_name, old_value, new_value)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (employee_id, employee_id, field, old_val, new_val),
                    )
            new_lv = updates.get("employee_level", existing["employee_level"])
            new_city = updates.get("base_city", existing["base_city"])
            new_dept = updates.get("department", existing["department"])
            conn.execute(
                """
                UPDATE employee_profiles
                SET employee_level = ?, base_city = ?, department = ?, updated_at = CURRENT_TIMESTAMP
                WHERE employee_id = ?
                """,
                (new_lv, new_city, new_dept, employee_id),
            )
            updated = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, base_city, department, updated_at FROM employee_profiles WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
        return dict(updated)

    def update_employee_profile(
        self,
        employee_id: str,
        employee_label: str,
        employee_level: str,
        edited_by: str,
        caller_role: str,
    ) -> dict[str, Any]:
        if caller_role != "HR_ADMIN":
            raise PermissionError("HR_ADMIN role required to edit employee profiles.")
        norm_level = _normalize_grade(employee_level)
        clean_label = employee_label.strip() or f"{norm_level} (Company Assigned)"
        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, department FROM employee_profiles WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
            if not existing:
                raise KeyError(f"Employee {employee_id} not found")
            if existing["employee_label"] != clean_label:
                conn.execute(
                    """
                    INSERT INTO employee_edit_logs (employee_id, edited_by, field_name, old_value, new_value)
                    VALUES (?, ?, 'employee_label', ?, ?)
                    """,
                    (employee_id, edited_by, existing["employee_label"], clean_label),
                )
            if existing["employee_level"] != norm_level:
                conn.execute(
                    """
                    INSERT INTO employee_edit_logs (employee_id, edited_by, field_name, old_value, new_value)
                    VALUES (?, ?, 'employee_level', ?, ?)
                    """,
                    (employee_id, edited_by, existing["employee_level"], norm_level),
                )
            conn.execute(
                """
                UPDATE employee_profiles
                SET employee_label = ?, employee_level = ?, updated_at = CURRENT_TIMESTAMP
                WHERE employee_id = ?
                """,
                (clean_label, norm_level, employee_id),
            )
            updated = conn.execute(
                "SELECT employee_id, employee_name, employee_label, employee_level, base_city, department, updated_at FROM employee_profiles WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
        return dict(updated)

    def list_employee_edit_logs(self, caller_role: str) -> list[dict[str, Any]]:
        if caller_role != "HR_ADMIN":
            raise PermissionError("HR_ADMIN role required to view employee edit logs.")
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, employee_id, edited_by, field_name, old_value, new_value, edited_at
                FROM employee_edit_logs
                ORDER BY id DESC
                LIMIT 100
                """
            ).fetchall()
        return [dict(r) for r in rows]
