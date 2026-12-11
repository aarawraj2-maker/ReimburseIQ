"""Stage 2 (Part A): Deterministic PII masking and fast out-of-scope screening.

Masks Aadhaar numbers, PAN cards, employee IDs, emails, and phone numbers
before any persistence or external LLM call. Also performs fast lexical scope
screening so clearly off-topic queries exit immediately at Tier 4 (₹0).
"""

from __future__ import annotations

import re

from src.schemas import PIIMaskResult, SlotState

# Preserve official company HR escalation contact if mentioned in user text
ALLOWED_COMPANY_EMAIL = "hr-reimbursements@company.com"

_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b|\b(?<!\d)\d{12}(?!\d)\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_EMP_ID_RE = re.compile(
    r"\b(?:EMP|EMPID|EMP_ID|EMPLOYEE\s*ID)[:\s#-]*[A-Z0-9]{3,10}\b|\bEMP[-_]?\d{3,8}\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!₹)(?<!INR\s)(?<!Rs\.\s)(?:\+91[\s-]?|0)?\b[6-9]\d{4}[\s-]?\d{5}\b"
    r"|(?<!₹)\+\d{1,3}[\s-]?\d{3,5}[\s-]?\d{4,7}\b"
)

_REIMBURSEMENT_KEYWORDS = {
    "reimburse", "reimbursement", "claim", "claims", "policy", "expense", "expenses",
    "hotel", "lodging", "stay", "accommodation", "room", "night",
    "meal", "meals", "food", "per diem", "per-diem", "dinner", "lunch", "breakfast",
    "flight", "airfare", "air", "train", "rail", "cab", "taxi", "uber", "ola",
    "auto", "metro", "conveyance", "mileage", "petrol", "fuel", "km", "airport",
    "wfh", "work from home", "ergonomic", "chair", "desk", "monitor",
    "internet", "broadband", "wifi", "mobile", "phone bill", "telecom",
    "relocation", "moving", "visa", "insurance", "forex", "laundry",
    "certification", "course", "exam", "upskilling", "training",
    "client", "offsite", "team lunch", "gst", "invoice", "receipt", "bill",
    "voucher", "deadline", "late", "submit", "approval", "approve", "exception",
    "alcohol", "minibar", "mini-bar", "fine", "fines", "ott", "netflix",
    "domestic", "international", "abroad", "overseas", "usd", "inr", "limit", "cap",
    "allowance", "grade", "l1", "l2", "l3", "l4", "l5", "tier", "hr",
    "pune", "mumbai", "delhi", "bengaluru", "bangalore", "hyderabad", "chennai",
    "kolkata", "ahmedabad", "jaipur", "chandigarh", "kochi", "lucknow", "indore",
    "london", "new york", "singapore", "dubai", "tokyo", "san francisco", "zurich",
}

_FOLLOWUP_PATTERNS = re.compile(
    r"^\s*(?:l[1-5]|grade\s*[1-5]|and\s+international|international|domestic|"
    r"what\s+about|how\s+about|same\s+for|in\s+[a-z\s]+)\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_PHRASES = (
    "weather", "temperature", "forecast", "cricket", "football", "movie", "song",
    "poem", "joke", "recipe", "cook", "stock price", "bitcoin", "crypto",
    "quantum", "capital of", "president of", "prime minister", "translate",
    "write python", "solve this equation", "horoscope", "news today",
)


def mask_pii(text: str) -> PIIMaskResult:
    """Redact sensitive PII entities deterministically before storage or LLM calls."""
    redactions: dict[str, int] = {}
    masked = text

    def _sub(pattern: re.Pattern[str], label: str, tag: str, src: str) -> str:
        count = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal count
            val = match.group(0)
            if label == "email" and val.lower() == ALLOWED_COMPANY_EMAIL:
                return val
            count += 1
            return tag

        out = pattern.sub(_repl, src)
        if count > 0:
            redactions[label] = redactions.get(label, 0) + count
        return out

    # Order matters: Aadhaar & PAN & EmpID before generic phone numbers
    masked = _sub(_AADHAAR_RE, "aadhaar", "[AADHAAR_REDACTED]", masked)
    masked = _sub(_PAN_RE, "pan", "[PAN_REDACTED]", masked)
    masked = _sub(_EMP_ID_RE, "employee_id", "[EMP_ID_REDACTED]", masked)
    masked = _sub(_EMAIL_RE, "email", "[EMAIL_REDACTED]", masked)
    masked = _sub(_PHONE_RE, "phone", "[PHONE_REDACTED]", masked)

    return PIIMaskResult(
        masked_text=masked,
        redactions=redactions,
        total_redacted=sum(redactions.values()),
    )


def is_query_in_scope(query: str, active_slots: SlotState | None = None) -> bool:
    """Return True if the query pertains to corporate HR/reimbursements or is a slot follow-up."""
    lowered = query.lower().strip()
    if not lowered:
        return False

    # Explicit off-topic patterns override even short turns unless reimbursement terms appear
    has_reimb_kw = any(kw in lowered for kw in _REIMBURSEMENT_KEYWORDS)
    if any(phrase in lowered for phrase in _OUT_OF_SCOPE_PHRASES) and not has_reimb_kw:
        return False

    if has_reimb_kw:
        return True

    # Short clarification responses (e.g., "Pune, L3" or "And international?") are in-scope
    # when the conversation already holds active reimbursement slot context.
    if active_slots and any(
        [active_slots.expense_type, active_slots.grade, active_slots.city, active_slots.trip_type]
    ):
        if len(lowered.split()) <= 8 or _FOLLOWUP_PATTERNS.search(lowered):
            return True

    return False
