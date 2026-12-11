"""Stage 2 (Part B): Deterministic slot extraction and SQLite slot memory.

Extracts `grade`, `city`, `city_tier`, `trip_type`, and `expense_type` from user
turns and merges them into SQLite so multi-turn follow-ups and slot pivots
(e.g., domestic Pune -> international trips) work without passing raw history.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from config.settings import get_settings
from src.database import DatabaseManager
from src.schemas import SlotState

_INTERNATIONAL_HINTS = {
    "international", "abroad", "overseas", "foreign", "usd", "dollar", "dollars",
    "london", "new york", "nyc", "san francisco", "sf", "zurich", "tokyo",
    "singapore", "dubai", "paris", "berlin", "sydney", "toronto", "usa", "uk",
    "europe", "germany", "france", "japan", "us trip",
}

_DOMESTIC_HINTS = {"domestic", "within india", "india trip", "outstation india"}

_EXPENSE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("exclusion", ("alcohol", "beer", "wine", "bar", "mini-bar", "minibar", "spa", "gym", "traffic fine", "parking ticket", "family", "spouse", "non-reimbursable", "excluded")),
    ("client_meal", ("client meal", "client dinner", "client lunch", "team lunch", "team offsite", "client entertainment")),
    ("hotel", ("hotel", "lodging", "stay", "accommodation", "room", "check-in", "checkin", "night")),
    ("meal", ("meal", "meals", "food", "per diem", "per-diem", "dinner", "lunch", "breakfast")),
    ("internet", ("internet", "broadband", "wifi", "wi-fi", "fiber")),
    ("mobile", ("mobile", "phone bill", "postpaid", "prepaid", "sim")),
    ("wfh_setup", ("ergonomic", "home office", "wfh setup", "chair", "desk", "monitor", "ups")),
    ("relocation", ("relocation", "relocate", "moving", "packers", "movers", "shift city")),
    ("certification", ("certification", "certifications", "course", "exam", "upskilling", "training", "workshop")),
    ("conveyance", ("cab", "taxi", "uber", "ola", "auto", "metro", "conveyance", "mileage", "car", "two-wheeler", "scooter", "bike", "airport transfer")),
    ("flight", ("flight", "airfare", "air travel", "airline", "economy", "business class", "premium economy")),
    ("rail", ("train", "rail", "railway", "ac 2-tier", "ac 3-tier", "chair car")),
    ("laundry", ("laundry", "dry cleaning")),
    ("visa", ("visa", "biometric", "vfs", "travel insurance", "forex")),
    ("deadline", ("deadline", "how many days", "within how many days", "late claim", "window")),
]

_GRADE_RE = re.compile(r"\b(?:grade\s*|level\s*|l)([1-5])\b", re.IGNORECASE)
_CITY_TIER_EXPLICIT_RE = re.compile(r"\btier[\s-]?([1-3])\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _load_policy_city_map() -> dict[str, Any]:
    settings = get_settings()
    with settings.policy_rules_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("city_tiers", {})


def extract_slots(text: str) -> SlotState:
    """Extract structured reimbursement slots from a masked user utterance."""
    lowered = text.lower()
    city_tiers = _load_policy_city_map()
    tier1_cities: list[str] = city_tiers.get("tier_1", [])
    tier2_cities: list[str] = city_tiers.get("tier_2", [])

    # 1. Grade (L1..L5)
    grade = None
    g_match = _GRADE_RE.search(text)
    if g_match:
        grade = f"L{g_match.group(1)}"

    # 2. Trip type & City / City Tier
    trip_type = None
    city = None
    city_tier = None

    if any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in _INTERNATIONAL_HINTS):
        trip_type = "international"
    elif any(h in lowered for h in _DOMESTIC_HINTS):
        trip_type = "domestic"

    # Match Tier-1 or Tier-2 Indian cities
    for c in tier1_cities:
        if re.search(rf"\b{re.escape(c)}\b", lowered):
            city = c.title()
            city_tier = "tier_1"
            trip_type = trip_type or "domestic"
            break

    if not city:
        for c in tier2_cities:
            if re.search(rf"\b{re.escape(c)}\b", lowered):
                city = c.title()
                city_tier = "tier_2"
                trip_type = trip_type or "domestic"
                break

    # Common Indian Tier-3 cities
    tier3_examples = (
        "mysuru", "mysore", "udaipur", "jodhpur", "dehradun", "shimla",
        "varanasi", "patna", "ranchi", "raipur", "guwahati", "madurai",
        "trichy", "mangalore", "nashik", "aurangabad", "pondicherry",
    )
    if not city:
        for c in tier3_examples:
            if re.search(rf"\b{re.escape(c)}\b", lowered):
                city = c.title()
                city_tier = "tier_3"
                trip_type = trip_type or "domestic"
                break

    # Explicit "Tier 1" / "Tier 2" / "Tier 3"
    if not city_tier:
        t_match = _CITY_TIER_EXPLICIT_RE.search(lowered)
        if t_match:
            city_tier = f"tier_{t_match.group(1)}"
            trip_type = trip_type or "domestic"

    # Check international city names specifically so city is populated too
    if trip_type == "international" and not city:
        for intl_city in (
            "london", "new york", "san francisco", "zurich", "tokyo",
            "singapore", "dubai", "paris", "berlin", "sydney", "toronto",
        ):
            if re.search(rf"\b{re.escape(intl_city)}\b", lowered):
                city = intl_city.title()
                break

    # 3. Expense type (check client_meal before meal so "client lunch" maps accurately)
    expense_type = None
    for candidate, keywords in _EXPENSE_KEYWORDS:
        if any(re.search(rf"\b{re.escape(kw)}\b", lowered) if " " not in kw else kw in lowered for kw in keywords):
            expense_type = candidate
            break

    return SlotState(
        grade=grade,
        city=city,
        city_tier=city_tier,
        trip_type=trip_type,
        expense_type=expense_type,
    )


def merge_slots(existing: SlotState, incoming: SlotState) -> SlotState:
    """Merge newly extracted slots into existing conversation slot memory.

    Handles clean slot pivots: e.g., when switching `trip_type` from `domestic`
    to `international`, domestic `city_tier` (and domestic `city` if not newly
    specified) are cleared while preserving `grade` and `expense_type`.
    """
    merged = existing.model_copy()

    if incoming.grade:
        merged.grade = incoming.grade
    if incoming.expense_type:
        merged.expense_type = incoming.expense_type

    if incoming.trip_type:
        if incoming.trip_type == "international" and existing.trip_type != "international":
            merged.trip_type = "international"
            merged.city_tier = None
            merged.city = incoming.city  # None unless user named an international city
        elif incoming.trip_type == "domestic" and existing.trip_type == "international":
            merged.trip_type = "domestic"
            merged.city = incoming.city
            merged.city_tier = incoming.city_tier
        else:
            merged.trip_type = incoming.trip_type

    if incoming.city:
        merged.city = incoming.city
    if incoming.city_tier:
        merged.city_tier = incoming.city_tier

    return merged


class SlotMemoryStore:
    """SQLite-backed per-conversation slot memory and raw history store."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_slots(self, conversation_id: str) -> SlotState:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT grade, city, city_tier, trip_type, expense_type FROM slot_memory WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return SlotState()
        return SlotState(
            grade=row["grade"],
            city=row["city"],
            city_tier=row["city_tier"],
            trip_type=row["trip_type"],
            expense_type=row["expense_type"],
        )

    def save_slots(self, conversation_id: str, slots: SlotState) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO slot_memory (conversation_id, grade, city, city_tier, trip_type, expense_type, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    grade = excluded.grade,
                    city = excluded.city,
                    city_tier = excluded.city_tier,
                    trip_type = excluded.trip_type,
                    expense_type = excluded.expense_type,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    conversation_id,
                    slots.grade,
                    slots.city,
                    slots.city_tier,
                    slots.trip_type,
                    slots.expense_type,
                ),
            )

    def extract_and_merge(self, conversation_id: str, masked_query: str) -> SlotState:
        existing = self.get_slots(conversation_id)
        incoming = extract_slots(masked_query)
        merged = merge_slots(existing, incoming)
        self.save_slots(conversation_id, merged)
        return merged

    def clear_conversation(self, conversation_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM slot_memory WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversation_history WHERE conversation_id = ?", (conversation_id,))

    def append_history(self, conversation_id: str, role: str, content: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO conversation_history (conversation_id, role, content) VALUES (?, ?, ?)",
                (conversation_id, role, content),
            )

    def get_history(self, conversation_id: str, limit: int = 20) -> list[dict[str, str]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM conversation_history
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
