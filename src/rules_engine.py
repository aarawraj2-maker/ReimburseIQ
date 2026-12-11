"""Stage 4 (Tier 1): Deterministic JSON Policy Rules Engine (~₹0, 0 LLM tokens).

Computes exact caps, eligibility, deadlines, and exclusions from
`data/policy/policy_rules.json`. When required slots are missing (e.g., `grade`
or `city`/trip type for hotel limits), asks ONLY for the missing slots.
Complex multi-clause / exception / edge-case questions defer to Hybrid RAG.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from config.settings import get_settings
from src.schemas import AdminPolicyConfig, SlotState

# Queries containing nuanced/exception markers should go to RAG (Tier 2/3)
_COMPLEX_QUERY_RE = re.compile(
    r"\b(exception|override|compare|comparison|what\s+if|what\s+happens|instead\s+of|"
    r"friend|relative|complimentary|affect|reduce|bundle|ott|netflix|split|shared\s+room|"
    r"colleague|conference|medical\s+emergency|lost\s+receipt|lost\s+invoice|"
    r"without\s+gst|no\s+gst|charge\s+slip|credit\s+card|early\s+check-?in|late\s+check-?out|"
    r"clawback|resign|pro-?rata|surge|uplift|forfeited|disputed|both|failed|retake|uncompleted|"
    r"days\s+later|how\s+do\s+i|process|workflow|explain|why)\b",
    re.IGNORECASE,
)


@dataclass
class RuleEvalResult:
    """Result from Tier 1 deterministic policy rules evaluation."""

    matched: bool
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    reason: str = ""


class PolicyRulesEngine:
    """Policy-as-data deterministic engine backed by `policy_rules.json`."""

    def __init__(self, rules_path: Path | str | None = None) -> None:
        settings = get_settings()
        path = Path(rules_path) if rules_path else settings.policy_rules_path
        with path.open("r", encoding="utf-8") as fh:
            self.rules = json.load(fh)

    def evaluate(
        self,
        query_masked: str,
        slots: SlotState,
        employee_grade: str | None = None,
        city_tier: str | None = None,
        policy_config: AdminPolicyConfig | None = None,
    ) -> RuleEvalResult:
        """Attempt exact rule resolution or targeted slot clarification."""
        lowered = query_masked.lower()

        # Defer nuanced/multi-clause/exception queries to Tier 2/3 RAG
        if _COMPLEX_QUERY_RE.search(lowered):
            return RuleEvalResult(matched=False, reason="Nuanced/exception query deferred to RAG")

        expense = slots.expense_type
        if not expense:
            return RuleEvalResult(matched=False, reason="No deterministic expense_type matched")

        if employee_grade and city_tier and expense in {"hotel", "accommodation"}:
            return self._eval_configured_cap("accommodation", employee_grade, city_tier, policy_config)
        if employee_grade and city_tier and expense in {"meal", "daily_allowance"}:
            return self._eval_configured_cap("da", employee_grade, city_tier, policy_config)
        if expense in {"intercity_travel", "flight", "rail", "bus"}:
            if any(term in lowered for term in ("class", "economy", "business class", "premium economy")):
                return self._eval_flight_rail(lowered, slots)
            return self._eval_intercity_travel()

        handler = {
            "hotel": self._eval_hotel,
            "accommodation": self._eval_hotel,
            "meal": self._eval_meal,
            "daily_allowance": self._eval_meal,
            "internet": self._eval_telecom,
            "mobile": self._eval_telecom,
            "wfh_setup": self._eval_wfh_setup,
            "relocation": self._eval_relocation,
            "certification": self._eval_certification,
            "client_meal": self._eval_client_meal,
            "conveyance": self._eval_conveyance,
            "local_conveyance": self._eval_conveyance,
            "flight": self._eval_flight_rail,
            "rail": self._eval_flight_rail,
            "laundry": self._eval_laundry,
            "incidentals": self._eval_incidentals,
            "deadline": self._eval_deadline,
            "exclusion": self._eval_exclusion,
        }.get(expense)

        if handler is None:
            return RuleEvalResult(matched=False, reason=f"Expense '{expense}' handled via RAG")

        return handler(lowered, slots)

    @staticmethod
    def _eval_intercity_travel() -> RuleEvalResult:
        return RuleEvalResult(
            matched=True,
            answer=(
                "Intercity travel (flights, trains, intercity buses, and approved personal-vehicle mileage/fuel) "
                "is reimbursed at actuals against valid tickets, boarding passes, or fuel bills. "
                "Do not submit travel booked directly by the Company Travel Desk; it will be flagged to prevent "
                "a duplicate claim. (Policy §7; [RULE_TA_ACTUALS])"
            ),
            citations=["Policy §7"],
            reason="Exact intercity actuals and company-booking rule",
        )

    def _eval_configured_cap(
        self,
        category: str,
        employee_grade: str,
        city_tier: str,
        policy_config: AdminPolicyConfig | None,
    ) -> RuleEvalResult:
        category_name = "Accommodation" if category == "accommodation" else "Daily Allowance"
        unit = "per night (excluding GST)" if category == "accommodation" else "per day"
        policy_section = "Policy §7.1"
        config_key = f"{category}_{employee_grade.lower()}_{city_tier.lower()}_cap_inr"
        if policy_config is not None:
            cap = getattr(policy_config, config_key)
        else:
            defaults = self.rules["standardized_reimbursement_defaults"]
            defaults_key = (
                "accommodation_inr_per_night_excluding_gst"
                if category == "accommodation"
                else "daily_allowance_inr_per_day"
            )
            cap = defaults[defaults_key][employee_grade][city_tier]
        rule = "RULE_LODGING_CAP" if category == "accommodation" else "RULE_DA_PER_DIEM"
        return RuleEvalResult(
            matched=True,
            answer=(
                f"For {employee_grade.title()} in {city_tier.replace('_', ' ').title()}, "
                f"the {category_name.lower()} cap is ₹{cap:,.0f} {unit}. "
                f"({policy_section}; [{rule}])"
            ),
            citations=[policy_section],
            reason=f"Exact configured {category_name.lower()} cap",
        )

    def _eval_hotel(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        if slots.trip_type == "international":
            if not slots.grade:
                return RuleEvalResult(
                    matched=True,
                    needs_clarification=True,
                    answer="To check your international hotel limit, please share your employee grade (L1–L5).",
                    citations=["Policy §4.1"],
                    reason="Missing grade for international hotel lookup",
                )
            intl_cfg = self.rules["hotel_limits"]["international_usd_per_night"]
            cap = intl_cfg["limits"][slots.grade]
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"For {slots.grade} on an international trip, the hotel limit is "
                    f"USD {cap['usd']} (₹{cap['inr']:,}) per night. ({intl_cfg['section']})"
                ),
                citations=[intl_cfg["section"]],
                reason="Exact international hotel rule",
            )

        # Domestic or unspecified trip type
        missing: list[str] = []
        if not slots.grade:
            missing.append("your employee grade (L1–L5)")
        if not slots.city and not slots.city_tier:
            missing.append("the city (or whether it is an international trip)")

        if missing:
            prompt = " and ".join(missing)
            return RuleEvalResult(
                matched=True,
                needs_clarification=True,
                answer=f"To look up your exact hotel limit, please share {prompt}.",
                citations=["Policy §2.1", "Policy §4.1"],
                reason="Missing required slots for hotel limit",
            )

        dom_cfg = self.rules["hotel_limits"]["domestic_inr_per_night"]
        tier_key = slots.city_tier or "tier_3"
        limit_inr = dom_cfg["limits"][slots.grade][tier_key]
        city_label = slots.city if slots.city else tier_key.replace("_", " ").title()
        return RuleEvalResult(
            matched=True,
            answer=(
                f"For {slots.grade} in {city_label}, the hotel limit is "
                f"₹{limit_inr:,} per night, {dom_cfg['requirement']}. ({dom_cfg['section']})"
            ),
            citations=[dom_cfg["section"]],
            reason="Exact domestic hotel rule",
        )

    def _eval_meal(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        if not slots.grade:
            return RuleEvalResult(
                matched=True,
                needs_clarification=True,
                answer="To check your daily meal / per diem limit, please share your employee grade (L1–L5).",
                citations=["Policy §2.2", "Policy §4.2"],
                reason="Missing grade for meal limit",
            )
        if slots.trip_type == "international":
            cfg = self.rules["meal_limits"]["international_usd_per_day"]
            cap = cfg["limits"][slots.grade]
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"For {slots.grade} on an international trip, the daily meal per diem is "
                    f"USD {cap['usd']} (₹{cap['inr']:,}) per day, {cfg['requirement']}. ({cfg['section']})"
                ),
                citations=[cfg["section"]],
                reason="Exact international meal rule",
            )

        cfg = self.rules["meal_limits"]["domestic_inr_per_day"]
        cap_inr = cfg["limits"][slots.grade]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"For {slots.grade} on domestic outstation travel, the daily meal limit is "
                f"₹{cap_inr:,} per day, {cfg['requirement']}. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact domestic meal rule",
        )

    def _eval_telecom(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["telecom_limits_inr_per_month"]
        if slots.expense_type == "internet":
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"Home broadband/internet reimbursement is up to ₹{cfg['internet']['L1']:,} per month "
                    f"for all grades (L1–L5), {cfg['requirement']}. ({cfg['section']})"
                ),
                citations=[cfg["section"]],
                reason="Exact broadband telecom rule",
            )

        if not slots.grade:
            return RuleEvalResult(
                matched=True,
                needs_clarification=True,
                answer="Mobile reimbursement depends on your grade (₹800/month for L1–L3; ₹1,500/month for L4–L5). Please share your grade (L1–L5).",
                citations=[cfg["section"]],
                reason="Missing grade for mobile telecom rule",
            )

        cap_inr = cfg["mobile"][slots.grade]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"For {slots.grade}, monthly mobile reimbursement is up to ₹{cap_inr:,} per month, "
                f"{cfg['requirement']}. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact mobile telecom rule",
        )

    def _eval_wfh_setup(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["allowances"]["wfh_ergonomic_setup"]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"Confirmed full-time employees may claim up to ₹{cfg['amount_inr']:,} once every "
                f"{cfg['frequency_months']} months for ergonomic home-office equipment ({cfg['eligibility']}). "
                f"Laptops and mobile handsets are excluded. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact WFH ergonomic setup rule",
        )

    def _eval_relocation(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["allowances"]["relocation_inr"]
        if not slots.grade:
            return RuleEvalResult(
                matched=True,
                needs_clarification=True,
                answer="To check your relocation allowance cap, please share your employee grade (L1–L5).",
                citations=[cfg["section"]],
                reason="Missing grade for relocation lookup",
            )
        cap_inr = cfg["limits"][slots.grade]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"For {slots.grade}, domestic relocation (>150 km) covers actuals with GST receipts up to "
                f"₹{cap_inr:,}, including up to {cfg['transit_hotel_days']} days of transit lodging "
                f"(subject to a {cfg['clawback_months']}-month retention clawback). ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact relocation rule",
        )

    def _eval_certification(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["allowances"]["certification_upskilling"]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"Confirmed employees may claim up to ₹{cfg['annual_cap_inr']:,} per financial year for "
                f"job-relevant certifications and courses. {cfg['requirement']}. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact certification rule",
        )

    def _eval_client_meal(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["allowances"]["client_entertainment"]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"Client meals and approved team lunches are capped at ₹{cfg['per_attendee_cap_inr']:,} per attendee. "
                f"Requires {cfg['requirement']}. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact client meal rule",
        )

    def _eval_conveyance(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["local_conveyance"]
        if "mileage" in lowered or "car" in lowered or "two-wheeler" in lowered or "scooter" in lowered or "bike" in lowered or "km" in lowered:
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"Pre-approved personal vehicle mileage is reimbursed at ₹{cfg['car_mileage_inr_per_km']}/km for cars "
                    f"and ₹{cfg['two_wheeler_mileage_inr_per_km']}/km for two-wheelers, against fuel/mileage bills with "
                    f"date and route details. (Policy §7; {cfg['section']}; [RULE_LOCAL_CONVEYANCE])"
                ),
                citations=["Policy §7", cfg["section"]],
                reason="Exact mileage rule",
            )
        if "airport" in lowered:
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"Airport transfers are reimbursed at actuals up to ₹{cfg['airport_transfer_tier1_cap_inr']:,} per one-way trip "
                    f"in Tier-1 cities and ₹{cfg['airport_transfer_tier2_3_cap_inr']:,} in Tier-2/Tier-3 cities, with a completed "
                    f"trip receipt, date, and route details. Booking screenshots are not receipts. "
                    f"(Policy §7; {cfg['section']}; [RULE_LOCAL_CONVEYANCE])"
                ),
                citations=["Policy §7", cfg["section"]],
                reason="Exact airport transfer rule",
            )
        return RuleEvalResult(
            matched=True,
            answer=(
                "Local conveyance is reimbursed at actuals with a valid completed cab, transit, toll, parking, or fuel receipt "
                "showing the date and route/trip details. Booking screenshots are not completed-trip receipts. "
                "(Policy §7; [RULE_LOCAL_CONVEYANCE])"
            ),
            citations=["Policy §7"],
            reason="Exact local-conveyance documentation rule",
        )

    def _eval_flight_rail(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["flight_and_rail"]
        if not slots.grade:
            return RuleEvalResult(
                matched=True,
                needs_clarification=True,
                answer="Flight and rail class eligibility depends on your grade. Please share your employee grade (L1–L5).",
                citations=[cfg["section"]],
                reason="Missing grade for flight/rail rule",
            )
        mode_key = "rail" if slots.expense_type == "rail" else "air"
        eligibility = cfg[mode_key][slots.grade]
        label = "Rail travel" if mode_key == "rail" else "Air travel"
        return RuleEvalResult(
            matched=True,
            answer=f"For {slots.grade}, eligible {label.lower()} class is: {eligibility}. ({cfg['section']})",
            citations=[cfg["section"]],
            reason=f"Exact {mode_key} class rule",
        )

    def _eval_laundry(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        cfg = self.rules["allowances"]["international_laundry"]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"Laundry is reimbursable only on trips of {cfg['min_days']} days or longer, "
                f"capped at USD {cfg['usd_per_day']}/day (₹{cfg['inr_per_day']:,}/day) on international trips. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact laundry rule",
        )

    @staticmethod
    def _eval_incidentals(lowered: str, slots: SlotState) -> RuleEvalResult:
        return RuleEvalResult(
            matched=True,
            answer=(
                "Incidentals include multi-day laundry, business phone/internet, conference or event fees, and urgent client "
                "entertainment. Submit a valid GST/tax invoice within applicable limits; laundry is ineligible for trips under "
                "2 days. Invoices above ₹2,500 require a valid GSTIN. (Policy §7; [RULE_INCIDENTALS]; [RULE_04_GST_COMPLIANCE])"
            ),
            citations=["Policy §7"],
            reason="Exact incidentals category and documentation rule",
        )

    def _eval_deadline(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        deadlines = self.rules["deadlines_days"]
        if slots.trip_type == "international":
            cfg = deadlines["international"]
            return RuleEvalResult(
                matched=True,
                answer=(
                    f"International travel claims must be submitted within {cfg['days']} calendar days of return. "
                    f"Late claims require {cfg['late_approval']}. ({cfg['section']})"
                ),
                citations=[cfg["section"]],
                reason="Exact international deadline rule",
            )
        cfg = deadlines["domestic"]
        return RuleEvalResult(
            matched=True,
            answer=(
                f"Domestic and monthly WFH/telecom claims must be submitted within {cfg['days']} calendar days "
                f"(international claims within {deadlines['international']['days']} days). "
                f"Late claims require {cfg['late_approval']}. ({cfg['section']})"
            ),
            citations=[cfg["section"]],
            reason="Exact deadline rule",
        )

    def _eval_exclusion(self, lowered: str, slots: SlotState) -> RuleEvalResult:
        excl = self.rules["exclusions"]
        items = excl["items"]
        matched_msgs: list[str] = []
        if any(k in lowered for k in ("alcohol", "beer", "wine", "bar")):
            matched_msgs.append(items["alcohol"])
        if any(k in lowered for k in ("mini-bar", "minibar", "spa", "gym")):
            matched_msgs.append(items["minibar"])
        if any(k in lowered for k in ("fine", "ticket", "challan")):
            matched_msgs.append(items["fines"])
        if any(k in lowered for k in ("family", "spouse", "pet")):
            matched_msgs.append(items["family_travel"])
        if any(k in lowered for k in ("ott", "netflix", "prime")):
            matched_msgs.append(items["ott"])

        if not matched_msgs:
            return RuleEvalResult(matched=False, reason="General exclusion query deferred to RAG")

        return RuleEvalResult(
            matched=True,
            answer=f"{' '.join(matched_msgs)} ({excl['section']})",
            citations=[excl["section"]],
            reason="Exact non-reimbursable exclusion rule",
        )
