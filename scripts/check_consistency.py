"""Verify 100% consistency between `reimbursement_policy.md`, `policy_rules.json`, and `benchmark_50.json`.

Usage:
    python -m scripts.check_consistency
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings


def check_consistency() -> list[str]:
    """Return a list of consistency errors (empty list = all checks passed)."""
    settings = get_settings()
    md_text = settings.policy_md_path.read_text(encoding="utf-8")
    rules = json.loads(settings.policy_rules_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    def _assert_in_md(needle: str, context: str) -> None:
        if needle not in md_text:
            errors.append(f"Missing in reimbursement_policy.md ({context}): expected '{needle}'")

    # 1. Domestic hotel limits
    for grade, tiers in rules["hotel_limits"]["domestic_inr_per_night"]["limits"].items():
        _assert_in_md(f"**{grade}**", f"hotel table {grade}")
        for tier_name, amount in tiers.items():
            _assert_in_md(f"₹{amount:,}", f"domestic hotel {grade}/{tier_name}")

    # 2. International hotel limits (USD & INR)
    usd_rate = rules["usd_to_inr"]
    for grade, cap in rules["hotel_limits"]["international_usd_per_night"]["limits"].items():
        if cap["usd"] * usd_rate != cap["inr"]:
            errors.append(f"USD/INR mismatch for {grade} intl hotel: {cap['usd']}*{usd_rate} != {cap['inr']}")
        _assert_in_md(f"USD {cap['usd']}", f"intl hotel {grade} USD")
        _assert_in_md(f"₹{cap['inr']:,}", f"intl hotel {grade} INR")

    # 3. Domestic & international meal limits
    for grade, amount in rules["meal_limits"]["domestic_inr_per_day"]["limits"].items():
        _assert_in_md(f"₹{amount:,}", f"domestic meal {grade}")
    for grade, cap in rules["meal_limits"]["international_usd_per_day"]["limits"].items():
        if cap["usd"] * usd_rate != cap["inr"]:
            errors.append(f"USD/INR mismatch for {grade} intl meal: {cap['usd']}*{usd_rate} != {cap['inr']}")
        _assert_in_md(f"USD {cap['usd']}", f"intl meal {grade} USD")
        _assert_in_md(f"₹{cap['inr']:,}", f"intl meal {grade} INR")

    # 4. Telecom, WFH setup, relocation, mileage, certification, client meal, deadlines
    _assert_in_md(f"₹{rules['telecom_limits_inr_per_month']['internet']['L1']:,}", "broadband cap")
    _assert_in_md(f"₹{rules['telecom_limits_inr_per_month']['mobile']['L1']:,}", "mobile L1-L3")
    _assert_in_md(f"₹{rules['telecom_limits_inr_per_month']['mobile']['L4']:,}", "mobile L4-L5")
    _assert_in_md(f"₹{rules['allowances']['wfh_ergonomic_setup']['amount_inr']:,}", "WFH setup")
    _assert_in_md(f"₹{rules['local_conveyance']['car_mileage_inr_per_km']} per km", "car mileage")
    _assert_in_md(f"₹{rules['local_conveyance']['two_wheeler_mileage_inr_per_km']} per km", "2W mileage")
    _assert_in_md(f"₹{rules['allowances']['certification_upskilling']['annual_cap_inr']:,}", "certification")
    _assert_in_md(f"₹{rules['allowances']['client_entertainment']['per_attendee_cap_inr']:,}", "client meal")
    _assert_in_md(f"{rules['deadlines_days']['domestic']['days']} calendar days", "domestic deadline")
    _assert_in_md(f"{rules['deadlines_days']['international']['days']} calendar days", "intl deadline")
    _assert_in_md(rules["hr_escalation_email"], "HR escalation email")

    # 5. Benchmark check
    bench_path = _ROOT / "data" / "benchmark" / "benchmark_50.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        if len(bench) != 50:
            errors.append(f"benchmark_50.json has {len(bench)} items instead of 50")
        for item in bench:
            sec = item.get("expected_section")
            if sec and sec.startswith("Policy §"):
                sec_code = sec.replace("Policy ", "")
                if sec_code not in md_text:
                    errors.append(f"Benchmark {item['id']} references unknown section '{sec}'")

    return errors


def main() -> int:
    errors = check_consistency()
    if errors:
        print("CONSISTENCY CHECK FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("CONSISTENCY CHECK PASSED: policy markdown, JSON rules, and benchmark_50.json are aligned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
