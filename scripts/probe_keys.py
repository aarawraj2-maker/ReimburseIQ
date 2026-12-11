"""Probe configured free-tier LLM API keys and report active models.

Usage:
    python -m scripts.probe_keys
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from src.llm_client import LLMClient


def main() -> int:
    settings = get_settings()
    client = LLMClient(settings)
    configured = client.configured_providers()

    print("=== ReimburseIQ LLM Key & Model Probe ===")
    print(f"Configured providers: {configured or ['NONE']}")

    if not configured:
        print(
            "No LLM API keys found in `.env`. Set GEMINI_API_KEY and/or GROQ_API_KEY "
            "to enable Tier 2/3 LLM calls (Tiers 0, 1, and 4 work with zero keys)."
        )
        return 0

    probes = [
        ("gemini", settings.GEMINI_SMALL_MODEL, "small", bool(settings.GEMINI_API_KEY.strip())),
        ("gemini", settings.GEMINI_LARGE_MODEL, "large", bool(settings.GEMINI_API_KEY.strip())),
        ("groq", settings.GROQ_SMALL_MODEL, "small", bool(settings.GROQ_API_KEY.strip())),
        ("groq", settings.GROQ_LARGE_MODEL, "large", bool(settings.GROQ_API_KEY.strip())),
        (
            "openai_compat",
            settings.OPENAI_COMPAT_SMALL_MODEL or "default",
            "small",
            bool(settings.OPENAI_COMPAT_API_KEY.strip() and settings.OPENAI_COMPAT_BASE_URL.strip()),
        ),
    ]

    any_success = False
    for provider, model, tier, enabled in probes:
        if not enabled:
            print(f"  [SKIP] {provider:13s} | {model:28s} | key not set")
            continue
        try:
            resp = client._call_with_retry(
                provider=provider,
                model=model,
                tier=tier,  # type: ignore[arg-type]
                system_prompt="Reply with exactly: OK",
                user_prompt="Ping",
                temperature=0.0,
            )
            any_success = True
            print(
                f"  [PASS] {provider:13s} | {model:28s} | {resp.latency_ms:7.1f} ms | "
                f"tokens={resp.input_tokens}/{resp.output_tokens} | reply={resp.text!r}"
            )
        except Exception as exc:
            print(f"  [FAIL] {provider:13s} | {model:28s} | {exc}")

    return 0 if any_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
