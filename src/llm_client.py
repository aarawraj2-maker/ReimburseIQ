"""Unified LLM abstraction layer (100% free-tier providers with retry & fallback).

Exposes `generate_small()` (Tier 2) and `generate_large()` (Tier 3 / Naive Baseline)
with exponential backoff via `tenacity` and automatic cross-provider fallback:
  - Small chain: Gemini `gemini-2.5-flash-lite` -> Groq `llama-3.1-8b-instant` -> OpenAI-compat
  - Large chain: Gemini `gemini-2.5-flash` -> Groq `llama-3.3-70b-versatile` -> OpenAI-compat
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class TransientLLMError(RuntimeError):
    """Retryable transient API error (rate limit, timeout, 5xx)."""


@dataclass
class LLMResponse:
    """Normalized response returned by any provider in the fallback chain."""

    text: str
    provider: str
    model: str
    tier: Literal["small", "large"]
    input_tokens: int
    output_tokens: int
    latency_ms: float


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLMClient:
    """Provider-agnostic LLM client with tenacity retry and cross-provider fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def configured_providers(self) -> list[str]:
        """Return names of LLM providers with non-empty credentials."""
        active: list[str] = []
        if self.settings.GEMINI_API_KEY.strip():
            active.append("gemini")
        if self.settings.GROQ_API_KEY.strip():
            active.append("groq")
        if self.settings.OPENAI_COMPAT_API_KEY.strip() and self.settings.OPENAI_COMPAT_BASE_URL.strip():
            active.append("openai_compat")
        return active

    def generate_small(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        """Invoke Tier 2 small/fast LLM with automatic cross-provider fallback."""
        chain = self._build_chain("small")
        return self._execute_chain(chain, "small", system_prompt, user_prompt, temperature)

    def generate_large(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> LLMResponse:
        """Invoke Tier 3 large reasoning LLM with automatic cross-provider fallback."""
        chain = self._build_chain("large")
        return self._execute_chain(chain, "large", system_prompt, user_prompt, temperature)

    def _build_chain(self, tier: Literal["small", "large"]) -> list[tuple[str, str]]:
        """Order providers for the given tier based on configured credentials."""
        chain: list[tuple[str, str]] = []
        if self.settings.GEMINI_API_KEY.strip():
            model = (
                self.settings.GEMINI_SMALL_MODEL
                if tier == "small"
                else self.settings.GEMINI_LARGE_MODEL
            )
            chain.append(("gemini", model))
        if self.settings.GROQ_API_KEY.strip():
            model = (
                self.settings.GROQ_SMALL_MODEL
                if tier == "small"
                else self.settings.GROQ_LARGE_MODEL
            )
            chain.append(("groq", model))
        if self.settings.OPENAI_COMPAT_API_KEY.strip() and self.settings.OPENAI_COMPAT_BASE_URL.strip():
            model = (
                self.settings.OPENAI_COMPAT_SMALL_MODEL or self.settings.GROQ_SMALL_MODEL
                if tier == "small"
                else self.settings.OPENAI_COMPAT_LARGE_MODEL or self.settings.GROQ_LARGE_MODEL
            )
            chain.append(("openai_compat", model))
        return chain

    def _execute_chain(
        self,
        chain: list[tuple[str, str]],
        tier: Literal["small", "large"],
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMResponse:
        if not chain:
            raise RuntimeError(
                "No free-tier LLM API keys configured. Set GEMINI_API_KEY or GROQ_API_KEY in `.env`."
            )

        errors: list[str] = []
        for provider, model in chain:
            try:
                return self._call_with_retry(provider, model, tier, system_prompt, user_prompt, temperature)
            except Exception as exc:
                logger.warning("LLM provider '%s' (%s) failed: %s", provider, model, exc)
                errors.append(f"{provider}/{model}: {exc}")

        raise RuntimeError(f"All {tier} LLM providers failed -> {'; '.join(errors)}")

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        retry=retry_if_exception_type(TransientLLMError),
    )
    def _call_with_retry(
        self,
        provider: str,
        model: str,
        tier: Literal["small", "large"],
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            if provider == "gemini":
                text, in_tok, out_tok = self._call_gemini(model, system_prompt, user_prompt, temperature)
            elif provider == "groq":
                text, in_tok, out_tok = self._call_groq(model, system_prompt, user_prompt, temperature)
            elif provider == "openai_compat":
                text, in_tok, out_tok = self._call_openai_compat(model, system_prompt, user_prompt, temperature)
            else:
                raise ValueError(f"Unknown provider: {provider}")
        except TransientLLMError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "rate", "timeout", "503", "502", "500", "temporarily")):
                raise TransientLLMError(str(exc)) from exc
            raise

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=text.strip(),
            provider=provider,
            model=model,
            tier=tier,
            input_tokens=in_tok or _estimate_tokens(system_prompt + user_prompt),
            output_tokens=out_tok or _estimate_tokens(text),
            latency_ms=latency_ms,
        )

    def _call_gemini(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=25_000),
        )
        resp = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=512,
            ),
        )
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, in_tok, out_tok

    def _call_groq(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        from groq import Groq

        client = Groq(api_key=self.settings.GROQ_API_KEY, timeout=25.0)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=512,
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return text, in_tok, out_tok

    def _call_openai_compat(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        from openai import OpenAI

        client = OpenAI(
            api_key=self.settings.OPENAI_COMPAT_API_KEY,
            base_url=self.settings.OPENAI_COMPAT_BASE_URL,
            timeout=25.0,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=512,
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return text, in_tok, out_tok
