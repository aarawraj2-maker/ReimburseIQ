"""Centralized configuration for ReimburseIQ.

Loads environment variables from `.env` (if present) via `pydantic-settings`,
resolves repository-relative storage/policy paths cleanly regardless of CWD,
and exposes the 5-tier cascade thresholds and shadow pricing configuration.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings for the ReimburseIQ 8-stage pipeline and UI."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "ReimburseIQ"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_BASE_URL: str = "http://localhost:8000"
    HR_ESCALATION_EMAIL: str = "hr-reimbursements@company.com"
    AUTH_SECRET: str = ""

    # LLM API Keys (100% Free Tier)
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENAI_COMPAT_BASE_URL: str = ""
    OPENAI_COMPAT_API_KEY: str = ""
    OPENAI_COMPAT_SMALL_MODEL: str = ""
    OPENAI_COMPAT_LARGE_MODEL: str = ""

    # Model Identifiers
    GEMINI_SMALL_MODEL: str = "gemini-2.5-flash-lite"
    GEMINI_LARGE_MODEL: str = "gemini-2.5-flash"
    GROQ_SMALL_MODEL: str = "llama-3.1-8b-instant"
    GROQ_LARGE_MODEL: str = "llama-3.3-70b-versatile"

    # Local CPU Models
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "ms-marco-MiniLM-L-12-v2"

    # 5-Tier Cascade Thresholds
    CACHE_SIMILARITY_THRESHOLD: float = Field(default=0.88, ge=0.0, le=1.0)
    RERANK_AMBIGUITY_MARGIN: float = Field(default=0.06, ge=0.0, le=1.0)
    TIER2_CONFIDENCE_THRESHOLD: float = Field(default=0.72, ge=0.0, le=1.0)
    TIER3_CONFIDENCE_THRESHOLD: float = Field(default=0.50, ge=0.0, le=1.0)

    # Retrieval Parameters
    HYBRID_TOP_K: int = Field(default=4, ge=1, le=20)
    NAIVE_TOP_K: int = Field(default=10, ge=1, le=30)
    RRF_K: int = Field(default=60, ge=1)

    # Storage & Data Paths (relative to PROJECT_ROOT unless absolute)
    SQLITE_DB_PATH: str = "data/storage/reimburseiq.db"
    CHROMA_PERSIST_DIR: str = "data/storage/chroma"
    POLICY_MD_PATH: str = "data/policy/reimbursement_policy.md"
    POLICY_RULES_PATH: str = "data/policy/policy_rules.json"
    SHADOW_PRICING_PATH: str = "config/shadow_pricing.json"

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a path relative to the repository root if not already absolute."""
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def sqlite_path(self) -> Path:
        return self.resolve_path(self.SQLITE_DB_PATH)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.CHROMA_PERSIST_DIR)

    @property
    def policy_md_path(self) -> Path:
        return self.resolve_path(self.POLICY_MD_PATH)

    @property
    def policy_rules_path(self) -> Path:
        return self.resolve_path(self.POLICY_RULES_PATH)

    @property
    def shadow_pricing_path(self) -> Path:
        return self.resolve_path(self.SHADOW_PRICING_PATH)

    def load_shadow_pricing(self) -> dict[str, Any]:
        """Load INR shadow compute pricing table from JSON."""
        with self.shadow_pricing_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
