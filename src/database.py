"""SQLite persistence layer for slot memory, semantic cache, history, and cost ledger."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config.settings import get_settings


class DatabaseManager:
    """Manages SQLite schema creation and connections for ReimburseIQ."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with Row factory and automatic commit/close."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS slot_memory (
                    conversation_id TEXT PRIMARY KEY,
                    grade TEXT,
                    city TEXT,
                    city_tier TEXT,
                    trip_type TEXT,
                    expense_type TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_history_conv
                    ON conversation_history(conversation_id, id);

                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_masked TEXT NOT NULL,
                    slots_key TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_cache_slots
                    ON semantic_cache(slots_key);

                CREATE TABLE IF NOT EXISTS cost_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    query_masked TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    tier_label TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_inr REAL NOT NULL,
                    naive_baseline_cost_inr REAL NOT NULL,
                    savings_inr REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    rerank_ran INTEGER NOT NULL DEFAULT 0,
                    escalated_to_hr INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    stages_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_conv
                    ON cost_ledger(conversation_id, id);

                CREATE TABLE IF NOT EXISTS expense_claims (
                    claim_id TEXT PRIMARY KEY,
                    trip_id TEXT,
                    trip_name TEXT,
                    employee_id TEXT NOT NULL,
                    raw_receipt_text TEXT NOT NULL,
                    merchant_name TEXT,
                    invoice_number TEXT,
                    receipt_date TEXT,
                    total_amount REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    approved_amount REAL NOT NULL DEFAULT 0.0,
                    deducted_amount REAL NOT NULL DEFAULT 0.0,
                    extracted_json TEXT NOT NULL,
                    audit_json TEXT NOT NULL,
                    employee_response TEXT NOT NULL,
                    ai_cost_inr REAL NOT NULL DEFAULT 0.0,
                    manual_baseline_inr REAL NOT NULL DEFAULT 250.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    needs_human_review INTEGER NOT NULL DEFAULT 0,
                    reviewer_notes TEXT,
                    duplicate_of_claim_id TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_claims_trip
                    ON expense_claims(trip_id);
                CREATE INDEX IF NOT EXISTS idx_claims_review
                    ON expense_claims(needs_human_review, status);

                CREATE TABLE IF NOT EXISTS admin_policy_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    config_json TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS employee_profiles (
                    employee_id TEXT PRIMARY KEY,
                    employee_name TEXT NOT NULL,
                    employee_label TEXT NOT NULL,
                    employee_level TEXT NOT NULL DEFAULT 'L4',
                    base_city TEXT NOT NULL DEFAULT 'Bengaluru',
                    department TEXT NOT NULL DEFAULT 'Engineering',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS employee_edit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    edited_by TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    old_value TEXT NOT NULL,
                    new_value TEXT NOT NULL,
                    edited_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(employee_profiles)").fetchall()
            }
            if "base_city" not in cols:
                conn.execute(
                    "ALTER TABLE employee_profiles ADD COLUMN base_city TEXT NOT NULL DEFAULT 'Bengaluru'"
                )
