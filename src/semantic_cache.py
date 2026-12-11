"""Stage 3 (Tier 0): Slot-gated semantic cache backed by SQLite and BAAI/bge-small-en-v1.5.

Reuses a cached answer ONLY when:
1. Cosine similarity between the normalized query embedding and a cached entry
   exceeds `CACHE_SIMILARITY_THRESHOLD` (default 0.88), AND
2. Active extracted slots (`grade`, `city`, `city_tier`, `trip_type`, `expense_type`)
   match identically via `slots_key()`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from config.settings import get_settings
from src.database import DatabaseManager
from src.schemas import SlotState

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """Singleton-friendly wrapper around SentenceTransformer (`BAAI/bge-small-en-v1.5`)."""

    _shared_model = None
    _shared_model_name: str | None = None

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.dim = 384

    def _get_model(self):
        if LocalEmbedder._shared_model is not None and LocalEmbedder._shared_model_name == self.model_name:
            return LocalEmbedder._shared_model
        try:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except Exception:
                model = SentenceTransformer(self.model_name, device="cpu")
            LocalEmbedder._shared_model = model
            LocalEmbedder._shared_model_name = self.model_name
            return model
        except Exception as exc:  # pragma: no cover - fallback only if model unavailable
            logger.warning(
                "Falling back to deterministic hashing embedder because '%s' failed to load: %s",
                self.model_name,
                exc,
            )
            return None

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape `(N, 384)`."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dim), dtype=np.float32)

        model = self._get_model()
        if model is not None:
            vecs = model.encode(
                text_list,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        # Deterministic 384-d word/char-ngram projection fallback if offline without cached weights
        out = np.zeros((len(text_list), self.dim), dtype=np.float32)
        for idx, text in enumerate(text_list):
            tokens = text.lower().split()
            features = tokens + [
                text.lower()[i : i + 3] for i in range(max(0, len(text) - 2))
            ]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                out[idx, bucket] += sign
            norm = np.linalg.norm(out[idx])
            if norm > 0:
                out[idx] /= norm
        return out

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


@dataclass
class CacheHit:
    """Matched semantic cache record."""

    cache_id: int
    similarity: float
    answer: str
    citations: list[str]
    tier: int
    confidence: float


class SemanticCache:
    """Slot-gated cosine similarity cache persisted in SQLite."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: LocalEmbedder | None = None,
        threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self.db = db
        self.embedder = embedder or LocalEmbedder()
        self.threshold = threshold if threshold is not None else settings.CACHE_SIMILARITY_THRESHOLD

    def lookup(self, query_masked: str, slots: SlotState) -> CacheHit | None:
        """Return the highest-scoring slot-matching cached entry above threshold, else None."""
        skey = slots.slots_key()
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, embedding, answer, citations_json, tier, confidence
                FROM semantic_cache
                WHERE slots_key = ?
                """,
                (skey,),
            ).fetchall()

        if not rows:
            return None

        q_vec = self.embedder.encode_one(query_masked)
        best_hit: CacheHit | None = None
        best_sim = -1.0

        for row in rows:
            cached_vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if cached_vec.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, cached_vec))
            if sim > best_sim:
                best_sim = sim
                best_hit = CacheHit(
                    cache_id=int(row["id"]),
                    similarity=sim,
                    answer=row["answer"],
                    citations=json.loads(row["citations_json"]),
                    tier=int(row["tier"]),
                    confidence=float(row["confidence"]),
                )

        if best_hit is not None and best_sim >= self.threshold:
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
                    (best_hit.cache_id,),
                )
            return best_hit
        return None

    def store(
        self,
        query_masked: str,
        slots: SlotState,
        answer: str,
        citations: list[str],
        tier: int,
        confidence: float,
    ) -> None:
        """Persist a verified response in the slot-gated semantic cache."""
        vec = self.embedder.encode_one(query_masked).astype(np.float32)
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    query_masked, slots_key, embedding, answer, citations_json, tier, confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_masked,
                    slots.slots_key(),
                    vec.tobytes(),
                    answer,
                    json.dumps(citations),
                    tier,
                    confidence,
                ),
            )

    def clear(self) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM semantic_cache")
