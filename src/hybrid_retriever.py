"""Stage 5: Lean Hybrid Retrieval (BM25 + ChromaDB BAAI/bge-small-en-v1.5 + RRF).

Also provides `retrieve_vector_only(top_k=10)` for the Naive Baseline comparison.
Chunks `data/policy/reimbursement_policy.md` cleanly by `### §X.Y` section
boundaries so every retrieved chunk retains exact policy citation metadata.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from config.settings import get_settings
from src.schemas import RetrievedChunk
from src.semantic_cache import LocalEmbedder

logger = logging.getLogger(__name__)

_SUBSECTION_RE = re.compile(r"^###\s+(§\d+\.\d+)\s+(.+)$", re.MULTILINE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def parse_policy_chunks(policy_path: Path | str | None = None) -> list[dict[str, str]]:
    """Split `reimbursement_policy.md` into section-tagged chunks."""
    settings = get_settings()
    path = Path(policy_path) if policy_path else settings.policy_md_path
    raw = path.read_text(encoding="utf-8")

    matches = list(_SUBSECTION_RE.finditer(raw))
    if not matches:
        return [
            {
                "chunk_id": "policy_full",
                "section": "Policy §1",
                "title": "Corporate Reimbursement Policy",
                "text": raw.strip(),
            }
        ]

    chunks: list[dict[str, str]] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        sec_num = m.group(1).strip()
        title = m.group(2).strip()
        body = raw[start:end].strip()
        chunks.append(
            {
                "chunk_id": f"sec_{sec_num.replace('§', '').replace('.', '_')}",
                "section": f"Policy {sec_num}",
                "title": title,
                "text": body,
            }
        )
    return chunks


class HybridRetriever:
    """Combines BM25 lexical search and ChromaDB vector search via Reciprocal Rank Fusion."""

    COLLECTION_NAME = "reimburseiq_policy_v1"

    def __init__(
        self,
        embedder: LocalEmbedder | None = None,
        policy_path: Path | str | None = None,
        chroma_dir: Path | str | None = None,
    ) -> None:
        settings = get_settings()
        self.embedder = embedder or LocalEmbedder()
        self.policy_path = Path(policy_path) if policy_path else settings.policy_md_path
        self.chroma_dir = Path(chroma_dir) if chroma_dir else settings.chroma_path
        self.rrf_k = settings.RRF_K

        self.chunks = parse_policy_chunks(self.policy_path)
        self._chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self._bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])

        self._chroma_collection = None
        self._local_embeddings = None
        self._init_vector_index()

    def _init_vector_index(self, force_reingest: bool = False) -> None:
        """Initialize persistent ChromaDB collection (or numpy cosine fallback if unavailable)."""
        try:
            import chromadb

            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            if force_reingest:
                try:
                    client.delete_collection(self.COLLECTION_NAME)
                except Exception:
                    pass
            collection = client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            if collection.count() != len(self.chunks) or force_reingest:
                self._upsert_to_chroma(collection)
            self._chroma_collection = collection
        except Exception as exc:  # pragma: no cover - safety fallback if chromadb unavailable
            logger.warning("ChromaDB unavailable, using in-memory numpy vector index: %s", exc)
            self._local_embeddings = self.embedder.encode([c["text"] for c in self.chunks])

    def _upsert_to_chroma(self, collection) -> None:
        ids = [c["chunk_id"] for c in self.chunks]
        docs = [c["text"] for c in self.chunks]
        metas = [{"section": c["section"], "title": c["title"]} for c in self.chunks]
        embeddings = self.embedder.encode(docs).tolist()
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)

    def ingest(self, force: bool = True) -> int:
        """Re-parse policy markdown and rebuild both ChromaDB and BM25 indices."""
        self.chunks = parse_policy_chunks(self.policy_path)
        self._chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self._bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
        self._init_vector_index(force_reingest=force)
        return len(self.chunks)

    def _vector_search(self, query: str, top_n: int) -> list[tuple[str, float]]:
        q_vec = self.embedder.encode_one(query)
        if self._chroma_collection is not None:
            res = self._chroma_collection.query(
                query_embeddings=[q_vec.tolist()],
                n_results=min(top_n, len(self.chunks)),
                include=["distances"],
            )
            ids = res["ids"][0]
            distances = res["distances"][0]
            # Chroma cosine distance = 1 - cosine_similarity
            return [(cid, max(0.0, 1.0 - float(dist))) for cid, dist in zip(ids, distances)]

        if self._local_embeddings is None:
            self._local_embeddings = self.embedder.encode([c["text"] for c in self.chunks])
        sims = self._local_embeddings @ q_vec
        ranked_idx = sims.argsort()[::-1][:top_n]
        return [(self.chunks[int(i)]["chunk_id"], max(0.0, float(sims[int(i)]))) for i in ranked_idx]

    def _bm25_search(self, query: str, top_n: int) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(_tokenize(query))
        max_s = float(max(scores)) if len(scores) and max(scores) > 0 else 1.0
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [(self.chunks[i]["chunk_id"], float(scores[i]) / max_s) for i in ranked_idx]

    def retrieve_hybrid(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve lean top-k chunks via BM25 + ChromaDB fused with RRF."""
        settings = get_settings()
        k = top_k or settings.HYBRID_TOP_K
        pool_n = min(len(self.chunks), max(k * 3, 10))

        bm25_ranked = self._bm25_search(query, pool_n)
        vec_ranked = self._vector_search(query, pool_n)

        bm25_scores = dict(bm25_ranked)
        vec_scores = dict(vec_ranked)
        rrf_scores: dict[str, float] = {}

        for rank, (cid, _) in enumerate(bm25_ranked, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (cid, _) in enumerate(vec_ranked, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        max_possible_rrf = 2.0 / (self.rrf_k + 1)
        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        results: list[RetrievedChunk] = []
        for cid, raw_rrf in ordered:
            meta = self._chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    section=meta["section"],
                    title=meta["title"],
                    text=meta["text"],
                    bm25_score=round(bm25_scores.get(cid, 0.0), 4),
                    vector_score=round(vec_scores.get(cid, 0.0), 4),
                    rrf_score=round(raw_rrf / max_possible_rrf, 4),
                )
            )
        return results

    def retrieve_vector_only(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Naive Baseline retrieval: top-10 vector-only chunks from ChromaDB (no BM25/RRF)."""
        settings = get_settings()
        k = top_k or settings.NAIVE_TOP_K
        vec_ranked = self._vector_search(query, k)
        results: list[RetrievedChunk] = []
        for cid, vscore in vec_ranked:
            meta = self._chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    section=meta["section"],
                    title=meta["title"],
                    text=meta["text"],
                    bm25_score=0.0,
                    vector_score=round(vscore, 4),
                    rrf_score=round(vscore, 4),
                )
            )
        return results
