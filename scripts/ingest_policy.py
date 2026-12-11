"""Ingest `data/policy/reimbursement_policy.md` into ChromaDB & verify hybrid retrieval.

Usage:
    python -m scripts.ingest_policy
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.hybrid_retriever import HybridRetriever


def main() -> int:
    retriever = HybridRetriever()
    count = retriever.ingest(force=True)
    sample = retriever.retrieve_hybrid("hotel limit for L3 in Pune", top_k=3)
    print(f"Ingested {count} policy section chunks into ChromaDB + BM25.")
    print("Sample top-3 hybrid retrieval for 'hotel limit for L3 in Pune':")
    for c in sample:
        print(f"  - {c.section} ({c.title}) | rrf={c.rrf_score} bm25={c.bm25_score} vec={c.vector_score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
