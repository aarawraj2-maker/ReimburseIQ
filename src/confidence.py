"""Three-signal confidence scorer for Tier 2 -> Tier 3 escalation & Tier 4 fallback.

Combines:
1. `retrieval_score`: normalized top chunk relevance score (0.0 - 1.0)
2. `citation_score`: presence of explicit `Policy §X.Y` citations matching retrieved sections
3. `self_check_score`: structured self-check score emitted by the LLM (0.0 - 1.0)
"""

from __future__ import annotations

import re

from src.schemas import ConfidenceBreakdown, RetrievedChunk

_SECTION_CITE_RE = re.compile(r"(?:Policy\s*)?§\s*(\d+\.\d+)", re.IGNORECASE)
_SELF_CHECK_RE = re.compile(r"SELF_CHECK_CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?)", re.IGNORECASE)
_INSUFFICIENT_RE = re.compile(
    r"\b(not\s+covered\s+in\s+(?:the\s+)?policy|insufficient\s+information|"
    r"cannot\s+determine\s+from\s+the\s+policy|contact\s+hr|unable\s+to\s+verify)\b",
    re.IGNORECASE,
)


def parse_and_strip_self_check(raw_text: str) -> tuple[str, float | None]:
    """Extract `SELF_CHECK_CONFIDENCE: 0.XX` from LLM output and strip the metadata line."""
    match = _SELF_CHECK_RE.search(raw_text)
    score: float | None = None
    if match:
        try:
            score = max(0.0, min(1.0, float(match.group(1))))
        except ValueError:
            score = None
    cleaned = _SELF_CHECK_RE.sub("", raw_text).strip()
    return cleaned, score


def extract_citations(text: str) -> list[str]:
    """Return deduplicated canonical `Policy §X.Y` citations present in text."""
    seen: list[str] = []
    for m in _SECTION_CITE_RE.finditer(text):
        cite = f"Policy §{m.group(1)}"
        if cite not in seen:
            seen.append(cite)
    return seen


def score_confidence(
    answer_text: str,
    chunks: list[RetrievedChunk],
    self_check_raw: float | None = None,
) -> ConfidenceBreakdown:
    """Compute weighted 3-signal confidence score in `[0.0, 1.0]`."""
    # 1. Normalized retrieval score
    if chunks:
        top_chunk = chunks[0]
        if top_chunk.rerank_score is not None:
            retrieval_score = max(0.0, min(1.0, float(top_chunk.rerank_score)))
        else:
            retrieval_score = max(0.0, min(1.0, float(top_chunk.rrf_score)))
    else:
        retrieval_score = 0.0

    # 2. Explicit policy citation presence & alignment with retrieved chunks
    cited = extract_citations(answer_text)
    retrieved_sections = {c.section for c in chunks}
    if cited:
        aligned = any(c in retrieved_sections for c in cited)
        citation_score = 1.0 if aligned or not retrieved_sections else 0.75
    elif "§" in answer_text:
        citation_score = 0.4
    else:
        citation_score = 0.0

    # 3. Structured self-check score (penalize if LLM itself says policy lacks info)
    if self_check_raw is not None:
        self_check_score = max(0.0, min(1.0, float(self_check_raw)))
    else:
        self_check_score = 0.75 if cited else 0.45

    if _INSUFFICIENT_RE.search(answer_text):
        self_check_score = min(self_check_score, 0.40)

    combined = round(
        0.35 * retrieval_score + 0.30 * citation_score + 0.35 * self_check_score,
        4,
    )
    return ConfidenceBreakdown(
        retrieval_score=round(retrieval_score, 4),
        citation_score=round(citation_score, 4),
        self_check_score=round(self_check_score, 4),
        combined_score=combined,
        cited_sections=cited,
    )
