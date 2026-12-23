"""Dual-retriever adapter — merges Chroma + FAISS results by rank.

Phase 1 verified both stores use the same
``sentence-transformers/all-MiniLM-L6-v2`` model with 384-dim unit-norm
vectors, so the chunks themselves are comparable text-wise. However the
**scores** are not: Chroma returns LangChain's 0..1 "relevance_score"
(observed 0.03–0.58) while FAISS returns raw cosine via IP on normalised
vectors (observed 0.26–0.76). Those are different distributions, so the
merge here is **rank-based** only — we never compare raw scores across
stores.

De-dup key: ``(normalised source, page, 8-char content hash)``.

Fallback: if one store raises or returns nothing, the other side's
results are still returned. Both stores empty / failing → ``[]``.

This module is pure: no state, no writes, no side effects. The
``get_store()`` singletons in the two underlying pipelines are already
thread-safe lazy initialisers.
"""

from __future__ import annotations

import hashlib
from typing import Any

from app.langgraph_chatbot.config import (
    CHROMA_SCORE_FLOOR,
    MERGE_K,
    PER_STORE_K,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _content_fingerprint(text: str) -> str:
    """Stable 12-char hash of whitespace-normalised, lowercased text."""
    normalised = " ".join((text or "").split()).lower()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:12]


def _dedup_key(hit: dict[str, Any]) -> tuple[str, str, str]:
    """Build the (source, page, content-hash-prefix) dedup key for one hit."""
    return (
        (hit.get("source") or "").lower().strip(),
        str(hit.get("page")),
        _content_fingerprint(hit.get("content", ""))[:8],
    )


# ---------------------------------------------------------------------------
# safe wrappers around the two existing retrievers
# ---------------------------------------------------------------------------

def _safe_chroma_search(query: str, k: int) -> list[dict[str, Any]]:
    """Query the LangChain-side Chroma store and normalise the output shape.

    Errors are swallowed by design: if Chroma is unavailable, the merge
    should still return whatever FAISS produced.
    """
    try:
        # Lazy import so this module doesn't pull Chroma on load.
        from app.rag.vector_store import search_documents as chroma_search

        docs = chroma_search(query, k=k, score_threshold=CHROMA_SCORE_FLOOR)
        hits: list[dict[str, Any]] = []
        for i, d in enumerate(docs):
            md = d.metadata or {}
            hits.append({
                "rank": i + 1,
                "score": float(md.get("relevance_score", 0.0) or 0.0),
                "source": md.get("source"),
                "page": md.get("page"),
                "content": getattr(d, "page_content", "") or "",
                "from": "chroma",
                "metadata": dict(md),
            })
        return hits
    except Exception as exc:  # noqa: BLE001  — intentional swallow + log
        print(
            f"[langgraph.retrieval_adapter] Chroma search failed "
            f"({type(exc).__name__}: {exc}) — degrading to FAISS-only."
        )
        return []


def _safe_faiss_search(query: str, k: int) -> list[dict[str, Any]]:
    """Query the Custom-RAG-side FAISS store and normalise the output shape."""
    try:
        # Lazy import so this module doesn't pull FAISS on load.
        from app.custom_rag.vector_store import get_store as faiss_store

        raw = faiss_store().search(query, k=k)
        hits: list[dict[str, Any]] = []
        for i, (doc, score) in enumerate(raw):
            md = doc.metadata or {}
            hits.append({
                "rank": i + 1,
                "score": float(score),
                "source": md.get("source"),
                "page": md.get("page"),
                "content": doc.page_content or "",
                "from": "faiss",
                "metadata": dict(md),
            })
        return hits
    except Exception as exc:  # noqa: BLE001
        print(
            f"[langgraph.retrieval_adapter] FAISS search failed "
            f"({type(exc).__name__}: {exc}) — degrading to Chroma-only."
        )
        return []


# ---------------------------------------------------------------------------
# rank-based merge + dedupe
# ---------------------------------------------------------------------------

def _rank_merge(
    chroma_hits: list[dict[str, Any]],
    faiss_hits: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Interleave two ranked lists round-robin, dropping duplicates.

    We alternate Chroma / FAISS at each rank position so neither store
    dominates the top of the merged list. Dedup key is
    ``(source, page, short content hash)``.
    """
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    max_len = max(len(chroma_hits), len(faiss_hits))
    for rank_idx in range(max_len):
        for hits in (chroma_hits, faiss_hits):
            if rank_idx >= len(hits):
                continue
            hit = hits[rank_idx]
            key = _dedup_key(hit)
            if key in seen:
                continue
            seen.add(key)
            merged.append(hit)
            if len(merged) >= k:
                return merged
    return merged


# ---------------------------------------------------------------------------
# public entrypoint
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    k: int = MERGE_K,
    per_store_k: int = PER_STORE_K,
) -> list[dict[str, Any]]:
    """Fetch top-k chunks across both pipelines, merged by rank.

    Returns a list of normalised hit dicts::

        {
            "rank":   int,                 # rank WITHIN its source store
            "score":  float,               # raw store-native score
            "source": str | None,
            "page":   int | str | None,
            "content": str,
            "from":   "chroma" | "faiss",
            "metadata": dict,
        }

    The raw ``score`` values are kept for logging / debugging only — they
    are **not** on the same scale across stores and must not be mixed in
    any ranking logic downstream.

    If both stores fail or return nothing, returns ``[]``.
    """
    if not query or not query.strip():
        return []
    chroma_hits = _safe_chroma_search(query, k=per_store_k)
    faiss_hits = _safe_faiss_search(query, k=per_store_k)
    return _rank_merge(chroma_hits, faiss_hits, k=k)


__all__ = ["retrieve"]
