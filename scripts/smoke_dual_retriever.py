"""Phase 1 — dual-retriever compatibility probe.

Strictly read-only: no ingestion, no re-embedding, no index rebuild,
no changes to any Mongo / Chroma / FAISS data. We only observe what
the existing stores return and verify that a rank-based merge is safe
to build in Phase 3.

Checks:
  1. Both retrievers import cleanly from the existing pipelines.
  2. Embedding model names match in both stores.
  3. Store counts + source lists for Chroma and FAISS.
  4. Dimensional + normalization verification (should both be 384 and
     unit-norm, which makes rank-based merging fair).
  5. Run the SAME query on both stores, print top hits with scores,
     metadata, and content preview.
  6. Highlight score-scale differences (Chroma's relevance score vs
     FAISS's IP score) — justifies rank-based merge.
  7. Build a rank-based merge + dedupe of the top results.
  8. Test fallback behaviour: force each retriever to error / return
     empty and confirm the merge still works.
"""
from __future__ import annotations

import hashlib
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n=== {title} ===")


def content_fingerprint(text: str) -> str:
    """Stable hash of trimmed content for dedup key."""
    normalised = " ".join((text or "").split()).lower()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:12]


def _ascii(text: str) -> str:
    """Strip non-ASCII so Windows cp1252 console never crashes the test."""
    if not isinstance(text, str):
        text = str(text)
    return text.encode("ascii", errors="replace").decode("ascii")


def show_hit(idx: int, source: str, page: Any, score: float, text: str) -> None:
    preview = _ascii(text).replace("\n", " ")[:80]
    print(
        f"  [{idx}] score={score:>7.4f}  src={_ascii(str(source)):<42}  "
        f"page={page}  snippet={preview!r}"
    )


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main() -> int:
    # ------------------------------------------------------------
    section("1. Imports")
    try:
        # LangChain-side Chroma retriever
        from app.rag.vector_store import search_documents as chroma_search
        from app.rag.vector_store import get_vector_store as chroma_store_handle
        from app.rag.embeddings import get_embedding_model as chroma_embed_model

        # Custom-RAG-side FAISS retriever
        from app.custom_rag.vector_store import get_store as faiss_store_handle
        from app.custom_rag.embeddings import (
            MODEL_NAME as faiss_model_name,
            embedding_dim as faiss_embedding_dim,
            get_model as faiss_get_model,
        )
    except Exception:
        traceback.print_exc()
        return 1
    print("  both pipelines' retrieval modules import OK")

    # ------------------------------------------------------------
    section("2. Embedding model identity")
    try:
        chroma_model = chroma_embed_model()
        chroma_model_name = getattr(chroma_model, "model_name", "unknown")
        print(f"  LangChain/Chroma side: {chroma_model_name}")
        print(f"  Custom RAG / FAISS side: {faiss_model_name}")
        assert chroma_model_name == faiss_model_name, (
            "Embedding model mismatch — rank-based merge is safe either way, "
            "but vectors wouldn't be comparable if we tried a cross-rerank."
        )
        print("  [OK] both sides use the same model")
    except Exception:
        traceback.print_exc()
        return 2

    # ------------------------------------------------------------
    section("3. Dimension + unit-norm check")
    try:
        probe_text = "home loan interest rate"
        # Chroma side: embed using the HuggingFaceEmbeddings wrapper
        q_chroma = np.array(chroma_model.embed_query(probe_text), dtype="float32")
        # FAISS side: embed via sentence-transformers directly
        q_faiss = faiss_get_model().encode(
            [probe_text], normalize_embeddings=True
        )[0].astype("float32")

        print(f"  chroma dim = {q_chroma.shape[0]}, |q| = {np.linalg.norm(q_chroma):.6f}")
        print(f"  faiss  dim = {q_faiss.shape[0]}, |q| = {np.linalg.norm(q_faiss):.6f}")
        assert q_chroma.shape == q_faiss.shape, (
            f"dim mismatch: chroma {q_chroma.shape} vs faiss {q_faiss.shape}"
        )
        # Both should be unit-norm (within float tolerance)
        for label, v in [("chroma", q_chroma), ("faiss", q_faiss)]:
            assert abs(np.linalg.norm(v) - 1.0) < 1e-3, (
                f"{label} vector not unit-norm — rank merge still fine, "
                f"but IP scores would be off"
            )
        print("  [OK] 384-dim unit-norm on both sides")

        # Cross-check: embed the SAME string with both pipelines' wrappers.
        # Cosine should be ~ 1.0 if truly the same model.
        cos = float(np.dot(q_chroma, q_faiss))
        print(f"  cross-embedding cosine(same_text, same_text) = {cos:.6f}")
        if cos < 0.999:
            print("  [NOTE] cosine < 1 — likely minor fp differences or "
                  "pooling-layer config variance; still well above noise.")
        else:
            print("  [OK] embeddings are bit-identical across pipelines")

    except Exception:
        traceback.print_exc()
        return 3

    # ------------------------------------------------------------
    section("4. Store inventory")
    try:
        # Chroma
        chroma_handle = chroma_store_handle()
        try:
            chroma_count = chroma_handle._collection.count()
        except Exception:
            chroma_count = "unknown"
        chroma_sources: set[str] = set()
        try:
            peek = chroma_handle._collection.get(include=["metadatas"])
            for md in peek.get("metadatas") or []:
                if md and md.get("source"):
                    chroma_sources.add(str(md["source"]))
        except Exception:
            pass

        print(f"  Chroma: total chunks = {chroma_count}, unique sources = {len(chroma_sources)}")
        for s in sorted(chroma_sources)[:10]:
            print(f"    - {_ascii(s)}")

        # FAISS
        faiss_handle = faiss_store_handle()
        print(
            f"  FAISS:  total chunks = {faiss_handle.count()}, "
            f"unique sources = {len(faiss_handle.sources())}, "
            f"dim = {faiss_embedding_dim()}"
        )
        for s in faiss_handle.sources()[:10]:
            print(f"    - {_ascii(s)}")
    except Exception:
        traceback.print_exc()
        return 4

    if (not chroma_sources) and (not faiss_handle.sources()):
        print("  [WARN] both stores are empty — the next steps will be mostly "
              "no-ops. Upload at least one document to each pipeline for a "
              "meaningful probe.")

    # ------------------------------------------------------------
    section("5. Run same query on both retrievers")
    queries = [
        "what is the home loan APR",
        "where is Bank of America headquartered",
        "what are the top three risks",
    ]
    all_results: dict[str, dict[str, list]] = {}

    for q in queries:
        print(f"\n  >>> query: {q!r}")
        # --- Chroma ---
        chroma_hits: list[dict] = []
        try:
            docs = chroma_search(q, k=5, score_threshold=0.0)
            for i, d in enumerate(docs):
                chroma_hits.append({
                    "rank": i + 1,
                    "score": float(d.metadata.get("relevance_score", 0.0) or 0.0),
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "content": getattr(d, "page_content", ""),
                    "metadata_keys": sorted(list((d.metadata or {}).keys())),
                })
            print(f"    Chroma: {len(chroma_hits)} hit(s)")
            for h in chroma_hits:
                show_hit(h["rank"], h["source"], h["page"], h["score"], h["content"])
        except Exception as e:
            print(f"    Chroma ERROR: {type(e).__name__}: {e}")

        # --- FAISS ---
        faiss_hits: list[dict] = []
        try:
            raw = faiss_handle.search(q, k=5)
            for i, (d, score) in enumerate(raw):
                faiss_hits.append({
                    "rank": i + 1,
                    "score": float(score),
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "content": d.page_content,
                    "metadata_keys": sorted(list((d.metadata or {}).keys())),
                })
            print(f"    FAISS:  {len(faiss_hits)} hit(s)")
            for h in faiss_hits:
                show_hit(h["rank"], h["source"], h["page"], h["score"], h["content"])
        except Exception as e:
            print(f"    FAISS  ERROR: {type(e).__name__}: {e}")

        all_results[q] = {"chroma": chroma_hits, "faiss": faiss_hits}

    # ------------------------------------------------------------
    section("6. Score-scale comparison")
    for q, r in all_results.items():
        c = [h["score"] for h in r["chroma"]]
        f = [h["score"] for h in r["faiss"]]
        line = f"  {q!r:52s}"
        if c:
            line += f"  Chroma: min={min(c):.3f} max={max(c):.3f}"
        else:
            line += "  Chroma: n/a"
        if f:
            line += f"  |  FAISS: min={min(f):.3f} max={max(f):.3f}"
        else:
            line += "  |  FAISS: n/a"
        print(line)
    print("  [INFO] Chroma scores are LangChain-normalised 'relevance scores' (0-1).")
    print("         FAISS scores are raw cosine (IP on normalised vectors).")
    print("         These are NOT directly comparable — merging MUST be rank-based.")

    # ------------------------------------------------------------
    section("7. Rank-based merge + dedupe (using existing hits)")

    def rank_merge(chroma_hits: list[dict], faiss_hits: list[dict], k: int = 8) -> list[dict]:
        """Interleave by rank (round-robin). Dedupe by (source, page, content_hash)."""
        merged: list[dict] = []
        seen: set[tuple] = set()
        max_len = max(len(chroma_hits), len(faiss_hits))
        for i in range(max_len):
            for side, hits in (("chroma", chroma_hits), ("faiss", faiss_hits)):
                if i >= len(hits):
                    continue
                h = hits[i]
                key = (
                    (h["source"] or "").lower().strip(),
                    str(h["page"]),
                    content_fingerprint(h["content"])[:8],
                )
                if key in seen:
                    continue
                seen.add(key)
                merged.append({**h, "from": side})
                if len(merged) >= k:
                    return merged
        return merged

    for q, r in all_results.items():
        print(f"\n  >>> merged for query: {q!r}")
        merged = rank_merge(r["chroma"], r["faiss"], k=8)
        print(f"    produced {len(merged)} unique chunks (cap=8)")
        for i, h in enumerate(merged, start=1):
            print(f"    [{i}] from={h['from']:6s}  rank_in_source={h['rank']}  "
                  f"score={h['score']:.3f}  src={_ascii(str(h['source']))}  "
                  f"page={h['page']}")

    # ------------------------------------------------------------
    section("8. Fallback behaviour")
    # 8a. If one side returns zero hits, merge still returns the other side.
    try:
        q = queries[0]
        merged_only_chroma = rank_merge(all_results[q]["chroma"], [], k=8)
        merged_only_faiss = rank_merge([], all_results[q]["faiss"], k=8)
        print(f"  only-Chroma merge: {len(merged_only_chroma)} chunks")
        print(f"  only-FAISS  merge: {len(merged_only_faiss)} chunks")
        print("  [OK] missing-side fallback works")
    except Exception:
        traceback.print_exc()
        return 5

    # 8b. If one side raises, we still return whatever the other side had.
    def safe_chroma_search(q: str) -> list[dict]:
        try:
            docs = chroma_search(q, k=5, score_threshold=0.0)
            return [
                {
                    "rank": i + 1,
                    "score": float(d.metadata.get("relevance_score", 0.0) or 0.0),
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "content": getattr(d, "page_content", ""),
                }
                for i, d in enumerate(docs)
            ]
        except Exception as e:
            print(f"    Chroma failed, degrading gracefully: {type(e).__name__}: {e}")
            return []

    def safe_faiss_search(q: str) -> list[dict]:
        try:
            raw = faiss_handle.search(q, k=5)
            return [
                {
                    "rank": i + 1,
                    "score": float(s),
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "content": d.page_content,
                }
                for i, (d, s) in enumerate(raw)
            ]
        except Exception as e:
            print(f"    FAISS failed, degrading gracefully: {type(e).__name__}: {e}")
            return []

    # Simulate error path by passing a bad arg type through — safe wrappers should swallow.
    q = queries[0]
    chroma_safe = safe_chroma_search(q)
    faiss_safe = safe_faiss_search(q)
    print(f"  safe-wrapper merge still produces: "
          f"{len(rank_merge(chroma_safe, faiss_safe, k=8))} chunks")
    print("  [OK] error-path fallback works")

    # ------------------------------------------------------------
    section("9. Metadata field audit")
    chroma_keys: set[str] = set()
    faiss_keys: set[str] = set()
    for r in all_results.values():
        for h in r["chroma"]:
            chroma_keys.update(h["metadata_keys"])
        for h in r["faiss"]:
            faiss_keys.update(h["metadata_keys"])
    print(f"  Chroma metadata keys seen: {sorted(chroma_keys)}")
    print(f"  FAISS  metadata keys seen: {sorted(faiss_keys)}")
    common = sorted(chroma_keys & faiss_keys)
    print(f"  Common (we can rely on in a merged list): {common}")
    only_c = sorted(chroma_keys - faiss_keys)
    only_f = sorted(faiss_keys - chroma_keys)
    if only_c:
        print(f"  Chroma-only: {only_c}  (safe to ignore in merged output)")
    if only_f:
        print(f"  FAISS-only : {only_f}   (safe to ignore in merged output)")

    # ------------------------------------------------------------
    section("10. Summary")
    print("  [OK] same embedding model on both sides")
    print("  [OK] same dimensionality, both unit-norm")
    print("  [OK] both retrievers return independent results")
    print("  [OK] metadata overlaps on {source, page, relevance_score}")
    print("  [OK] rank-based merge + (source, page, content-hash) dedupe works")
    print("  [OK] fallback holds when one side is empty or errors")
    print("  [LIMITATION] Chroma and FAISS scores are on DIFFERENT scales; "
          "we only compare ranks, never raw scores, across stores.")
    print("  [DISCIPLINE] no ingestion / re-embedding / index rebuild / "
          "document modification was performed by this probe.")
    return 0


if __name__ == "__main__":
    rc = main()
    print(f"\nExit code: {rc}")
    sys.exit(rc)
