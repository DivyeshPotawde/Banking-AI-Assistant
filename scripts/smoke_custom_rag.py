"""Smoke test for the custom RAG pipeline.

Runs the pieces that don't need network / API keys so we can prove the
module graph is clean before wiring the Streamlit UI. The LLM and FAISS
end-to-end paths get a lighter touch below (guarded by env + try/except).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `app.*` importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def section(title):
    print(f"\n=== {title} ===")


def main():
    # --- 1. imports ---
    section("1. Imports")
    from app.custom_rag.ingestion.base import Document
    from app.custom_rag.ingestion.loader import load_source  # noqa: F401
    from app.custom_rag.chunking.splitter import split_documents
    from app.custom_rag.chunking.recursive import recursive_split
    from app.custom_rag.chunking.structure import structure_split
    from app.custom_rag.chunking.length import length_split
    from app.custom_rag.intent_detector import _rule_fallback
    print("All custom_rag submodules import OK")

    # --- 2. recursive chunker ---
    section("2. Recursive chunker")
    text = ("Para one sentence one. Para one sentence two.\n\n"
            "Para two line one.\nPara two line two.") * 30
    docs = [Document(page_content=text, metadata={"source": "demo.txt"})]
    chunks = recursive_split(docs, chunk_size=200, chunk_overlap=40)
    print(f"Input length: {len(text)}, produced {len(chunks)} chunks")
    assert chunks, "Recursive split produced zero chunks"
    assert all(len(c.page_content) <= 400 for c in chunks), (
        "Chunks exceeded expected upper bound"
    )
    print(f"Sample: {chunks[0].page_content[:60]!r}")

    # --- 3. structure chunker ---
    section("3. Structure chunker")
    md = (
        "# Title\nIntro text.\n\n"
        "## Section A\nBody of A.\n\n"
        "## Section B\nBody of B which is a bit longer, repeated. " * 10
    )
    structure_chunks = structure_split(
        [Document(page_content=md, metadata={"source": "demo.md"})],
        chunk_size=200,
        chunk_overlap=30,
    )
    print(f"Structure split produced {len(structure_chunks)} chunks")
    assert structure_chunks
    assert any("section" in c.metadata for c in structure_chunks), (
        "Expected a 'section' metadata key on at least one chunk"
    )

    # --- 4. length chunker ---
    section("4. Length chunker")
    plain = "word " * 500
    length_chunks = length_split(
        [Document(page_content=plain, metadata={"source": "plain.txt"})],
        chunk_size=300,
        chunk_overlap=50,
    )
    print(f"Length split produced {len(length_chunks)} chunks")
    assert length_chunks

    # --- 5. splitter dispatcher ---
    section("5. Splitter dispatcher")
    for strategy in ("recursive", "structure", "length"):
        out = split_documents(
            [Document(page_content=md, metadata={"source": "md.md"})],
            strategy=strategy,
            chunk_size=200,
            chunk_overlap=30,
        )
        print(f"strategy={strategy} -> {len(out)} chunks")
        assert out

    # Semantic strategy requires the embedding model; skip if unavailable.
    section("6. Semantic chunker (optional)")
    try:
        semantic_out = split_documents(
            [Document(page_content=md, metadata={"source": "md.md"})],
            strategy="semantic",
            chunk_size=400,
            chunk_overlap=60,
        )
        print(f"Semantic split -> {len(semantic_out)} chunks")
    except Exception as e:
        print(f"Semantic split skipped: {type(e).__name__}: {e}")

    # --- 7. intent rule-based fallback ---
    section("7. Intent detector rule fallback")
    cases = {
        "hello there": "smalltalk",
        "what is my balance": "banking_tool",
        "show my recent transactions": "banking_tool",
        "i want to order a cheque book": "cheque_book_request",
        "track my cheque book status": "banking_tool",
        "emi for 10 lakh for 5 years at 8.5%": "loan_calc",
        "explain how NEFT works": "faq",
    }
    for q, expected in cases.items():
        got = _rule_fallback(q)
        marker = "OK" if got["intent"] == expected else "MISS"
        print(f"  [{marker}] {q!r:50s} -> {got['intent']} (expected {expected})")

    # --- 8. vector store (optional, requires sentence-transformers + faiss) ---
    section("8. FAISS store round-trip (optional)")
    try:
        from app.custom_rag.vector_store import get_store
        store = get_store()
        store.replace_by_source(
            [
                Document(
                    page_content="The customer can request a cheque book once per quarter.",
                    metadata={"source": "smoke.txt", "page": 1},
                ),
                Document(
                    page_content="NEFT transfers settle in batches during banking hours.",
                    metadata={"source": "smoke.txt", "page": 1},
                ),
            ],
            source="smoke.txt",
        )
        hits = store.search("how often can I order a cheque book?", k=2)
        print(f"Store count: {store.count()}  Hits: {len(hits)}")
        for doc, score in hits:
            print(f"  score={score:.3f}  src={doc.metadata.get('source')}  "
                  f"text={doc.page_content[:60]!r}")
        # Clean up smoke doc so the store stays usable for real content.
        store.delete_by_source("smoke.txt")
        print(f"Cleaned up smoke docs. Final count: {store.count()}")
    except Exception as e:
        print(f"FAISS round-trip skipped: {type(e).__name__}: {e}")

    print("\nAll checks completed.")


if __name__ == "__main__":
    main()
