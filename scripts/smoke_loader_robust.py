"""Verify the hardened file_loader on two scenarios:

1. Clean reportlab PDF with proper provenance — expect 4 Documents.
2. A fake docling-result where every item has NO prov — expect the
   markdown-split fallback to still give us 4 Documents.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.custom_rag.ingestion.file_loader import (
    _collect_per_page,
    _split_markdown_across_pages,
    load_file,
)


def scenario_real_pdf():
    print("\n=== Scenario 1: real reportlab PDF (provenance populated) ===")
    pdf = PROJECT_ROOT / "storage" / "uploads_custom" / "_probe_four_pages.pdf"
    if not pdf.exists():
        print(f"SKIP — generate the test PDF first via scripts/probe_docling.py")
        return
    docs = load_file(str(pdf))
    print(f"load_file returned {len(docs)} Documents")
    for d in docs:
        print(f"  page={d.metadata.get('page')}  len={len(d.page_content)}  "
              f"snip={d.page_content[:60]!r}")
    assert len(docs) == 4, f"expected 4 pages, got {len(docs)}"


def scenario_no_provenance():
    print("\n=== Scenario 2: fake doc with NO prov on any item ===")
    # Simulate a docling output where iterate_items returns items that have
    # .text but no .prov at all — this is the shape that was defeating the
    # previous extractor.
    fake_items = [
        SimpleNamespace(text=f"Section {i} content paragraph " * 5, prov=[])
        for i in range(1, 9)
    ]

    class FakeDoc:
        pages = {1: object(), 2: object(), 3: object(), 4: object()}
        texts = fake_items
        tables = []
        pictures = []
        body = None

        def iterate_items(self):
            for n in fake_items:
                yield n

        def export_to_markdown(self):
            return "\n\n".join(item.text for item in fake_items)

    doc = FakeDoc()
    pages_text = _collect_per_page(doc, num_pages=4)
    non_empty = [p for p, t in pages_text.items() if t.strip()]
    print(f"layer-1+2 captured {len(non_empty)} non-empty page(s)")

    # Because no prov, the markdown-split fallback should kick in.
    if len(non_empty) <= 1:
        pages_text = _split_markdown_across_pages(doc.export_to_markdown(), 4)
        print(f"after fallback: {len(pages_text)} pages")
    for p, t in sorted(pages_text.items()):
        print(f"  page={p}  len={len(t)}  snip={t[:50]!r}")
    assert len(pages_text) == 4, f"expected 4-page split, got {len(pages_text)}"


def scenario_prov_but_only_page_1():
    print("\n=== Scenario 3: all items claim page 1, but doc.pages says 3 ===")
    fake_items = [
        SimpleNamespace(
            text=f"Chunk {i} text content filler " * 4,
            prov=[SimpleNamespace(page_no=1)],
        )
        for i in range(1, 7)
    ]

    class FakeDoc:
        pages = {1: object(), 2: object(), 3: object()}
        texts = fake_items
        tables = []
        pictures = []
        body = None

        def iterate_items(self):
            for n in fake_items:
                yield n

        def export_to_markdown(self):
            return "\n\n".join(item.text for item in fake_items)

    doc = FakeDoc()
    pages_text = _collect_per_page(doc, num_pages=3)
    non_empty = [p for p in pages_text if pages_text[p].strip()]
    print(f"layer-1+2 non-empty pages: {non_empty}")

    # Only page 1 has content → fallback must kick in to spread across 3 pages.
    if len(non_empty) <= 1:
        pages_text = _split_markdown_across_pages(doc.export_to_markdown(), 3)
        print(f"after fallback: {sorted(pages_text.keys())}")
    assert len(pages_text) == 3, f"expected 3 pages after fallback, got {len(pages_text)}"


if __name__ == "__main__":
    scenario_real_pdf()
    scenario_no_provenance()
    scenario_prov_but_only_page_1()
    print("\nAll loader scenarios pass.")
