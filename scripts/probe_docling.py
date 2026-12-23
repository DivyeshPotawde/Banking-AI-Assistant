"""Probe docling's output on a realistic multi-page PDF.

Prints what collections docling actually populates and whether items
carry usable provenance / page_no fields. Lets us see why the current
extractor was falling back to the single-blob path for real PDFs.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TEST_PDF = PROJECT_ROOT / "storage" / "uploads_custom" / "_probe_four_pages.pdf"


def build_realistic_pdf():
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    TEST_PDF.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(TEST_PDF), pagesize=letter)

    pages = [
        ("Page 1 — Introduction",
         "Banking FAQ section one. This section covers the basics of "
         "savings accounts and interest rates offered by Bank of America."),
        ("Page 2 — Fees",
         "Fee schedule details. Monthly maintenance, wire transfer, "
         "and overdraft fees are summarised in the table below."),
        ("Page 3 — Loan products",
         "Loan products include personal, auto, and mortgage. "
         "Interest rates vary by term and credit profile."),
        ("Page 4 — Appendix",
         "Appendix with regulatory disclosures and contact info "
         "for customer service escalations."),
    ]

    for title, body in pages:
        c.setFont("Helvetica-Bold", 16)
        c.drawString(72, 720, title)
        c.setFont("Helvetica", 11)
        # Wrap body manually at ~80 chars
        y = 680
        for chunk_start in range(0, len(body), 70):
            c.drawString(72, y, body[chunk_start:chunk_start + 70])
            y -= 16
        c.showPage()
    c.save()
    print(f"Built {TEST_PDF} ({TEST_PDF.stat().st_size} bytes)")


def probe():
    from docling.document_converter import DocumentConverter

    conv = DocumentConverter()
    result = conv.convert(str(TEST_PDF))
    doc = result.document

    print("\n=== DoclingDocument attributes ===")
    for name in ("texts", "tables", "pictures", "pages", "body", "furniture"):
        val = getattr(doc, name, "<missing>")
        if hasattr(val, "__len__"):
            print(f"  {name}: len={len(val)}  type={type(val).__name__}")
        else:
            print(f"  {name}: {type(val).__name__}")

    print("\n=== doc.pages ===")
    pages = getattr(doc, "pages", None)
    if pages:
        for k, v in list(pages.items())[:5]:
            print(f"  page_no={k}  item={type(v).__name__}")

    print("\n=== doc.texts[:3] shape ===")
    texts = getattr(doc, "texts", None) or []
    for i, item in enumerate(texts[:5]):
        text = getattr(item, "text", "")
        prov = getattr(item, "prov", None)
        prov_pages = []
        if prov:
            for p in prov:
                prov_pages.append(getattr(p, "page_no", None))
        print(f"  [{i}] type={type(item).__name__}  "
              f"prov_pages={prov_pages}  text={text[:60]!r}")

    print("\n=== iterate_items() yield shape ===")
    try:
        it = doc.iterate_items()
        for idx, item in enumerate(it):
            if idx >= 10:
                break
            # iterate_items returns (NodeItem, level) tuples in some versions
            if isinstance(item, tuple):
                node = item[0]
                level = item[1] if len(item) > 1 else None
            else:
                node = item
                level = None
            text = getattr(node, "text", "")
            prov = getattr(node, "prov", None)
            prov_pages = []
            if prov:
                for p in prov:
                    prov_pages.append(getattr(p, "page_no", None))
            print(f"  [{idx}] type={type(node).__name__}  level={level}  "
                  f"prov_pages={prov_pages}  text={text[:60]!r}")
    except Exception as e:
        print(f"  iterate_items failed: {type(e).__name__}: {e}")

    print("\n=== Markdown export sample ===")
    try:
        md = doc.export_to_markdown() or ""
        print(f"  total len: {len(md)}")
        print(f"  first 300 chars:\n{md[:300]!r}")
        # Does the markdown contain any page-break markers?
        for marker in ("<!-- page", "---", "\f"):
            print(f"  contains {marker!r}: {marker in md}")
    except Exception as e:
        print(f"  export_to_markdown failed: {e}")


if __name__ == "__main__":
    build_realistic_pdf()
    probe()
