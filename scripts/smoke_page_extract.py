"""Exercise the per-page docling extractor on a tiny synthetic PDF.

Generates a 3-page PDF using reportlab if available; otherwise falls back
to raw PDF bytes written by hand (no external dep). Then runs load_file
and reports how many Documents came out with what page_no metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.custom_rag.ingestion.file_loader import load_file


HAND_ROLLED_PDF = br"""%PDF-1.1
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Count 3/Kids[3 0 R 6 0 R 9 0 R]>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>stream
BT /F1 18 Tf 20 150 Td (Hello Page One) Tj ET
endstream endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
6 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 7 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
7 0 obj<</Length 44>>stream
BT /F1 18 Tf 20 150 Td (Hello Page Two) Tj ET
endstream endobj
9 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 10 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
10 0 obj<</Length 46>>stream
BT /F1 18 Tf 20 150 Td (Hello Page Three) Tj ET
endstream endobj
xref
0 11
0000000000 65535 f
0000000015 00000 n
0000000058 00000 n
0000000108 00000 n
0000000206 00000 n
0000000290 00000 n
0000000340 00000 n
0000000438 00000 n
0000000522 00000 n
0000000522 00000 n
0000000620 00000 n
trailer<</Size 11/Root 1 0 R>>
startxref
705
%%EOF
"""


def main():
    out = PROJECT_ROOT / "storage" / "uploads_custom" / "_smoke_three_pages.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Prefer reportlab (clean text extraction); fall back to hand-rolled bytes.
    try:
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(out), pagesize=(300, 300))
        for i in (1, 2, 3):
            c.drawString(40, 150, f"This is page number {i}.")
            c.drawString(40, 120, f"Paragraph {i}A content.")
            c.showPage()
        c.save()
        print(f"Generated 3-page PDF with reportlab at {out}")
    except Exception as e:
        print(f"reportlab unavailable ({e}); writing hand-rolled 3-page PDF.")
        out.write_bytes(HAND_ROLLED_PDF)

    docs = load_file(str(out))
    print(f"\nload_file returned {len(docs)} Documents.")
    for d in docs:
        snippet = d.page_content[:60].replace("\n", " ")
        print(f"  page={d.metadata.get('page')}  len={len(d.page_content)}  "
              f"snippet={snippet!r}")

    assert len(docs) >= 2, (
        f"Expected per-page extraction to yield >=2 documents, got {len(docs)}"
    )
    print("\nPer-page extractor OK.")


if __name__ == "__main__":
    main()
