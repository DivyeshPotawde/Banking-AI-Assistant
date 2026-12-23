import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.custom_rag.ingestion.file_loader import load_file

pdf = Path(__file__).resolve().parent.parent / "storage" / "uploads_custom" / "_probe_four_pages.pdf"
print(f"Loading: {pdf}")
docs = load_file(str(pdf))
print(f"Docs returned: {len(docs)}")
for d in docs:
    print(f"  page={d.metadata.get('page')}  "
          f"type={d.metadata.get('type')}  "
          f"len={len(d.page_content)}  "
          f"snip={d.page_content[:70]!r}")
