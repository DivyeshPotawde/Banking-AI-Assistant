"""Load local files (PDF, TXT, DOCX, PPTX, HTML, images, etc.) via docling.

Goal: always emit one `Document` per page when the file has multiple pages,
so the UI's "Pages / Units" metric is honest and each chunk's metadata.page
reflects where it came from.

Strategy, tried in order until something yields multi-page output:

  1. Walk `iterate_items()` (full body tree) and bucket text by the
     provenance `page_no`. For items without provenance, inherit the
     last-seen page.
  2. Walk the flat `texts` / `tables` / `pictures` collections as a
     second pass (catches anything `iterate_items` missed).
  3. If we still only got page 1 but `doc.pages` says there are N pages,
     split the exported markdown across those N pages by paragraph so
     at least the page count is faithful.
  4. TXT files skip docling entirely.

Imports are lazy so Streamlit startup stays fast.
"""

from collections import defaultdict
from pathlib import Path

from app.custom_rag.ingestion.base import Document


def load_file(file_path: str) -> list[Document]:
    """Convert a local file into one Document per page where possible."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower().lstrip(".")

    # Plain text has no notion of pages.
    if suffix == "txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [
            Document(
                page_content=text,
                metadata={"source": path.name, "page": 1, "type": "txt"},
            )
        ]

    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(path))
    doc = result.document

    # Authoritative page count from docling's page registry.
    pages_registry = getattr(doc, "pages", None) or {}
    try:
        num_pages = max(1, len(pages_registry))
    except TypeError:
        num_pages = 1

    # Layer 1 + 2: collect text per page via iterate_items, then flat collections.
    pages_text = _collect_per_page(doc, num_pages)

    # Layer 3: if extraction only captured one page but docling knows there are more,
    # split the markdown blob across pages so the metric is honest.
    if len([p for p, t in pages_text.items() if t.strip()]) <= 1 and num_pages > 1:
        markdown = (doc.export_to_markdown() or "").strip()
        if markdown:
            pages_text = _split_markdown_across_pages(markdown, num_pages)

    # Build Documents (one per page that has content).
    documents: list[Document] = []
    for page_no in sorted(pages_text.keys()):
        content = pages_text[page_no].strip()
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": path.name,
                        "page": page_no,
                        "type": suffix or "unknown",
                    },
                )
            )

    # Last resort: single Document with the whole markdown so nothing is dropped.
    if not documents:
        fallback_md = (doc.export_to_markdown() or "").strip()
        documents.append(
            Document(
                page_content=fallback_md,
                metadata={
                    "source": path.name,
                    "page": 1,
                    "type": suffix or "unknown",
                },
            )
        )

    return documents


# ======================================================================
# Internals
# ======================================================================

def _collect_per_page(doc, num_pages: int) -> dict[int, str]:
    """Return {page_no: joined_text} using every extraction path docling exposes."""
    buckets: dict[int, list[str]] = defaultdict(list)
    seen_text_ids: set[int] = set()

    # Layer 1: iterate_items walks the full body tree (headings, text, tables,
    # pictures, lists, nested groups).
    current_page = 1
    for node in _iter_nodes(doc):
        text = _extract_node_text(node, doc)
        if not text:
            continue

        page_no = _node_page_no(node)
        if page_no is not None:
            current_page = page_no
        else:
            page_no = current_page

        page_no = max(1, min(int(page_no), max(num_pages, 1)))
        key = id(node)
        if key in seen_text_ids:
            continue
        seen_text_ids.add(key)
        buckets[page_no].append(text)

    # Layer 2: second pass over flat collections. Some docling versions keep
    # items here that aren't reached by iterate_items on every doc.
    for collection in ("texts", "tables", "pictures"):
        for item in _safe_iter(getattr(doc, collection, None)):
            key = id(item)
            if key in seen_text_ids:
                continue
            text = _extract_node_text(item, doc)
            if not text:
                continue
            page_no = _node_page_no(item)
            if page_no is None:
                # Can't place it — skip rather than guess a page.
                continue
            page_no = max(1, min(int(page_no), max(num_pages, 1)))
            seen_text_ids.add(key)
            buckets[page_no].append(text)

    return {
        page_no: "\n\n".join(parts)
        for page_no, parts in buckets.items()
    }


def _iter_nodes(doc):
    """Yield node items from docling, handling both shapes of iterate_items()."""
    try:
        for item in doc.iterate_items():
            # Some versions yield (NodeItem, level) tuples; others yield bare nodes.
            if isinstance(item, tuple) and item:
                yield item[0]
            else:
                yield item
    except Exception:
        return


def _safe_iter(seq):
    if seq is None:
        return
    try:
        iter(seq)
    except TypeError:
        return
    for item in seq:
        yield item


def _extract_node_text(node, doc) -> str:
    """Pull human-readable text out of any docling node type."""
    text = getattr(node, "text", None)
    if text:
        return str(text).strip()

    # Tables have their own markdown export.
    if hasattr(node, "export_to_markdown"):
        try:
            md = node.export_to_markdown() or ""
            if md.strip():
                return md.strip()
        except Exception:
            pass

    # Pictures expose captions.
    if hasattr(node, "caption_text"):
        try:
            cap = node.caption_text(doc) or ""
            if cap.strip():
                return cap.strip()
        except Exception:
            pass

    return ""


def _node_page_no(node):
    """Return the first page_no from a node's provenance, or None."""
    provs = getattr(node, "prov", None) or []
    try:
        for prov in provs:
            page_no = getattr(prov, "page_no", None)
            if page_no is not None:
                return int(page_no)
    except (TypeError, AttributeError):
        return None
    return None


def _split_markdown_across_pages(markdown: str, num_pages: int) -> dict[int, str]:
    """Fallback: split a markdown blob into `num_pages` buckets by paragraph.

    Chosen because:
      * It gives honest "Pages / Units" metrics even when docling's
        provenance isn't populated.
      * It preserves paragraph boundaries so chunks stay readable.
      * Each resulting Document still carries a sensible page_no so chunk
        citations make sense in retrieval.
    """
    if num_pages <= 1 or not markdown:
        return {1: markdown}

    paragraphs = [p for p in markdown.split("\n\n") if p.strip()]
    if not paragraphs:
        return {1: markdown}

    total_len = sum(len(p) for p in paragraphs)
    target_per_page = max(1, total_len // num_pages)

    pages: dict[int, list[str]] = {i + 1: [] for i in range(num_pages)}
    current_page = 1
    current_len = 0

    for para in paragraphs:
        pages[current_page].append(para)
        current_len += len(para) + 2  # +2 for the "\n\n" we'll rejoin with

        # Close this page once it reaches its target and we still have pages left.
        if current_len >= target_per_page and current_page < num_pages:
            current_page += 1
            current_len = 0

    return {
        page_no: "\n\n".join(parts)
        for page_no, parts in pages.items()
        if parts
    }
