"""Structure-aware splitter — slices on markdown headings, then size-caps.

Headings matched: `#`, `##`, `###`, up to `######`. Each section keeps its
heading path in metadata so retrieval can show it. Size cap uses our
`recursive_split`.
"""

import re

from app.custom_rag.chunking.recursive import recursive_split
from app.custom_rag.ingestion.base import Document


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def structure_split(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    sections: list[Document] = []
    for doc in documents:
        text = doc.page_content or ""
        for heading_path, body in _iter_sections(text):
            if not body.strip():
                continue
            md = {**doc.metadata}
            if heading_path:
                md["section"] = " > ".join(heading_path)
            sections.append(Document(page_content=body, metadata=md))
    # Size-cap large sections.
    return recursive_split(sections, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _iter_sections(text: str):
    """Yield (heading_path_tuple, section_text_with_heading)."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        yield (), text
        return

    # Text before first heading.
    first = matches[0].start()
    if first > 0:
        preamble = text[:first].strip()
        if preamble:
            yield (), preamble

    heading_stack: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = m.group(2).strip()

        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))

        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        heading_path = tuple(t for _, t in heading_stack)
        full_section = f"{m.group(0)}\n{body}" if body else m.group(0)
        yield heading_path, full_section
