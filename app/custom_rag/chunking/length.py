"""Length-based splitter — fixed window with overlap, word-aware boundaries."""

from app.custom_rag.ingestion.base import Document


def length_split(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    chunks: list[Document] = []
    step = max(1, chunk_size - chunk_overlap)

    for doc in documents:
        text = doc.page_content or ""
        if not text.strip():
            continue

        for start in range(0, len(text), step):
            raw = text[start : start + chunk_size]
            # Snap to a word boundary near the end to avoid mid-word cuts.
            cleaned = _trim_to_word(raw)
            if cleaned.strip():
                chunks.append(
                    Document(
                        page_content=cleaned,
                        metadata={**doc.metadata},
                    )
                )
            if start + chunk_size >= len(text):
                break
    return chunks


def _trim_to_word(text: str) -> str:
    if not text or text[-1].isspace() or text[-1] in ".!?,;:":
        return text.rstrip()
    last_space = text.rfind(" ")
    if last_space == -1 or last_space < len(text) // 2:
        # No space in sensible range — keep as is.
        return text.rstrip()
    return text[:last_space].rstrip()
