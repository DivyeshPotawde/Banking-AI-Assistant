"""Recursive character splitter — no LangChain.

Same shape as LangChain's RecursiveCharacterTextSplitter:
walks a list of separators from coarsest to finest, recursing into
pieces that are still too big, then merges atoms back with overlap.
"""

from app.custom_rag.ingestion.base import Document


DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def recursive_split(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: list[str] | None = None,
) -> list[Document]:
    seps = separators if separators is not None else DEFAULT_SEPARATORS
    chunks: list[Document] = []
    for doc in documents:
        text = doc.page_content or ""
        if not text.strip():
            continue
        atoms = _atomize(text, seps, chunk_size)
        merged = _merge(atoms, chunk_size, chunk_overlap)
        for piece in merged:
            if piece.strip():
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={**doc.metadata},
                    )
                )
    return chunks


def _atomize(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Split text into atoms each <= chunk_size, trying separators in order."""
    if len(text) <= chunk_size:
        return [text]

    for i, sep in enumerate(separators):
        if sep == "":
            return [text[j : j + chunk_size] for j in range(0, len(text), chunk_size)]
        if sep in text:
            parts = text.split(sep)
            atoms: list[str] = []
            for idx, part in enumerate(parts):
                piece = part + (sep if idx < len(parts) - 1 else "")
                if len(piece) <= chunk_size:
                    atoms.append(piece)
                else:
                    atoms.extend(_atomize(piece, separators[i + 1 :], chunk_size))
            return atoms

    # No separator found (fallback never reached because "" is last).
    return [text[j : j + chunk_size] for j in range(0, len(text), chunk_size)]


def _merge(atoms: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Greedy pack atoms up to chunk_size, keeping chunk_overlap chars of tail."""
    chunks: list[str] = []
    current = ""
    for atom in atoms:
        if not atom:
            continue
        if len(current) + len(atom) <= chunk_size:
            current += atom
            continue

        if current:
            chunks.append(current)

        if chunk_overlap > 0 and current:
            tail = current[-chunk_overlap:]
            candidate = tail + atom
        else:
            candidate = atom

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            # Atom alone is oversized; hard-slice it.
            step = max(1, chunk_size - chunk_overlap)
            for k in range(0, len(candidate), step):
                piece = candidate[k : k + chunk_size]
                if piece:
                    chunks.append(piece)
            current = ""

    if current:
        chunks.append(current)
    return chunks
