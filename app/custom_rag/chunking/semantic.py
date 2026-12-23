"""Semantic splitter — embeds consecutive sentences, breaks at low-similarity gaps.

Algorithm:
1. Split document into sentences (naive regex, plus newline respect).
2. Embed each sentence with MiniLM (same model the rest of the pipeline uses).
3. Compute cosine distance between every adjacent pair.
4. Pick breakpoints where distance > the N-th percentile (default 90).
5. Group sentences between breakpoints into chunks.
6. Size-cap with recursive_split.

This is a from-scratch cousin of langchain-experimental's SemanticChunker.
"""

import re

import numpy as np

from app.custom_rag.chunking.recursive import recursive_split
from app.custom_rag.ingestion.base import Document


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|(?<=\n)")


def semantic_split(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    breakpoint_percentile: float = 90.0,
) -> list[Document]:
    # Lazy import so the module is importable even if embeddings aren't loaded yet.
    from app.custom_rag.embeddings import embed_texts

    semantic_docs: list[Document] = []

    for doc in documents:
        text = (doc.page_content or "").strip()
        if not text:
            continue

        sentences = _split_sentences(text)
        if len(sentences) < 2:
            semantic_docs.append(doc)
            continue

        vectors = np.array(embed_texts(sentences), dtype="float32")

        # Vectors are already L2-normalized, so dot product == cosine similarity.
        distances = [
            1.0 - float(np.dot(vectors[i], vectors[i + 1]))
            for i in range(len(sentences) - 1)
        ]
        if not distances:
            semantic_docs.append(doc)
            continue

        threshold = float(np.percentile(distances, breakpoint_percentile))
        breakpoints = [i for i, d in enumerate(distances) if d > threshold]

        groups: list[list[str]] = []
        start = 0
        for bp in breakpoints:
            groups.append(sentences[start : bp + 1])
            start = bp + 1
        if start < len(sentences):
            groups.append(sentences[start:])

        for group in groups:
            body = " ".join(group).strip()
            if body:
                semantic_docs.append(
                    Document(page_content=body, metadata={**doc.metadata})
                )

    # Size-cap any groups that came out huge.
    return recursive_split(semantic_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s and s.strip()]
