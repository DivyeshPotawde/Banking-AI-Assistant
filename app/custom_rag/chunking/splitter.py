"""Dispatcher — pick a strategy by name.

Strategy names match the LangChain-side keys so the UI toggle is symmetric:
    recursive | structure | semantic | length
"""

from app.custom_rag.chunking.length import length_split
from app.custom_rag.chunking.recursive import recursive_split
from app.custom_rag.chunking.semantic import semantic_split
from app.custom_rag.chunking.structure import structure_split


STRATEGIES = {
    "recursive": recursive_split,
    "structure": structure_split,
    "semantic": semantic_split,
    "length": length_split,
}


def split_documents(
    documents,
    strategy: str = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Options: {list(STRATEGIES)}")

    return STRATEGIES[strategy](
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
