"""MiniLM embeddings via the `sentence-transformers` SDK directly.

No LangChain wrapper. Model is cached at module scope so it loads once per
Python process. Vectors are L2-normalized so cosine similarity == dot product,
which is what FAISS IndexFlatIP uses.
"""

from functools import lru_cache
from threading import Lock

import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_lock = Lock()


@lru_cache(maxsize=1)
def _load_model():
    # Lazy import so this file is cheap to import at startup.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def get_model():
    with _lock:
        return _load_model()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return normalized embeddings for a batch of texts."""
    if not texts:
        return []
    model = get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype="float32").tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def embedding_dim() -> int:
    model = get_model()
    # Newer sentence-transformers exposes `get_embedding_dimension`;
    # fall back to the legacy name for older installs.
    getter = getattr(model, "get_embedding_dimension", None) or \
        model.get_sentence_embedding_dimension
    return int(getter())
