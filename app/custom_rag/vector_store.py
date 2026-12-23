"""FAISS-backed vector store with a JSONL metadata sidecar.

Lives in `./custom_vector_db/` so it is fully isolated from the LangChain
Chroma store under `./chroma_db/`.

Index type: IndexFlatIP on L2-normalized vectors → dot product == cosine.
Flat is fine for the small-doc scale this app handles; swap to IVF/HNSW later
if the collection grows.
"""

import json
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from app.custom_rag.embeddings import embed_query, embed_texts, embedding_dim
from app.custom_rag.ingestion.base import Document


# One level above /app/ → project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VECTOR_DIR = PROJECT_ROOT / "custom_vector_db"
INDEX_PATH = VECTOR_DIR / "index.faiss"
META_PATH = VECTOR_DIR / "metadata.jsonl"


_store_lock = Lock()
_store: "FaissStore | None" = None


class FaissStore:
    """Thin wrapper around a flat FAISS index plus a parallel metadata list."""

    def __init__(self):
        import faiss  # lazy, keeps import cost off module load

        self._faiss = faiss
        VECTOR_DIR.mkdir(parents=True, exist_ok=True)
        self.dim = embedding_dim()
        self.index = None
        self.records: list[dict[str, Any]] = []
        self._load()

    # ---------------- persistence ----------------

    def _load(self):
        if INDEX_PATH.exists() and META_PATH.exists():
            self.index = self._faiss.read_index(str(INDEX_PATH))
            with META_PATH.open("r", encoding="utf-8") as fh:
                self.records = [json.loads(line) for line in fh if line.strip()]
            # Guard against a mismatch (e.g. partial write).
            if self.index.ntotal != len(self.records):
                self._reset()
        else:
            self._reset()

    def _reset(self):
        self.index = self._faiss.IndexFlatIP(self.dim)
        self.records = []

    def _save(self):
        self._faiss.write_index(self.index, str(INDEX_PATH))
        with META_PATH.open("w", encoding="utf-8") as fh:
            for record in self.records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------------- writes ----------------

    def add(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        vectors = np.array(
            embed_texts([d.page_content for d in documents]),
            dtype="float32",
        )
        self.index.add(vectors)
        for doc in documents:
            self.records.append(
                {"page_content": doc.page_content, "metadata": doc.metadata}
            )
        self._save()
        return len(documents)

    def delete_by_source(self, source: str) -> int:
        """Rebuild the index without entries whose metadata.source matches."""
        keep_idx = [
            i for i, r in enumerate(self.records)
            if r["metadata"].get("source") != source
        ]
        removed = len(self.records) - len(keep_idx)
        if removed == 0:
            return 0

        if not keep_idx:
            self._reset()
            self._save()
            return removed

        kept_vectors = np.vstack(
            [self.index.reconstruct(i).reshape(1, -1) for i in keep_idx]
        ).astype("float32")
        kept_records = [self.records[i] for i in keep_idx]

        self.index = self._faiss.IndexFlatIP(self.dim)
        self.index.add(kept_vectors)
        self.records = kept_records
        self._save()
        return removed

    def replace_by_source(self, documents: list[Document], source: str) -> int:
        self.delete_by_source(source)
        return self.add(documents)

    # ---------------- reads ----------------

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        if self.index.ntotal == 0:
            return []
        qv = np.array([embed_query(query)], dtype="float32")
        scores, indices = self.index.search(qv, min(k, self.index.ntotal))
        results: list[tuple[Document, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            r = self.records[idx]
            results.append(
                (
                    Document(page_content=r["page_content"], metadata=dict(r["metadata"])),
                    float(score),
                )
            )
        return results

    def search_with_vectors(
        self, query: str, k: int
    ) -> list[tuple[Document, float, np.ndarray]]:
        """Return (doc, sim_to_query, vector) tuples — vector is needed for MMR."""
        if self.index.ntotal == 0:
            return []
        qv = np.array([embed_query(query)], dtype="float32")
        scores, indices = self.index.search(qv, min(k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            r = self.records[idx]
            vec = self.index.reconstruct(int(idx))
            results.append(
                (
                    Document(page_content=r["page_content"], metadata=dict(r["metadata"])),
                    float(score),
                    vec,
                )
            )
        return results

    # ---------------- introspection ----------------

    def count(self) -> int:
        return len(self.records)

    def sources(self) -> list[str]:
        seen: list[str] = []
        for r in self.records:
            src = r["metadata"].get("source")
            if src and src not in seen:
                seen.append(src)
        return seen


def get_store() -> FaissStore:
    """Process-wide singleton. Lazy so FAISS only loads when needed."""
    global _store
    with _store_lock:
        if _store is None:
            _store = FaissStore()
        return _store
