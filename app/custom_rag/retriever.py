"""Custom retriever — similarity, MMR, threshold strategies.

Not a LangChain BaseRetriever. A plain class the pipeline instantiates
per request. Reads from `app.custom_rag.vector_store.FaissStore`.
"""

from dataclasses import dataclass

import numpy as np

from app.custom_rag.embeddings import embed_query
from app.custom_rag.ingestion.base import Document
from app.custom_rag.vector_store import get_store


@dataclass
class CustomRetriever:
    strategy: str = "similarity"      # "similarity" | "mmr"
    k: int = 5                        # final number of docs returned
    score_threshold: float = 0.2      # min cosine similarity to keep
    fetch_k: int = 20                 # MMR candidate pool size
    lambda_mult: float = 0.5          # MMR relevance vs diversity weight

    def retrieve(self, query: str) -> list[Document]:
        if self.strategy == "mmr":
            return self._mmr(query)
        return self._similarity(query)

    # ---------- plain similarity + threshold ----------

    def _similarity(self, query: str) -> list[Document]:
        hits = get_store().search(query, k=self.k)
        kept: list[Document] = []
        for doc, score in hits:
            if score >= self.score_threshold:
                doc.metadata["relevance_score"] = round(score, 3)
                kept.append(doc)
        return kept

    # ---------- maximal marginal relevance ----------

    def _mmr(self, query: str) -> list[Document]:
        """
        Greedy MMR:
            mmr(d) = λ · sim(q, d) − (1 − λ) · max_{s ∈ selected} sim(d, s)
        """
        candidates = get_store().search_with_vectors(query, k=self.fetch_k)
        if not candidates:
            return []

        # Filter weak candidates upfront.
        candidates = [
            (doc, sim, vec)
            for (doc, sim, vec) in candidates
            if sim >= self.score_threshold
        ]
        if not candidates:
            return []

        selected: list[Document] = []
        selected_vecs: list[np.ndarray] = []
        remaining = list(candidates)

        while remaining and len(selected) < self.k:
            best_idx = -1
            best_score = -1e9

            for i, (_, sim_to_q, vec) in enumerate(remaining):
                if not selected_vecs:
                    diversity_penalty = 0.0
                else:
                    diversity_penalty = max(
                        float(np.dot(vec, sv)) for sv in selected_vecs
                    )
                score = (
                    self.lambda_mult * sim_to_q
                    - (1.0 - self.lambda_mult) * diversity_penalty
                )
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx < 0:
                break

            doc, sim_to_q, vec = remaining.pop(best_idx)
            doc.metadata["relevance_score"] = round(sim_to_q, 3)
            doc.metadata["mmr_score"] = round(best_score, 3)
            selected.append(doc)
            selected_vecs.append(vec)

        return selected
