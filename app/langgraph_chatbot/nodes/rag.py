"""RAG retrieval node — one dual-store fetch per call.

Increments ``retry_count`` so the grader edge can enforce the
"max 2 attempts" cap (Phase-1 contract).
"""

from __future__ import annotations

from app.langgraph_chatbot.config import MERGE_K, PER_STORE_K
from app.langgraph_chatbot.utils.retrieval_adapter import retrieve


def node_rag(state: dict) -> dict:
    question = state.get("current_question") or state.get("original_question") or ""
    retry = int(state.get("retry_count") or 0)

    hits = retrieve(question, k=MERGE_K, per_store_k=PER_STORE_K)

    return {
        "retrieved_documents": hits,
        "retry_count": retry + 1,
        # Clear relevant_documents from any prior attempt so the grader
        # starts fresh.
        "relevant_documents": [],
    }


__all__ = ["node_rag"]
