"""Query-rewriter node.

Runs once between the first failed retrieval and the retry. Receives the
original question, the current question, the NAMES (not content) of
sources that failed to help, and the recent history.

On any failure, we copy ``original_question`` into ``current_question``
so the retry is at least a clean restart rather than a repeat of a bad
rewrite.
"""

from __future__ import annotations

from app.custom_rag.llm_client import chat_simple
from app.langgraph_chatbot.utils.history import format_history


_SYSTEM = (
    "You are a query rewriter for a banking RAG pipeline. The first "
    "retrieval pass returned chunks from the listed sources that the "
    "grader judged irrelevant. Produce ONE improved search query that "
    "is likely to find the answer in the indexed documents.\n\n"
    "RULES:\n"
    "- Preserve the user's actual intent.\n"
    "- Prefer specific noun phrases over vague ones ('home loan APR' "
    "beats 'rate on loans').\n"
    "- Drop stop-words that don't help retrieval.\n"
    "- If the user's question refers to a previous message in "
    "PREVIOUS CONVERSATION, incorporate that context inline.\n"
    "- Return ONLY the rewritten query. No prose, no commentary, no "
    "quotes."
)


def node_rewrite(state: dict) -> dict:
    original = state.get("original_question") or ""
    current = state.get("current_question") or original
    history_block = format_history(state.get("messages") or [])

    failed_sources = sorted({
        (hit.get("source") or "unknown")
        for hit in state.get("retrieved_documents") or []
    })
    failed_block = (
        "SOURCES CHECKED (grader said these didn't help):\n"
        + "\n".join(f"- {s}" for s in failed_sources)
        + "\n\n"
    ) if failed_sources else ""

    user_msg = (
        f"{history_block}{failed_block}"
        f"ORIGINAL QUESTION:\n{original}\n\n"
        f"CURRENT QUERY (that just missed):\n{current}\n\n"
        "Improved query:"
    )

    try:
        # Reasoning model: bigger budget so content isn't swallowed by
        # chain-of-thought when the rewrite requires any thought.
        rewritten = chat_simple(
            _SYSTEM, user_msg, temperature=0.0, max_tokens=400,
        )
        rewritten = (rewritten or "").strip().strip('"').strip("'")
        if not rewritten:
            raise ValueError("empty rewrite")
        print(f"[rewrite] {current!r} -> {rewritten!r}")
        return {
            "current_question": rewritten,
            "rewritten_question": rewritten,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"[rewrite] failed, resetting to original: {exc}")
        return {
            "current_question": original,
            "rewritten_question": original,
        }


__all__ = ["node_rewrite"]
