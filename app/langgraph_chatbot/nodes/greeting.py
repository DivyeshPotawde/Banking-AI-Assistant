"""Small-talk / greeting node.

Mirrors the existing ``_smalltalk`` helper in ``app.custom_rag.rag_pipeline``
so the voice is consistent across the three pipelines. Reuses the already-
cached Groq client via ``chat_simple``.

Budget note: the underlying model is a reasoning model, so even a short
greeting response may consume ~200-400 tokens of internal reasoning
before emitting a one-liner. Keep ``max_tokens`` well above the length
of the expected answer alone.
"""

from __future__ import annotations

from app.custom_rag.llm_client import GroqDailyLimitError, chat_simple
from app.langgraph_chatbot.utils.history import format_history


_SYSTEM = (
    "You are the Bank of America banking assistant. Respond to greetings "
    "and small talk briefly and warmly. Do not provide any account "
    "details or make up banking information. If PREVIOUS CONVERSATION "
    "is supplied, acknowledge any ongoing topic naturally."
)

_FALLBACK = "Hi, I am Bank of America GenAI chatbot. How can I help you?"


def node_greeting(state: dict) -> dict:
    question = state.get("current_question") or state.get("original_question") or ""
    history = state.get("messages") or []
    history_block = format_history(history)
    user_msg = (
        f"{history_block}Current message:\n{question}"
        if history_block else question
    )
    try:
        answer = chat_simple(
            _SYSTEM, user_msg, temperature=0.5, max_tokens=512,
        )
    except GroqDailyLimitError as exc:
        print(f"[greeting] Groq daily limit hit: {exc}")
        return {"final_answer": _FALLBACK}
    except Exception as exc:  # noqa: BLE001
        print(f"[greeting] LLM failed: {type(exc).__name__}: {exc}")
        answer = ""
    if not (answer or "").strip():
        answer = _FALLBACK
    return {"final_answer": answer}


__all__ = ["node_greeting"]
