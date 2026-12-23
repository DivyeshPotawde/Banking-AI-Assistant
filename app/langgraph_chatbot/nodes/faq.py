"""FAQ node — thin wrapper around the existing Custom-RAG FAQ tool.

Zero business-logic duplication: we delegate straight to
``app.custom_rag.tools.faq.answer_faq``, passing the trimmed history in
the exact shape it already expects. We separately surface Groq's
daily-token-limit errors as actionable messages so the user sees
"you've hit the daily quota" instead of a generic "service unavailable".
"""

from __future__ import annotations

from app.custom_rag.llm_client import GroqDailyLimitError
from app.custom_rag.tools.faq import answer_faq
from app.langgraph_chatbot.utils.history import messages_to_history


_FALLBACK = (
    "The FAQ service didn't produce an answer this time. "
    "Please rephrase or try again."
)


def _format_rate_limit(exc: GroqDailyLimitError) -> str:
    """Pull the 'try again in X' phrase out of the Groq error, if any."""
    msg = str(exc)
    tail = ""
    lower = msg.lower()
    idx = lower.find("please try again in")
    if idx >= 0:
        # Usually ends on "." or at "need more tokens"; keep the human line.
        end_markers = [". Need more tokens", ". Please", ". ", "\n"]
        rest = msg[idx:]
        cut = len(rest)
        for marker in end_markers:
            j = rest.find(marker, 1)
            if j > 0:
                cut = min(cut, j)
        tail = f" ({rest[:cut]})"
    return (
        "The AI service has hit today's usage limit on this account"
        f"{tail}. Please retry after it resets, or upgrade the Groq tier."
    )


def node_faq(state: dict) -> dict:
    question = state.get("current_question") or state.get("original_question") or ""
    history = messages_to_history(state.get("messages"))
    try:
        answer = answer_faq(question, history)
    except GroqDailyLimitError as exc:
        print(f"[faq] Groq daily limit hit: {exc}")
        return {"final_answer": _format_rate_limit(exc)}
    except Exception as exc:  # noqa: BLE001
        print(f"[faq] delegate failed: {type(exc).__name__}: {exc}")
        return {"final_answer": _FALLBACK}

    if not (answer or "").strip():
        return {"final_answer": _FALLBACK}
    return {"final_answer": answer}


__all__ = ["node_faq"]
