"""Shared message/history formatting helpers.

Keeps the "last 6 turns, each content truncated to 600 chars" convention
consistent across every LLM-powered node so tone and context are stable
across greeting, FAQ, RAG, grader, rewriter, and generators.
"""

from __future__ import annotations

from typing import Any


def messages_to_history(messages: list[Any] | None) -> list[dict]:
    """Normalise a list of LangChain BaseMessage objects (or dicts) into
    the simple ``[{"role", "content"}]`` shape the existing Custom-RAG
    helpers already expect."""
    if not messages:
        return []
    out: list[dict] = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role")
            content = m.get("content")
        else:
            # LangChain BaseMessage objects
            role = getattr(m, "type", None)
            if role == "human":
                role = "user"
            elif role == "ai":
                role = "assistant"
            content = getattr(m, "content", None)
        if role in ("user", "assistant") and (content or "").strip():
            out.append({"role": role, "content": content})
    return out


def format_history(messages: list[Any] | None) -> str:
    """Render the tail of a message list as plain text for prompt injection.

    Matches the existing ``_format_history`` convention in
    ``app.custom_rag.rag_pipeline`` and ``app.custom_rag.tools.faq``.
    Returns '' when nothing is useful.
    """
    history = messages_to_history(messages)
    tail = history[-6:]
    if not tail:
        return ""
    rendered = "\n".join(
        f"{m['role']}: {str(m.get('content', ''))[:600]}" for m in tail
    )
    return f"PREVIOUS CONVERSATION:\n{rendered}\n\n"


__all__ = ["format_history", "messages_to_history"]
