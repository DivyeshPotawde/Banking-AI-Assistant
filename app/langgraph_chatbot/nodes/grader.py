"""Document relevance grader.

Decides which retrieved chunks are actually on-topic for the question.
Uses LangChain-Groq structured output to return a list of indices — not
a free-form explanation — so parsing is robust.

Conservative on LLM failure: marks ALL retrieved docs as relevant. This
avoids losing legit evidence just because the grader call errored. The
downstream generator still cites only sources it uses.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from app.langgraph_chatbot.config import GROQ_API_KEY, LANGGRAPH_MODEL
from app.langgraph_chatbot.utils.history import format_history


class _GradeSchema(BaseModel):
    relevant_ids: List[int] = Field(
        default_factory=list,
        description=(
            "0-based indices of chunks that are directly relevant to the "
            "user's question. Empty list means none are useful."
        ),
    )
    reasoning: str = Field(
        default="",
        description="One short sentence explaining the pick (for logs).",
    )


_SYSTEM = (
    "You are a strict relevance grader for a banking RAG pipeline. "
    "Given the user's question and a numbered list of retrieved text "
    "chunks, return the 0-based indices of the chunks that could be "
    "used to answer the question. Be conservative — exclude chunks that "
    "only tangentially mention the topic. Return an empty list if "
    "nothing is useful."
)


_cached_model = None


def _get_grader_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    from langchain_groq import ChatGroq

    llm = ChatGroq(
        model=LANGGRAPH_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.0,
    )
    _cached_model = llm.with_structured_output(_GradeSchema)
    return _cached_model


def _render_chunks(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks):
        src = c.get("source") or "unknown"
        page = c.get("page")
        content = (c.get("content") or "").strip().replace("\n", " ")
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(f"[{i}] source={src!s} page={page!s} :: {content}")
    return "\n".join(lines) or "(no chunks)"


def node_grader(state: dict) -> dict:
    retrieved = list(state.get("retrieved_documents") or [])
    if not retrieved:
        return {"relevant_documents": []}

    question = state.get("current_question") or state.get("original_question") or ""
    history_block = format_history(state.get("messages") or [])

    user_msg = (
        f"{history_block}QUESTION:\n{question}\n\n"
        f"RETRIEVED CHUNKS:\n{_render_chunks(retrieved)}\n\n"
        "Return the indices of chunks that are directly relevant."
    )

    try:
        model = _get_grader_model()
        parsed: _GradeSchema = model.invoke([
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_msg},
        ])
        ids = [i for i in (parsed.relevant_ids or []) if 0 <= i < len(retrieved)]
        relevant = [retrieved[i] for i in ids]
        print(f"[grader] relevant={len(relevant)}/{len(retrieved)} reason={parsed.reasoning!r}")
        return {"relevant_documents": relevant}
    except Exception as exc:  # noqa: BLE001
        print(f"[grader] LLM failed, passing all through: {type(exc).__name__}: {exc}")
        return {"relevant_documents": retrieved}


__all__ = ["node_grader"]
