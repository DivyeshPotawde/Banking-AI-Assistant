"""Response node — stitches multi-op answers into one message.

Does NOT write to Mongo. The Streamlit layer owns persistence (same as
the LangChain and Custom-RAG pipelines today), so Chat History shows
every intermediate interrupt prompt + reply in the right order. The
response node only prepares the final assistant string and appends the
AIMessage to the in-graph ``messages`` channel so future turns can see
it via the checkpointer.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage


def _join_answers(state: dict) -> str:
    results = state.get("tool_results") or []
    final = (state.get("final_answer") or "").strip()

    pieces: list[str] = []
    for r in results:
        ans = (r.get("answer") or "").strip()
        if ans and ans not in pieces:
            pieces.append(ans)
    if final and (not pieces or pieces[-1] != final):
        pieces.append(final)

    if not pieces:
        return (
            "I couldn't produce an answer for that. Please try rephrasing."
        )
    if len(pieces) == 1:
        return pieces[0]
    return "\n\n---\n\n".join(pieces)


def node_response(state: dict) -> dict:
    assistant_text = _join_answers(state)
    return {
        "final_answer": assistant_text,
        "messages": [AIMessage(content=assistant_text)],
    }


__all__ = ["node_response"]
