"""Advance to the next operation (or finish the turn).

Increments ``current_operation_index``. The edge function
``decide_after_advance`` in ``edges.py`` then routes to ``dispatch``
if more operations remain, else to ``response``.

Accumulates this operation's ``final_answer`` into ``tool_results`` so
the response node can stitch multiple operations' answers into one
final message.
"""

from __future__ import annotations


def node_advance(state: dict) -> dict:
    idx = int(state.get("current_operation_index") or 0)
    ops = state.get("pending_operations") or []

    # Capture this op's output for the response joiner.
    current_answer = state.get("final_answer") or ""
    results = list(state.get("tool_results") or [])
    if current_answer.strip():
        op = ops[idx] if idx < len(ops) else {}
        results.append({
            "index": idx,
            "intent": state.get("intent"),
            "tool_name": state.get("tool_name"),
            "question_slice": (op or {}).get("question_slice"),
            "answer": current_answer,
        })

    return {
        "current_operation_index": idx + 1,
        "tool_results": results,
        # Clear per-op scratchpad; next dispatch re-populates from the
        # next pending operation.
        "final_answer": "",
        "retry_count": 0,
        "retrieved_documents": [],
        "relevant_documents": [],
    }


__all__ = ["node_advance"]
