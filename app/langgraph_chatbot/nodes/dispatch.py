"""Multi-intent dispatch node.

Reads the current operation from ``pending_operations`` and projects
its fields onto the top-level state keys that the intent-specific nodes
read (``intent``, ``tool_name``, ``tool_arguments``, ``current_question``).

Pure Python — no LLM call, no I/O. Resets per-operation retry counters
so each operation gets its own max-2 RAG attempts.
"""

from __future__ import annotations


def node_dispatch(state: dict) -> dict:
    ops = state.get("pending_operations") or []
    idx = int(state.get("current_operation_index") or 0)

    if idx >= len(ops):
        # Nothing to dispatch — route evaluation handles the else-branch.
        return {"intent": "fallback"}

    op = ops[idx] or {}
    slice_q = (op.get("question_slice") or "").strip()
    current_question = slice_q or state.get("original_question") or ""

    return {
        "intent": op.get("intent") or "fallback",
        "tool_name": op.get("tool") or "",
        "tool_arguments": op.get("arguments") or {},
        "current_question": current_question,
        # per-op state reset
        "retry_count": 0,
        "retrieved_documents": [],
        "relevant_documents": [],
    }


__all__ = ["node_dispatch"]
