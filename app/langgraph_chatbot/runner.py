"""Streamlit-facing facade for the LangGraph pipeline.

Two entrypoints:

- ``run_turn(session_id, question, ...)`` — start or continue a
  conversation. Returns ``{final_answer, interrupt, thread_id, ...}``.
- ``resume(session_id, auth_payload=None, approval=None, user_reply=None)``
  — resume a paused graph with a safe payload (no credentials). The
  graph re-validates everything before acting on it.

Both endpoints share the cached ``MongoDBSaver`` + compiled graph from
``checkpointer.get_compiled_graph``. No silent fallback to MemorySaver.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Command

from app.langgraph_chatbot.checkpointer import get_compiled_graph
from app.langgraph_chatbot.config import (
    PIPELINE_TAG,
    RECURSION_LIMIT,
    build_thread_id,
)


def _thread_config(session_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": build_thread_id(session_id)},
        "recursion_limit": RECURSION_LIMIT,
    }


def _extract_interrupt_payload(graph, thread_cfg) -> dict | None:
    """If the graph is currently paused on an interrupt, return its
    payload. Otherwise None."""
    try:
        snap = graph.get_state(thread_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[runner] get_state failed: {exc}")
        return None
    tasks_with_interrupts = [t for t in (snap.tasks or []) if t.interrupts]
    if not tasks_with_interrupts:
        return None
    try:
        return tasks_with_interrupts[0].interrupts[0].value
    except Exception as exc:  # noqa: BLE001
        print(f"[runner] interrupt payload extraction failed: {exc}")
        return None


def _result_from_state(graph, thread_cfg, session_id: str) -> dict[str, Any]:
    """Build the uniform runner return shape from the current state."""
    snap = graph.get_state(thread_cfg)
    values = snap.values or {}
    interrupt_payload = _extract_interrupt_payload(graph, thread_cfg)
    return {
        "final_answer": values.get("final_answer") if not interrupt_payload else None,
        "interrupt": interrupt_payload,
        "thread_id": build_thread_id(session_id),
        "pipeline": PIPELINE_TAG,
        "state": {
            "intent": values.get("intent"),
            "pending_operations": values.get("pending_operations"),
            "current_operation_index": values.get("current_operation_index"),
            "approval_status": values.get("approval_status"),
            "turn_id": values.get("turn_id"),
        },
    }


# ---------------------------------------------------------------------------
# Public entrypoints
# ---------------------------------------------------------------------------

def run_turn(
    session_id: str,
    question: str,
    *,
    customer_id: str | None = None,
    selected_account_number: str | None = None,
    account_type: str | None = None,
    customer_accounts: list[dict] | None = None,
) -> dict[str, Any]:
    """Run one user turn through the LangGraph pipeline.

    The auth-context arguments are optional — the graph re-verifies
    ownership internally via ``is_customer_account_accessible`` and
    never trusts them on faith.
    """
    if not session_id:
        raise ValueError("session_id is required")
    thread_cfg = _thread_config(session_id)
    graph = get_compiled_graph()

    # Fresh turn_id for this user turn — enables the response node's
    # idempotent save via the (turn_id, role) partial-unique index.
    turn_id = uuid.uuid4().hex

    initial_state: dict[str, Any] = {
        "original_question": question or "",
        "current_question": question or "",
        "session_id": session_id,
        "customer_id": customer_id or "",
        "selected_account_number": selected_account_number or "",
        "account_type": account_type or "",
        "customer_accounts": customer_accounts or [],
        "authentication_status": (
            "authenticated" if (customer_id and selected_account_number) else "anonymous"
        ),
        "turn_id": turn_id,
        "thread_id": build_thread_id(session_id),
        "pending_operations": [],
        "current_operation_index": 0,
        "tool_results": [],
        "retry_count": 0,
        # Per-turn reset. If a prior turn ended with a resolved
        # cheque-book / appointment pending_action still in state, we
        # must NOT let the new turn pick it up and reuse its op_id —
        # that would show the user the OLD request's success message
        # instead of placing a new one. Interrupt-driven resumes use
        # resume(...) not run_turn(...), so they take a different path.
        "pending_action": {},
        "approval_status": "",
        "final_answer": "",
    }

    try:
        graph.invoke(initial_state, config=thread_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[runner] invoke raised: {type(exc).__name__}: {exc}")
        raise

    return _result_from_state(graph, thread_cfg, session_id)


def resume(
    session_id: str,
    *,
    auth_payload: dict | None = None,
    approval: bool | None = None,
    user_reply: str | None = None,
) -> dict[str, Any]:
    """Resume a paused graph with a safe payload.

    Exactly one of ``auth_payload``, ``approval``, or ``user_reply``
    should be provided per call, matching the kind of interrupt the
    graph is currently paused on.
    """
    if not session_id:
        raise ValueError("session_id is required")
    thread_cfg = _thread_config(session_id)
    graph = get_compiled_graph()

    update_payload: dict[str, Any] = {}
    resume_value: dict[str, Any] = {}

    if auth_payload is not None:
        # Merge safe auth fields into state. Graph will re-verify.
        allowed = {
            "customer_id": auth_payload.get("customer_id"),
            "selected_account_number": auth_payload.get(
                "selected_account_number"
            ),
            "account_type": auth_payload.get("account_type"),
            "customer_accounts": auth_payload.get("customer_accounts") or [],
            "authentication_status": "awaiting_recheck",
        }
        update_payload.update({k: v for k, v in allowed.items() if v is not None})
        resume_value = {"source": "auth_complete"}

    elif approval is not None:
        resume_value = {"approved": bool(approval)}

    elif user_reply is not None:
        resume_value = {"user_reply": user_reply}

    else:
        raise ValueError(
            "Call resume() with one of: auth_payload, approval, user_reply"
        )

    try:
        if update_payload:
            graph.invoke(
                Command(update=update_payload, resume=resume_value),
                config=thread_cfg,
            )
        else:
            graph.invoke(
                Command(resume=resume_value),
                config=thread_cfg,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[runner] resume raised: {type(exc).__name__}: {exc}")
        raise

    return _result_from_state(graph, thread_cfg, session_id)


def get_pending_interrupt(session_id: str) -> dict | None:
    """Return the current interrupt payload for a session, or None."""
    thread_cfg = _thread_config(session_id)
    graph = get_compiled_graph()
    return _extract_interrupt_payload(graph, thread_cfg)


def clear_thread(session_id: str) -> None:
    """Wipe all checkpoints for a thread. Used on logout / new chat."""
    try:
        graph = get_compiled_graph()
        thread_cfg = _thread_config(session_id)
        # LangGraph MongoDBSaver exposes delete_thread
        from app.langgraph_chatbot.checkpointer import get_saver

        saver = get_saver()
        saver.delete_thread(build_thread_id(session_id))
        _ = graph  # quiet linter
        _ = thread_cfg
    except Exception as exc:  # noqa: BLE001
        print(f"[runner] clear_thread failed (non-fatal): {exc}")


__all__ = ["run_turn", "resume", "get_pending_interrupt", "clear_thread"]
