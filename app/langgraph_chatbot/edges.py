"""Conditional-edge decision functions.

Each decider is a pure function from state to a next-node name (or END).
Kept in one module so the whole decision surface is readable at a glance.
"""

from __future__ import annotations

from langgraph.graph import END

from app.langgraph_chatbot.config import RAG_MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# After dispatch → to the intent's node
# ---------------------------------------------------------------------------

_INTENT_ROUTE = {
    "greeting":     "greeting",
    "faq":          "faq",
    "rag":          "rag",
    "web_search":   "rag",             # web_search is a RAG-fallback step,
                                       # not a direct intent — route to rag
                                       # first so the normal loop runs.
    "banking_tool": "auth_gate",
    "loan":         "loan",
    "cheque_book":  "auth_gate",
    "appointment":  "auth_gate",
    "fallback":     "faq",             # safest terminal — FAQ accepts anything
}


def decide_after_dispatch(state: dict) -> str:
    intent = state.get("intent") or "fallback"
    return _INTENT_ROUTE.get(intent, "faq")


# ---------------------------------------------------------------------------
# After auth_gate → to the actual intent handler if authenticated,
# else to response so Streamlit reads the interrupt or the denial.
# ---------------------------------------------------------------------------

_POST_AUTH_ROUTE = {
    "banking_tool": "banking_tools",
    "cheque_book":  "cheque_init",
    "appointment":  "appointment_init",
}


def decide_after_auth_gate(state: dict) -> str:
    # If auth_gate set a final_answer (denial path after re-check fail),
    # skip the protected op entirely and move on.
    if (state.get("final_answer") or "").strip():
        return "advance"
    if (state.get("authentication_status") or "") != "authenticated":
        # interrupt() returned without authenticating — dead safe.
        return "advance"
    intent = state.get("intent") or "fallback"
    return _POST_AUTH_ROUTE.get(intent, "faq")


# ---------------------------------------------------------------------------
# After grader → relevant? retry? fallback to web?
# ---------------------------------------------------------------------------

def decide_after_grader(state: dict) -> str:
    relevant = state.get("relevant_documents") or []
    if relevant:
        return "rag_generate"

    retry_count = int(state.get("retry_count") or 0)
    if retry_count < RAG_MAX_ATTEMPTS:
        return "rewrite"
    # Used both retrieval attempts with no relevant docs — fall back
    # to the web for this operation.
    return "web_search"


# ---------------------------------------------------------------------------
# After the per-op leaf nodes → advance or straight to response
# ---------------------------------------------------------------------------

def decide_after_leaf(state: dict) -> str:
    """Route from every 'leaf' node (greeting, faq, loan, rag_generate*,
    banking_tools, cheque_execute, appointment_execute) to the advance
    pump.
    """
    return "advance"


def decide_after_advance(state: dict) -> str:
    idx = int(state.get("current_operation_index") or 0)
    ops = state.get("pending_operations") or []
    if idx < len(ops):
        return "dispatch"
    return "response"


# ---------------------------------------------------------------------------
# Appointment prepare is a fixed point: after each pass, either we keep
# interrupting (same node, next super-step) or hand off to execute.
# ---------------------------------------------------------------------------

def decide_after_appointment_step(state: dict) -> str:
    # If step set a final_answer (e.g. auth lapse), bail out.
    if (state.get("final_answer") or "").strip():
        return "advance"
    if (state.get("approval_status") or "") == "approved":
        return "appointment_execute"
    # Draft still incomplete: re-enter self on next super-step. The
    # interrupt inside the node has already paused the graph; when
    # resume fires we come right back here.
    return "appointment_step"


def decide_after_appointment_init(state: dict) -> str:
    """After init we always fall into the step loop, unless init set a
    final_answer (auth lapse)."""
    if (state.get("final_answer") or "").strip():
        return "advance"
    return "appointment_step"


# ---------------------------------------------------------------------------
# Cheque flow: init -> confirm -> execute
# ---------------------------------------------------------------------------

def decide_after_cheque_init(state: dict) -> str:
    if (state.get("final_answer") or "").strip():
        return "advance"
    return "cheque_confirm"


def decide_after_cheque_confirm(state: dict) -> str:
    if (state.get("final_answer") or "").strip():
        return "advance"
    return "cheque_execute"


# ---------------------------------------------------------------------------
# After the end of a turn's operations → terminate.
# ---------------------------------------------------------------------------

def decide_after_response(state: dict) -> str:
    return END


__all__ = [
    "decide_after_dispatch",
    "decide_after_auth_gate",
    "decide_after_grader",
    "decide_after_leaf",
    "decide_after_advance",
    "decide_after_appointment_init",
    "decide_after_appointment_step",
    "decide_after_cheque_init",
    "decide_after_cheque_confirm",
    "decide_after_response",
]
