"""Authentication gate.

Protects every intent that needs the customer's own data or writes to
their accounts. Two modes:

- "check-only" path (used by banking/loan/cheque/appointment nodes):
  if the session isn't authenticated, interrupt with a safe payload
  and wait for Streamlit's existing OTP flow to resume us.
- After an interrupt, re-validate authentication AND account ownership
  against the live server-side session store — **never** trust the
  resume payload on its own.

No credentials ever enter graph state. The resume payload may contain
``customer_id``, ``selected_account_number``, ``account_type``,
``customer_accounts`` — all of which the graph re-verifies.
"""

from __future__ import annotations

from langgraph.types import interrupt

from app.services.auth_service import (
    is_customer_account_accessible,
    is_customer_session_authenticated,
)


# Intents that require auth before executing.
PROTECTED_INTENTS = {
    "banking_tool",
    "cheque_book",
    "appointment",
}


def _needs_auth_for_intent(intent: str) -> bool:
    return intent in PROTECTED_INTENTS


def _is_fully_authenticated(state: dict) -> bool:
    """True iff the server-side session store confirms the claimed identity."""
    session_id = state.get("session_id") or ""
    customer_id = state.get("customer_id") or ""
    account_number = state.get("selected_account_number") or ""
    if not (session_id and customer_id and account_number):
        return False
    try:
        if not is_customer_session_authenticated(session_id, customer_id):
            return False
        if not is_customer_account_accessible(session_id, account_number):
            return False
    except Exception as exc:  # noqa: BLE001
        print(f"[auth_gate] verification call raised: {exc}")
        return False
    return True


def node_auth_gate(state: dict) -> dict:
    """Pass through if authenticated; otherwise interrupt for login."""
    intent = state.get("intent") or ""
    if not _needs_auth_for_intent(intent):
        return {}

    if _is_fully_authenticated(state):
        return {"authentication_status": "authenticated"}

    # Build a credential-free interrupt payload. The Streamlit side
    # already knows how to run the OTP + account-select flow and will
    # resume us with a safe outcome.
    ops = state.get("pending_operations") or []
    idx = int(state.get("current_operation_index") or 0)
    op_preview = {}
    if 0 <= idx < len(ops):
        op_preview = {
            "intent": ops[idx].get("intent"),
            "question_slice": ops[idx].get("question_slice"),
        }

    # `interrupt()` pauses here. When Streamlit calls
    # runner.resume(..., auth_payload=...), the graph re-invokes with
    # Command(update={...safe_fields...}, resume={...}) and this node
    # runs again. Below is what runs after resume.
    resume_value = interrupt({
        "kind": "login_required",
        "operation_preview": op_preview,
        "message": (
            "To continue I need to verify your identity. "
            "Please enter your registered mobile number and OTP."
        ),
    })

    # Re-enter: resume_value is the dict Streamlit passed in
    # Command(resume=...). Independent of its contents we RE-CHECK the
    # server-side session store before declaring authenticated.
    print(f"[auth_gate] resumed with keys={sorted((resume_value or {}).keys())}")
    if _is_fully_authenticated(state):
        return {"authentication_status": "authenticated"}

    # If the recheck fails, surface a specific error. The response node
    # writes this out and the turn ends. The user can retry the request.
    return {
        "authentication_status": "anonymous",
        "final_answer": (
            "Your login could not be verified. Please try the request "
            "again after signing in."
        ),
    }


__all__ = ["node_auth_gate", "PROTECTED_INTENTS"]
