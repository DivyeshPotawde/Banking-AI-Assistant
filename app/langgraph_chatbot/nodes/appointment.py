"""Appointment HITL: init -> step (fixed point) -> execute.

Split rationale is the same as the cheque flow: ``interrupt()`` raises,
so ``op_id`` and the initial draft must be minted in a separate node
that returns cleanly, so the checkpointer persists them.

- ``node_appointment_init`` mints ``op_id`` and seeds the draft from
  the one-shot extractor on ``original_question``. Returns. No interrupt.
- ``node_appointment_step`` is a self-looping fixed point:
  * If draft is complete → set ``approval_status`` and exit to execute.
  * Otherwise interrupt for the next missing step. On resume, validate
    the user's reply via the existing ``validate_appointment_input``,
    update draft, return — the edge loops back to this same node.
- ``node_appointment_execute`` writes the appointment atomically via
  ``schedule_appointment(..., op_id=...)``.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import interrupt
from pymongo.errors import DuplicateKeyError

from app.database.mongodb import db
from app.services.appointment_flow import (
    STEP_FIELDS,
    extract_appointment_fields,
    first_missing_step,
    get_step_prompt,
    validate_appointment_input,
)
from app.services.auth_service import (
    is_customer_account_accessible,
    schedule_appointment,
)


def _format_known(draft: dict) -> str:
    parts = []
    if draft.get("branch_name"):
        parts.append(f"**Branch:** {draft['branch_name']}")
    if draft.get("appointment_date"):
        parts.append(
            f"**Date:** {draft['appointment_date'].strftime('%A, %d %b %Y')}"
        )
    if draft.get("purpose"):
        parts.append(f"**Purpose:** {draft['purpose']}")
    if draft.get("time"):
        parts.append(f"**Time:** {draft['time']}")
    if not parts:
        return ""
    return "Got it so far:\n\n" + "\n\n".join(parts) + "\n\n"


def _format_success(appointment: dict) -> str:
    date_str = appointment["appointment_date"].strftime("%A, %d %b %Y")
    return (
        "Your branch appointment has been scheduled successfully.\n\n"
        f"**Branch:** {appointment['branch_name']}\n\n"
        f"**Date:** {date_str}\n\n"
        f"**Time:** {appointment['appointment_time']}\n\n"
        f"**Purpose:** {appointment['purpose']}\n\n"
        f"**Appointment ID:** `{appointment['appointment_id']}`\n\n"
        "Please arrive 10 minutes early and bring a valid "
        "government-issued ID."
    )


def _format_cancelled() -> str:
    return (
        "Your appointment request has been cancelled. "
        "No appointment was created."
    )


def _draft_to_safe_dict(draft: dict) -> dict:
    """Serialisable copy (datetime -> isoformat) for the interrupt payload."""
    out: dict[str, Any] = {}
    for k, v in (draft or {}).items():
        if k == "appointment_date" and v is not None:
            try:
                out[k] = v.isoformat()
            except Exception:
                out[k] = str(v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# init — mint op_id + seed draft, no interrupt
# ---------------------------------------------------------------------------

def node_appointment_init(state: dict) -> dict:
    session_id = state.get("session_id") or ""
    account_number = state.get("selected_account_number") or ""

    if not is_customer_account_accessible(session_id, account_number):
        return {
            "final_answer": (
                "Your session has expired. Please log in again before "
                "scheduling an appointment."
            )
        }

    pending = dict(state.get("pending_action") or {})
    if pending.get("kind") == "appointment_step" and pending.get("op_id"):
        # Already initialised — defensive, no-op.
        return {}

    extracted = extract_appointment_fields(
        state.get("original_question") or ""
    )
    draft: dict[str, Any] = dict(extracted or {})

    pending = {
        "kind": "appointment_step",
        "op_id": uuid.uuid4().hex,
        "draft": draft,
    }
    return {"pending_action": pending}


# ---------------------------------------------------------------------------
# step — fixed point: interrupt for next missing field, consume reply
# ---------------------------------------------------------------------------

def node_appointment_step(state: dict) -> dict:
    """Advance the appointment draft by one step per super-step.

    - If draft is complete, set approval=approved and exit.
    - Otherwise interrupt() for the current missing step. On resume,
      consume ``user_reply``, validate via existing validators, update
      draft, return. Edge routes back to this same node so the next
      super-step evaluates the updated draft.
    """
    pending = dict(state.get("pending_action") or {})
    if pending.get("kind") != "appointment_step":
        return {
            "final_answer": (
                "I couldn't advance the appointment flow. "
                "Please try again."
            )
        }

    draft = dict(pending.get("draft") or {})

    missing = first_missing_step(draft)
    if missing is None:
        pending["draft"] = draft
        pending.pop("error", None)
        return {
            "pending_action": pending,
            "approval_status": "approved",
        }

    # Ask the user; prepend any prior validation error.
    error_prefix = pending.pop("error", None)
    step_prompt = get_step_prompt(missing)
    body = f"{error_prefix}\n\n{step_prompt}" if error_prefix else step_prompt
    prompt_text = f"{_format_known(draft)}{body}"

    reply = interrupt({
        "kind": "appointment_step",
        "step": missing,
        "prompt": prompt_text,
        "known_fields": _draft_to_safe_dict(draft),
        "op_id": pending["op_id"],
    })
    user_reply = ((reply or {}).get("user_reply") or "").strip()

    # Multi-field answers first (e.g. "mumbai tomorrow 10am for loan").
    if len(user_reply.split()) > 2:
        extra = extract_appointment_fields(user_reply)
        for key, val in (extra or {}).items():
            if not draft.get(key):
                draft[key] = val

    # If the current step's field is still unfilled, validate the reply
    # against it directly.
    current_field = STEP_FIELDS[missing]
    if not draft.get(current_field):
        result = validate_appointment_input(missing, user_reply)
        if result.get("valid"):
            draft[current_field] = result["value"]
        else:
            pending["draft"] = draft
            pending["error"] = result.get("error") or (
                "That input isn't valid for this step. Please try again."
            )
            return {"pending_action": pending}

    pending["draft"] = draft
    pending.pop("error", None)
    return {"pending_action": pending}


# ---------------------------------------------------------------------------
# execute — atomic DB write keyed on op_id
# ---------------------------------------------------------------------------

def node_appointment_execute(state: dict) -> dict:
    status = state.get("approval_status") or "cancelled"
    pending = state.get("pending_action") or {}
    if status != "approved":
        return {"final_answer": _format_cancelled()}

    draft = pending.get("draft") or {}
    session_id = state.get("session_id") or ""
    account_number = state.get("selected_account_number") or ""

    if not is_customer_account_accessible(session_id, account_number):
        return {
            "final_answer": (
                "Your login session is no longer valid. "
                "Please verify again before scheduling the appointment."
            )
        }

    for step_name, field_name in STEP_FIELDS.items():
        if not draft.get(field_name):
            return {
                "final_answer": (
                    "Some appointment details were missing. "
                    "Please start the booking again."
                )
            }

    op_id = pending.get("op_id")
    try:
        appointment = schedule_appointment(
            account_number,
            draft["branch_name"],
            draft["appointment_date"],
            draft["time"],
            draft["purpose"],
            op_id=op_id,
        )
    except DuplicateKeyError:
        existing = db["appointments"].find_one(
            {"op_id": op_id}, {"_id": 0}
        )
        if existing:
            print(f"[appointment_execute] op_id={op_id} already processed; reusing")
            return {"final_answer": _format_success(existing)}
        return {
            "final_answer": (
                "I couldn't schedule your appointment. "
                "Please try again in a few minutes."
            )
        }

    if not appointment:
        return {
            "final_answer": (
                "I couldn't schedule your appointment. "
                "Please try again in a few minutes."
            )
        }
    return {"final_answer": _format_success(appointment)}


__all__ = [
    "node_appointment_init",
    "node_appointment_step",
    "node_appointment_execute",
]
