"""Cheque-book HITL: init → confirm → execute.

Why three nodes instead of one with ``interrupt()``?

``interrupt()`` raises synchronously. A node's ``return`` value is what
the checkpointer persists, so anything computed-but-not-returned is
discarded when the node is restarted on resume. If we minted ``op_id``
in the same node that calls ``interrupt()``, resume would regenerate a
fresh ``op_id`` each time — breaking idempotency.

So:

- ``node_cheque_init`` mints ``op_id`` and writes ``pending_action`` to
  state, then returns. The checkpointer persists it. No interrupt here.
- ``node_cheque_confirm`` reads the persisted ``pending_action`` and
  ``interrupt()`` for the user's Yes/No. On resume, sets
  ``approval_status``.
- ``node_cheque_execute`` embeds the stable ``op_id`` in the insert via
  ``request_cheque_book(..., op_id=...)``. ``DuplicateKeyError`` means
  a prior worker already executed this op — we read the row back and
  return success.
"""

from __future__ import annotations

import re
import uuid

from langgraph.types import interrupt
from pymongo.errors import DuplicateKeyError

from app.database.mongodb import db
from app.services.auth_service import (
    is_customer_account_accessible,
    request_cheque_book,
)


def _parse_cheque_count(question: str) -> int:
    match = re.search(r"\b(\d{1,3})\s+cheques?\b", (question or "").lower())
    if match:
        n = int(match.group(1))
        if 1 <= n <= 100:
            return n
    return 25


def _format_success(created: dict, account_type: str) -> str:
    return (
        "Your cheque-book request has been placed successfully.\n\n"
        f"**Account Type:** {account_type}\n\n"
        f"**Cheque Quantity:** {created.get('cheque_count', 25)}\n\n"
        f"**Request ID:** `{created.get('request_id', 'Not available')}`\n\n"
        "You can use this ID to check the request status."
    )


def _format_cancelled() -> str:
    return (
        "Your cheque-book request has been cancelled. "
        "No request was created."
    )


# ---------------------------------------------------------------------------
# init  — mint op_id and persist pending_action
# ---------------------------------------------------------------------------

def node_cheque_init(state: dict) -> dict:
    """Build pending_action deterministically; no interrupt here.

    On replay: if pending_action already exists for this intent, we
    REUSE its op_id. Only mint a fresh one if there isn't one yet.
    """
    session_id = state.get("session_id") or ""
    account_number = state.get("selected_account_number") or ""
    account_type = state.get("account_type") or ""

    if not is_customer_account_accessible(session_id, account_number):
        return {
            "final_answer": (
                "Your session has expired. Please log in again before "
                "requesting a cheque book."
            )
        }

    pending = dict(state.get("pending_action") or {})
    if pending.get("kind") != "cheque_book_confirm" or not pending.get("op_id"):
        pending = {
            "kind": "cheque_book_confirm",
            "op_id": uuid.uuid4().hex,
            "account_number": account_number,
            "account_type": account_type,
            "cheque_count": _parse_cheque_count(
                state.get("original_question") or ""
            ),
        }
    return {"pending_action": pending}


# ---------------------------------------------------------------------------
# confirm — read persisted pending_action, interrupt, set approval
# ---------------------------------------------------------------------------

def node_cheque_confirm(state: dict) -> dict:
    pending = state.get("pending_action") or {}
    if pending.get("kind") != "cheque_book_confirm":
        return {
            "final_answer": (
                "I couldn't confirm the cheque-book request. "
                "Please try again."
            )
        }

    account_number = pending.get("account_number") or ""
    account_type = pending.get("account_type") or ""
    cheque_count = int(pending.get("cheque_count") or 25)
    op_id = pending.get("op_id") or ""

    resume_value = interrupt({
        "kind": "cheque_book_confirm",
        "account_number": account_number,
        "account_type": account_type,
        "cheque_count": cheque_count,
        "op_id": op_id,
        "message": (
            "I'll place a cheque-book request for your "
            f"**{account_type}** account (`{account_number}`), "
            f"quantity **{cheque_count}** cheques. "
            "Reply **Yes** to confirm or **No** to cancel."
        ),
    })

    approved = bool((resume_value or {}).get("approved"))
    return {"approval_status": "approved" if approved else "cancelled"}


# ---------------------------------------------------------------------------
# execute — atomic DB write keyed on op_id
# ---------------------------------------------------------------------------

def node_cheque_execute(state: dict) -> dict:
    status = state.get("approval_status") or "cancelled"
    pending = state.get("pending_action") or {}
    if status != "approved":
        return {"final_answer": _format_cancelled()}

    session_id = state.get("session_id") or ""
    account_number = pending.get("account_number") or ""
    if not is_customer_account_accessible(session_id, account_number):
        return {
            "final_answer": (
                "Your login session is no longer valid. "
                "Please verify again before placing the request."
            )
        }

    op_id = pending.get("op_id")
    cheque_count = int(pending.get("cheque_count") or 25)
    account_type = pending.get("account_type") or ""

    try:
        created = request_cheque_book(
            account_number, cheque_count, op_id=op_id
        )
    except DuplicateKeyError:
        existing = db["cheque_requests"].find_one(
            {"op_id": op_id}, {"_id": 0}
        )
        if existing:
            print(f"[cheque_execute] op_id={op_id} already processed; reusing")
            return {"final_answer": _format_success(existing, account_type)}
        return {
            "final_answer": (
                "I couldn't place your cheque-book request just now. "
                "Please try again."
            )
        }

    if not created:
        return {
            "final_answer": (
                "I couldn't place your cheque-book request just now. "
                "Please try again."
            )
        }
    return {"final_answer": _format_success(created, account_type)}


__all__ = [
    "node_cheque_init",
    "node_cheque_confirm",
    "node_cheque_execute",
]
