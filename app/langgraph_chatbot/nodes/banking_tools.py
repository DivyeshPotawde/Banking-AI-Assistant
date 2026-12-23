"""Banking-tools node.

Dispatches to the existing Custom-RAG banking tool executor. Reuses:
  - ``app.custom_rag.tools.banking.execute_tool`` (output formatting +
    ownership check + per-tool dispatch).
  - ``app.services.auth_service.is_customer_account_accessible`` (re-run
    after resolving the right account).

Account-type resolution mirrors ``_resolve_target_account`` from
``app.custom_rag.rag_pipeline``: if the question mentions
"savings"/"current"/"salary", use that account; otherwise use the
currently selected one.
"""

from __future__ import annotations

import re

from app.custom_rag.tools.banking import execute_tool
from app.services.auth_service import is_customer_account_accessible


_ACCOUNT_NUM_RE = re.compile(r"\b\d{10,16}\b")
_ACCOUNT_TYPE_RE = re.compile(r"\b(savings|current|salary)\b", re.IGNORECASE)


def _resolve_target_account(
    question: str,
    default_account: str,
    customer_accounts: list[dict] | None,
) -> str:
    if not customer_accounts:
        return default_account
    match = _ACCOUNT_TYPE_RE.search(question or "")
    if not match:
        return default_account
    requested = match.group(1).lower()
    for acc in customer_accounts:
        if (acc.get("account_type") or "").lower() == requested:
            return acc["account_number"]
    return default_account


def _mentioned_account_numbers(text: str) -> list[str]:
    if not text:
        return []
    return _ACCOUNT_NUM_RE.findall(text)


def node_banking_tools(state: dict) -> dict:
    session_id = state.get("session_id") or ""
    selected_account = state.get("selected_account_number") or ""
    customer_accounts = state.get("customer_accounts") or []
    question = state.get("original_question") or state.get("current_question") or ""
    tool_name = state.get("tool_name") or "check_balance"
    tool_arguments = state.get("tool_arguments") or {}

    if not session_id or not selected_account:
        return {
            "final_answer": (
                "Please verify your mobile number and OTP first so I can "
                "access your account information."
            )
        }

    # Pick the right target account based on the question.
    target_account = _resolve_target_account(
        question, selected_account, customer_accounts
    )

    # Fresh ownership check against the server-side session store — even
    # though auth_gate already verified, a different account_type may
    # have resolved and we must re-verify THAT one.
    if not is_customer_account_accessible(session_id, target_account):
        return {
            "final_answer": (
                "Your session has expired or this account is not "
                "accessible. Please log in again."
            )
        }

    try:
        tool_output = execute_tool(
            tool_name, session_id, target_account, tool_arguments
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[banking_tools] execute_tool failed: {exc}")
        tool_output = (
            "I couldn't complete that request just now. Please try again."
        )

    own_numbers = {
        acc.get("account_number") for acc in customer_accounts
    }
    own_numbers.add(selected_account)
    foreign = [
        a for a in _mentioned_account_numbers(question)
        if a not in own_numbers
    ]
    if foreign:
        tool_output = (
            "Note: For your security I can only access accounts that "
            "belong to you. I cannot access account "
            f"{foreign[0]}.\n\n{tool_output}"
        )

    return {"final_answer": tool_output}


__all__ = ["node_banking_tools"]
