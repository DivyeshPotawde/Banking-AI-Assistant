"""Banking tool dispatcher — plain functions, no LangChain @tool.

Reuses the service functions in `app.services.auth_service` exactly like the
LangChain side does. The only thing we strip is the LangChain decorator layer.
Output is human-readable text (not `str(dict)`), so the LLM gets a clean
answer without parsing Python repr.
"""

from datetime import datetime
from typing import Any

from app.services.auth_service import (
    get_account_balance,
    get_account_details,
    get_cheque_request_status,
    get_recent_transactions,
    is_customer_account_accessible,
)


UNAUTHORIZED = (
    "Your session has expired or this account is not accessible. "
    "Please log in again."
)


def check_balance(session_id: str, account_number: str) -> str:
    if not is_customer_account_accessible(session_id, account_number):
        return UNAUTHORIZED
    balance = get_account_balance(account_number)
    if not balance:
        return "Account not found."
    return (
        f"**Account:** {balance.get('account_number')}  \n"
        f"**Type:** {balance.get('account_type')}  \n"
        f"**Balance:** ₹{balance.get('balance', 0):,.2f}"
    )


def view_account_details(session_id: str, account_number: str) -> str:
    if not is_customer_account_accessible(session_id, account_number):
        return UNAUTHORIZED
    details = get_account_details(account_number)
    if not details:
        return "Account not found."

    ordered_fields = [
        "account_number",
        "account_holder",
        "account_type",
        "balance",
        "email",
        "phone",
        "status",
    ]
    lines = []
    for key in ordered_fields:
        if key in details:
            value = details[key]
            if key == "balance" and isinstance(value, (int, float)):
                value = f"₹{value:,.2f}"
            label = key.replace("_", " ").title()
            lines.append(f"- **{label}:** {value}")
    return "\n".join(lines) if lines else "No details available."


def view_recent_transactions(
    session_id: str,
    account_number: str,
    limit: int = 5,
) -> str:
    if not is_customer_account_accessible(session_id, account_number):
        return UNAUTHORIZED
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 5
    limit = max(1, min(limit, 20))

    txns = get_recent_transactions(account_number, limit)
    if not txns:
        return "No recent transactions found."

    lines = [f"**Last {len(txns)} transactions**"]
    for t in txns:
        date = t.get("transaction_date")
        if isinstance(date, datetime):
            date_str = date.strftime("%d %b %Y")
        else:
            date_str = str(date) if date else "Unknown date"
        amount = t.get("amount", 0)
        tx_type = t.get("transaction_type") or t.get("type") or "-"
        desc = t.get("description") or ""
        try:
            amount_str = f"₹{float(amount):,.2f}"
        except (TypeError, ValueError):
            amount_str = str(amount)
        lines.append(f"- {date_str} · {tx_type} · {amount_str} · {desc}".rstrip(" ·"))
    return "\n".join(lines)


def check_cheque_request_status_tool(
    session_id: str,
    account_number: str,
    request_id: str,
) -> str:
    if not is_customer_account_accessible(session_id, account_number):
        return UNAUTHORIZED
    if not request_id:
        return "Please share the Request ID to look up your cheque-book request."

    status = get_cheque_request_status(request_id, account_number)
    if not status:
        return "No cheque-book request found for that Request ID on your account."

    date = status.get("request_date")
    date_str = (
        date.strftime("%d %b %Y")
        if isinstance(date, datetime)
        else (str(date) if date else "Unknown")
    )
    return (
        f"**Request ID:** `{status.get('request_id')}`  \n"
        f"**Status:** {status.get('status')}  \n"
        f"**Requested on:** {date_str}  \n"
        f"**Cheque count:** {status.get('cheque_count')}"
    )


# ---------------- dispatcher ----------------

_DISPATCH = {
    "check_balance": check_balance,
    "view_account_details": view_account_details,
    "view_recent_transactions": view_recent_transactions,
    "check_cheque_request_status": check_cheque_request_status_tool,
}


def execute_tool(
    tool_name: str,
    session_id: str,
    account_number: str,
    args: dict[str, Any] | None = None,
) -> str:
    args = args or {}
    fn = _DISPATCH.get(tool_name)
    if fn is None:
        return f"Unknown banking tool: {tool_name}"

    if tool_name == "view_recent_transactions":
        return fn(session_id, account_number, args.get("limit", 5))
    if tool_name == "check_cheque_request_status":
        return fn(session_id, account_number, args.get("request_id", ""))
    return fn(session_id, account_number)
