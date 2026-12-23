
from langchain_core.tools import tool

from app.services.auth_service import (
    is_customer_account_accessible,
    get_account_details,
    get_account_balance,
    get_recent_transactions,
    get_cheque_request_status,
)


def get_banking_tools(
    session_id: str,
    customer_accounts: list[dict],
    default_account_number: str,
):
    """Build the LangChain-side banking tools.

    customer_accounts: full list of this customer's accounts. Each item has
        at least "account_number" and "account_type" keys.
    default_account_number: the account the UI currently has selected.
        Used when the user doesn't specify an account_type.
    """

    def resolve_account(account_type: str = "") -> str:
        """Resolve "Savings" / "Current" / "Salary" → account_number.
        Falls back to the default account when unspecified or unknown."""
        if not account_type:
            return default_account_number
        wanted = account_type.strip().lower()
        for acc in customer_accounts:
            if (acc.get("account_type") or "").lower() == wanted:
                return acc["account_number"]
        return default_account_number

    def check_access(account_number: str) -> bool:
        return is_customer_account_accessible(session_id, account_number)

    @tool
    def check_balance(account_type: str = "") -> str:
        """Check the balance of ONE of the customer's bank accounts.

        account_type: optional. Which account to check. Must be one of
            "Savings", "Current", or "Salary". If omitted, uses the
            customer's currently selected account.
        """
        account_number = resolve_account(account_type)
        if not check_access(account_number):
            return (
                "Your session has expired or this account is not "
                "accessible. Please log in again."
            )
        balance = get_account_balance(account_number)
        return str(balance)

    @tool
    def view_account_details(account_type: str = "") -> str:
        """View details for ONE of the customer's bank accounts.

        account_type: optional. "Savings", "Current", or "Salary".
            If omitted, uses the customer's currently selected account.
        """
        account_number = resolve_account(account_type)
        if not check_access(account_number):
            return (
                "Your session has expired or this account is not "
                "accessible. Please log in again."
            )
        details = get_account_details(account_number)
        return str(details)

    @tool
    def view_recent_transactions(
        account_type: str = "",
        limit: int = 5,
    ) -> str:
        """View recent transactions for ONE of the customer's bank accounts.

        account_type: optional. "Savings", "Current", or "Salary".
            If omitted, uses the customer's currently selected account.
        limit: number of transactions to return (1-20, default 5).
        """
        account_number = resolve_account(account_type)
        if not check_access(account_number):
            return (
                "Your session has expired or this account is not "
                "accessible. Please log in again."
            )
        limit = max(1, min(int(limit or 5), 20))
        transactions = get_recent_transactions(account_number, limit)
        return str(transactions)

    @tool
    def request_cheque_book(cheque_count: int = 25) -> str:
        """Start a cheque-book request only after explicit customer confirmation."""
        # The UI's deterministic flow handles the real write. This tool
        # exists only so the agent knows the capability.
        if not any(
            check_access(a.get("account_number", ""))
            for a in customer_accounts
        ):
            return (
                "Your session has expired. Please log in again."
            )
        return (
            "A cheque-book request has not been placed. "
            "Ask the customer for explicit confirmation first."
        )

    @tool
    def check_cheque_request_status(
        request_id: str,
        account_type: str = "",
    ) -> str:
        """Check the status of a cheque-book request.

        request_id: the UUID shared when the request was placed.
        account_type: optional. If supplied, restricts the lookup to that
            account. If omitted, searches every account that belongs to
            the authenticated customer.
        """
        # Build the list of accounts to search.
        if account_type:
            candidate = resolve_account(account_type)
            targets = [candidate] if candidate else []
        else:
            targets = [a["account_number"] for a in customer_accounts]

        for account_number in targets:
            if not check_access(account_number):
                continue
            status = get_cheque_request_status(request_id, account_number)
            if status:
                return str(status)

        return (
            "No cheque-book request found for that Request ID on any of "
            "your accounts."
        )

    return [
        check_balance,
        view_account_details,
        view_recent_transactions,
        request_cheque_book,
        check_cheque_request_status,
    ]
