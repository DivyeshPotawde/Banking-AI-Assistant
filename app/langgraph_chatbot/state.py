"""GraphState TypedDict for the LangGraph pipeline.

MUST be defined at module level — on Python 3.13 `get_type_hints` can't
resolve ``Annotated[list, add_messages]`` for a TypedDict declared inside
a function (verified in the Phase-0 smoke test).

Fields that would hold credentials (mobile number, OTP, password) are
intentionally absent. Authentication is handled outside the graph by the
existing ``app/services/auth_service.py`` flow; the graph pauses with
``interrupt()`` and resumes with only the safe outcome
(``session_id`` / ``customer_id`` / ``selected_account_number`` /
``account_type`` / ``customer_accounts``). The graph re-validates
account ownership before taking any action — the resume payload is
never trusted on its own.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

# Module-level import so `Annotated[list, add_messages]` resolves under
# `from __future__ import annotations` on Python 3.13.
from langgraph.graph.message import add_messages


class GraphState(TypedDict, total=False):
    """One turn's working state for the LangGraph pipeline.

    ``total=False`` lets each node write only the fields it owns, so we
    don't have to juggle ``Optional[...]`` for every key.
    """

    # ---- conversation --------------------------------------------------
    # Append-only; ``add_messages`` dedupes by id and preserves order.
    messages: Annotated[list, add_messages]

    # Original user turn text — preserved verbatim across interrupts and
    # retries so we never lose the user's actual ask after a rewrite.
    original_question: str
    # Current working question (may be swapped by the rewrite node).
    current_question: str

    # ---- multi-intent dispatch ----------------------------------------
    # Ordered list of operations the router decided to run, e.g.
    # [{"intent": "faq", ...}, {"intent": "banking_tool", ...}].
    # Consumed one-at-a-time by the `dispatch` + `advance_operation`
    # pair introduced in Phase 3.
    pending_operations: list[dict[str, Any]]
    current_operation_index: int

    # ---- routing / tool metadata --------------------------------------
    # Intent classes: "greeting" | "faq" | "rag" | "web_search" |
    # "banking_tool" | "loan" | "cheque_book" | "appointment" | "fallback"
    intent: str
    tool_name: str
    tool_arguments: dict[str, Any]
    tool_results: list[dict[str, Any]]

    # ---- RAG grader/rewrite loop --------------------------------------
    retrieved_documents: list[dict[str, Any]]
    relevant_documents: list[dict[str, Any]]
    rewritten_question: str
    retry_count: int

    # ---- auth / account context (NO credentials) ----------------------
    customer_id: str
    # "authenticated" | "awaiting_login" | "anonymous"
    authentication_status: str
    selected_account_number: str
    account_type: str
    customer_accounts: list[dict[str, Any]]
    session_id: str

    # ---- HITL (cheque book, appointment) ------------------------------
    # "pending" | "approved" | "cancelled"
    approval_status: str
    pending_action: dict[str, Any]

    # ---- output + bookkeeping -----------------------------------------
    final_answer: str
    thread_id: str
    error: str


__all__ = ["GraphState"]
