"""Loan EMI node — calls the existing calculator unchanged.

If any of the three required fields is missing, we politely ask for the
full set rather than guess defaults.
"""

from __future__ import annotations

from app.custom_rag.tools.loan import calculate_emi


def node_loan(state: dict) -> dict:
    args = state.get("tool_arguments") or {}
    principal = args.get("principal")
    rate = args.get("annual_interest_rate")
    tenure = args.get("tenure_months")

    if principal is None or rate is None or tenure is None:
        return {
            "final_answer": (
                "To calculate an EMI I need three numbers: loan amount, "
                "annual interest rate (in %), and tenure in months. "
                "Please share all three."
            )
        }

    try:
        answer = calculate_emi(float(principal), float(rate), int(tenure))
    except (TypeError, ValueError):
        answer = (
            "I couldn't parse those numbers. Please provide the loan "
            "amount, annual interest rate (%), and tenure in months."
        )
    return {"final_answer": answer}


__all__ = ["node_loan"]
