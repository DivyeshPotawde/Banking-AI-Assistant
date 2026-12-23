
from langchain_core.tools import tool


@tool
def calculate_loan_emi(
    principal: float,
    annual_interest_rate: float,
    tenure_months: int
) -> str:
    """
    Calculate monthly EMI, total repayment, and total interest.

    principal: Loan amount
    annual_interest_rate: Annual interest rate in percentage
    tenure_months: Loan tenure in months
    """

    if principal <= 0:
        return "Loan amount must be greater than zero."

    if annual_interest_rate < 0:
        return "Interest rate cannot be negative."

    if tenure_months <= 0:
        return "Loan tenure must be greater than zero."

    if tenure_months > 600:
        return "Loan tenure cannot exceed 600 months."

    monthly_rate = annual_interest_rate / (12 * 100)

    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        emi = (
            principal
            * monthly_rate
            * (1 + monthly_rate) ** tenure_months
            / ((1 + monthly_rate) ** tenure_months - 1)
        )

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return (
        f"Loan Amount: {principal:,.2f}\n"
        f"Annual Interest Rate: {annual_interest_rate}%\n"
        f"Tenure: {tenure_months} months\n"
        f"Monthly EMI: {emi:,.2f}\n"
        f"Total Interest: {total_interest:,.2f}\n"
        f"Total Repayment: {total_payment:,.2f}\n"
        "Note: This is an estimate, not an official Bank of America loan quote."
    )
