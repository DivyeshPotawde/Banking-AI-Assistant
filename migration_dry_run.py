
import random
from datetime import datetime, timedelta, timezone
from uuid import uuid5, NAMESPACE_URL

from app.database.mongodb import db


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ACCOUNT_TYPES = ["Savings", "Current", "Salary"]

MIN_BALANCE = 10_000
MAX_BALANCE = 200_000

TRANSACTIONS_PER_ACCOUNT = 10

accounts_collection = db["accounts"]
transactions_collection = db["transactions"]


# --------------------------------------------------
# LOAD AND VALIDATE EXISTING DATA
# --------------------------------------------------

existing_accounts = list(accounts_collection.find({}))

existing_numbers = [
    str(account["account_number"])
    for account in existing_accounts
]

if len(existing_numbers) != len(set(existing_numbers)):
    raise ValueError("Duplicate account numbers found!")

if not all(number.isdigit() for number in existing_numbers):
    raise ValueError("Non-numeric account number found!")

customers = {}

for account in existing_accounts:

    phone = str(account.get("phone", "")).strip()

    if not phone:
        raise ValueError("Customer with missing phone found!")

    if phone in customers:
        raise ValueError("Multiple existing accounts found for one phone!")

    if account.get("account_type") not in ACCOUNT_TYPES:
        raise ValueError("Unexpected account type found!")

    customers[phone] = account


# --------------------------------------------------
# CHECK TRANSACTION REFERENCES
# --------------------------------------------------

existing_transaction_accounts = set(
    transactions_collection.distinct("account_number")
)

for number in existing_numbers:
    if number not in existing_transaction_accounts:
        print("WARNING: No transactions found for existing account:", number)


# --------------------------------------------------
# GENERATE DRY-RUN PLAN
# --------------------------------------------------

next_number = max(int(number) for number in existing_numbers) + 1

planned_accounts = []
planned_transactions = []

print("\nMIGRATION DRY RUN")
print("=" * 65)

for phone, existing_account in customers.items():

    customer_id = str(
        uuid5(NAMESPACE_URL, "banking-customer:" + phone)
    )

    existing_type = existing_account["account_type"]

    print(f"\nCustomer: {existing_account['account_holder']}")
    print("Existing account:", existing_type, existing_account["account_number"])
    print("Customer ID:", customer_id)

    missing_types = [
        account_type
        for account_type in ACCOUNT_TYPES
        if account_type != existing_type
    ]

    for account_type in missing_types:

        account_number = str(next_number)
        next_number += 1

        # Deterministic random generator:
        # Same account number produces the same preview every time.
        rng = random.Random(int(account_number))

        final_balance = rng.randint(MIN_BALANCE, MAX_BALANCE)

        # Build transactions backwards from the final balance.
        current_balance = final_balance
        account_transactions = []

        for index in range(TRANSACTIONS_PER_ACCOUNT):

            transaction_type = rng.choice(["Credit", "Debit"])

            if transaction_type == "Credit":
                amount = rng.randint(
                    1,
                    max(1, min(15_000, current_balance - 1))
                )
                previous_balance = current_balance - amount

            else:
                amount = rng.randint(500, 15_000)
                previous_balance = current_balance + amount

            transaction_date = (
                datetime.now(timezone.utc)
                - timedelta(days=(index + 1) * 3)
            )

            transaction_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"banking-transaction:{account_number}:{index}"
                )
            )

            transaction = {
                "transaction_id": transaction_id,
                "account_number": account_number,
                "transaction_date": transaction_date,
                "transaction_type": transaction_type,
                "amount": amount,
                "description": (
                    "Online Credit"
                    if transaction_type == "Credit"
                    else "Online Payment"
                ),
                "available_balance": current_balance
            }

            account_transactions.append(transaction)
            current_balance = previous_balance

        # Reverse so transactions are in chronological order.
        account_transactions.reverse()

        # Prepare new account document.
        new_account = {
            "account_holder": existing_account["account_holder"],
            "account_number": account_number,
            "account_type": account_type,
            "balance": final_balance,
            "email": existing_account.get("email"),
            "phone": phone,
            "status": existing_account.get("status", "Active"),
            "password_hash": existing_account.get("password_hash"),
            "customer_id": customer_id
        }

        planned_accounts.append(new_account)
        planned_transactions.extend(account_transactions)

        print(
            f"  NEW: {account_type} | "
            f"{account_number} | "
            f"Balance: Rs. {final_balance:,} | "
            f"Transactions: {len(account_transactions)}"
        )


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

planned_numbers = [
    account["account_number"]
    for account in planned_accounts
]

all_numbers = existing_numbers + planned_numbers

if len(all_numbers) != len(set(all_numbers)):
    raise ValueError("Duplicate account number in migration plan!")

if len(planned_accounts) != 20:
    raise ValueError("Expected exactly 20 new accounts!")

if len(planned_transactions) != 200:
    raise ValueError("Expected exactly 200 new transactions!")

for account in planned_accounts:

    related = [
        transaction
        for transaction in planned_transactions
        if transaction["account_number"] == account["account_number"]
    ]

    if len(related) != TRANSACTIONS_PER_ACCOUNT:
        raise ValueError("Incorrect transaction count!")

    latest_balance = related[-1]["available_balance"]

    if latest_balance != account["balance"]:
        raise ValueError("Account and transaction balances do not match!")


# --------------------------------------------------
# TRANSACTION CHRONOLOGY AND BALANCE VALIDATION
# --------------------------------------------------

for account in planned_accounts:

    related = sorted(
        [
            transaction
            for transaction in planned_transactions
            if transaction["account_number"] == account["account_number"]
        ],
        key=lambda transaction: transaction["transaction_date"]
    )

    for index in range(1, len(related)):

        previous = related[index - 1]
        current = related[index]

        if current["transaction_date"] <= previous["transaction_date"]:
            raise ValueError("Transaction dates are not chronological!")

        expected_balance = previous["available_balance"]

        if current["transaction_type"] == "Credit":
            expected_balance += current["amount"]
        else:
            expected_balance -= current["amount"]

        if current["available_balance"] != expected_balance:
            raise ValueError("Transaction balance sequence is inconsistent!")

print("Transaction chronology: PASSED")
print("Transaction balance sequence: PASSED")

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("DRY-RUN SUMMARY")
print("=" * 65)

print("Existing customers:", len(customers))
print("Existing accounts:", len(existing_accounts))
print("New accounts planned:", len(planned_accounts))
print("Final accounts:", len(existing_accounts) + len(planned_accounts))
print("New transactions planned:", len(planned_transactions))
print("Final transactions:", transactions_collection.count_documents({}) + len(planned_transactions))

print("\nDuplicate account numbers: 0")
print("Balance consistency: PASSED")
print("Transaction count validation: PASSED")

print("\nNO DATABASE INSERTS OR UPDATES WERE PERFORMED.")
