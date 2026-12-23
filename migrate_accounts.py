
import argparse
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from uuid import uuid5, NAMESPACE_URL

from pymongo.errors import DuplicateKeyError

from app.database.mongodb import db


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ACCOUNT_TYPES = ["Savings", "Current", "Salary"]

MIN_BALANCE = 10_000
MAX_BALANCE = 200_000

TRANSACTIONS_PER_ACCOUNT = 10

accounts_col = db["accounts"]
transactions_col = db["transactions"]


def make_customer_id(phone):
    return str(uuid5(NAMESPACE_URL, "banking-customer:" + phone))


# --------------------------------------------------
# GENERATE SYNTHETIC TRANSACTIONS
# --------------------------------------------------

def generate_transactions(account_number, final_balance):

    rng = random.Random(int(account_number))
    current_balance = final_balance
    generated = []
    now = datetime.now(timezone.utc)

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

        transaction = {
            "transaction_id": str(
                uuid5(
                    NAMESPACE_URL,
                    f"banking-transaction:{account_number}:{index}"
                )
            ),
            "account_number": account_number,
            "transaction_date": now - timedelta(days=(index + 1) * 3),
            "transaction_type": transaction_type,
            "amount": amount,
            "description": (
                "Online Credit"
                if transaction_type == "Credit"
                else "Online Payment"
            ),
            "available_balance": current_balance
        }

        generated.append(transaction)
        current_balance = previous_balance

    return list(reversed(generated))


# --------------------------------------------------
# LOAD AND VALIDATE EXISTING DATA
# --------------------------------------------------

existing_accounts = list(accounts_col.find({}))
existing_transactions = list(transactions_col.find({}))

if len(existing_accounts) < 10 or len(existing_accounts) > 30:
    raise ValueError("Unexpected account count. Migration stopped.")

if len(existing_transactions) < 100 or len(existing_transactions) > 300:
    raise ValueError("Unexpected transaction count. Migration stopped.")

if any(not a.get("account_number") for a in existing_accounts):
    raise ValueError("Account number missing.")

if any(not a.get("transaction_id") for a in existing_transactions):
    raise ValueError("Transaction ID missing.")

if any(not a.get("account_number") for a in existing_transactions):
    raise ValueError("Transaction account number missing.")

if any(not a.get("phone") for a in existing_accounts):
    raise ValueError("Customer phone missing.")

account_numbers = [
    str(a["account_number"]) for a in existing_accounts
]

if len(account_numbers) != len(set(account_numbers)):
    raise ValueError("Duplicate account numbers found.")

transaction_ids = [
    t["transaction_id"] for t in existing_transactions
]

if len(transaction_ids) != len(set(transaction_ids)):
    raise ValueError("Duplicate transaction IDs found.")

existing_number_map = {
    str(a["account_number"]): a for a in existing_accounts
}

existing_transaction_map = {
    t["transaction_id"]: t for t in existing_transactions
}

account_number_set = set(account_numbers)

for transaction in existing_transactions:
    if str(transaction["account_number"]) not in account_number_set:
        raise ValueError("Orphan transaction found.")

# Exactly 10 customers are expected.
customers = defaultdict(list)

for account in existing_accounts:
    customers[str(account["phone"]).strip()].append(account)

if len(customers) != 10:
    raise ValueError("Expected exactly 10 customers.")

# Existing transactions must belong to the original accounts.
# This prevents an unexpected partial migration from being accepted.
print("Existing accounts:", len(existing_accounts))
print("Existing transactions:", len(existing_transactions))


# --------------------------------------------------
# BUILD A STABLE ACCOUNT NUMBER PLAN
# --------------------------------------------------

customer_groups = []

for phone, customer_accounts in customers.items():

    customer_accounts.sort(
        key=lambda a: int(a["account_number"])
    )

    anchor = customer_accounts[0]
    customer_groups.append((phone, anchor, customer_accounts))

customer_groups.sort(
    key=lambda item: int(item[1]["account_number"])
)

next_number = max(
    int(anchor["account_number"])
    for _, anchor, _ in customer_groups
) + 1

planned_accounts = []
planned_transactions = []
customer_updates = []

for phone, anchor, customer_accounts in customer_groups:

    customer_id = make_customer_id(phone)

    if anchor["account_type"] not in ACCOUNT_TYPES:
        raise ValueError("Unexpected existing account type.")

    existing_by_type = {}

    for account in customer_accounts:

        account_type = account["account_type"]

        if account_type in existing_by_type:
            raise ValueError("Duplicate account type for customer.")

        existing_by_type[account_type] = account

        if account.get("customer_id") not in (None, customer_id):
            raise ValueError("Existing customer_id mismatch.")

    account_number_plan = {
        anchor["account_type"]: str(anchor["account_number"])
    }

    for account_type in ACCOUNT_TYPES:

        if account_type == anchor["account_type"]:
            continue

        account_number_plan[account_type] = str(next_number)
        next_number += 1

    # Check all existing account numbers against the stable plan.
    for account_type, account in existing_by_type.items():

        expected_number = account_number_plan[account_type]

        if str(account["account_number"]) != expected_number:
            raise ValueError(
                "Existing account does not match migration plan."
            )

        if account_type != anchor["account_type"]:
            if "password_hash" in account:
                raise ValueError(
                    "New account unexpectedly contains password_hash."
                )

    # Add customer_id to existing accounts, without changing
    # their balances, passwords or transactions.
    for account in customer_accounts:

        if not account.get("customer_id"):
            customer_updates.append(
                (str(account["account_number"]), customer_id)
            )

    for account_type in ACCOUNT_TYPES:

        if account_type == anchor["account_type"]:
            continue

        account_number = account_number_plan[account_type]

        # Deterministic synthetic balance.
        rng = random.Random(int(account_number))
        balance = rng.randint(MIN_BALANCE, MAX_BALANCE)

        # Existing account number collision check.
        existing = existing_number_map.get(account_number)

        if existing:
            if (
                str(existing.get("phone")) != phone
                or existing.get("account_type") != account_type
            ):
                raise ValueError("Account number collision detected.")

            if existing.get("balance") != balance:
                raise ValueError("Existing synthetic balance mismatch.")

        else:
            new_account = {
                "account_holder": anchor["account_holder"],
                "account_number": account_number,
                "account_type": account_type,
                "balance": balance,
                "email": anchor.get("email"),
                "phone": phone,
                "status": anchor.get("status", "Active"),
                "customer_id": customer_id
            }

            # Intentionally no password_hash field.
            planned_accounts.append(new_account)

        # Generate transactions even for partially migrated
        # accounts, so missing transactions can be recovered.
        generated = generate_transactions(account_number, balance)

        for transaction in generated:

            existing_transaction = existing_transaction_map.get(
                transaction["transaction_id"]
            )

            if existing_transaction:
                if (
                    str(existing_transaction["account_number"])
                    != account_number
                ):
                    raise ValueError("Transaction ID collision detected.")

            else:
                planned_transactions.append(transaction)


# --------------------------------------------------
# VALIDATE THE COMPLETE PLAN
# --------------------------------------------------

all_planned_numbers = (
    account_numbers
    + [a["account_number"] for a in planned_accounts]
)

if len(all_planned_numbers) != len(set(all_planned_numbers)):
    raise ValueError("Duplicate account numbers in plan.")

if len(planned_accounts) + len(existing_accounts) != 30:
    raise ValueError("Final account count would not be 30.")

if len(planned_transactions) + len(existing_transactions) != 300:
    raise ValueError("Final transaction count would not be 300.")

print("\nMIGRATION PLAN")
print("-" * 45)
print("Existing accounts:", len(existing_accounts))
print("Accounts to insert:", len(planned_accounts))
print("Existing transactions:", len(existing_transactions))
print("Transactions to insert:", len(planned_transactions))
print("Existing accounts needing customer_id:", len(customer_updates))
print("New accounts with password_hash: 0")


# --------------------------------------------------
# APPLY MIGRATION ONLY WITH --apply
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument(
    "--apply",
    action="store_true",
    help="Apply migration to MongoDB"
)
args = parser.parse_args()

if not args.apply:
    print("\nDRY RUN ONLY. No database writes performed.")
    raise SystemExit(0)


# --------------------------------------------------
# CREATE UNIQUE INDEXES
# --------------------------------------------------

accounts_col.create_index(
    "account_number",
    unique=True,
    name="uniq_account_number"
)

transactions_col.create_index(
    "transaction_id",
    unique=True,
    name="uniq_transaction_id"
)

accounts_col.create_index(
    "customer_id",
    name="idx_customer_id"
)

accounts_col.create_index(
    "phone",
    name="idx_customer_phone"
)

transactions_col.create_index(
    [("account_number", 1), ("transaction_date", -1)],
    name="idx_account_transactions"
)


# --------------------------------------------------
# APPLY WITH COMPENSATING ROLLBACK
# --------------------------------------------------

inserted_accounts = []
inserted_transactions = []
updated_customer_ids = []

try:

    # Link existing accounts to their customer.
    for account_number, customer_id in customer_updates:

        result = accounts_col.update_one(
            {"account_number": account_number},
            {"$set": {"customer_id": customer_id}}
        )

        if result.modified_count:
            updated_customer_ids.append(account_number)

    # Insert missing accounts safely.
    for account in planned_accounts:

        result = accounts_col.update_one(
            {"account_number": account["account_number"]},
            {"$setOnInsert": account},
            upsert=True
        )

        if result.upserted_id:
            inserted_accounts.append(account["account_number"])

    # Insert missing transactions safely.
    for transaction in planned_transactions:

        result = transactions_col.update_one(
            {"transaction_id": transaction["transaction_id"]},
            {"$setOnInsert": transaction},
            upsert=True
        )

        if result.upserted_id:
            inserted_transactions.append(
                transaction["transaction_id"]
            )

    
    # Final verification.
    if accounts_col.count_documents({}) != 30:
        raise ValueError("Final account count verification failed.")

    if transactions_col.count_documents({}) != 300:
        raise ValueError("Final transaction count verification failed.")

    for phone, _, _ in customer_groups:

        customer_id = make_customer_id(phone)

        linked = list(
            accounts_col.find(
                {"phone": phone},
                {"_id": 0, "account_type": 1, "customer_id": 1}
            )
        )

        if len(linked) != 3:
            raise ValueError("Customer does not have exactly 3 accounts.")

        if {a["account_type"] for a in linked} != set(ACCOUNT_TYPES):
            raise ValueError("Customer account types verification failed.")

        if any(a.get("customer_id") != customer_id for a in linked):
            raise ValueError("Customer account linkage failed.")

    for account in planned_accounts:

        if accounts_col.find_one({
            "account_number": account["account_number"],
            "password_hash": {"$exists": True}
        }):
            raise ValueError("New account contains password_hash.")

        if transactions_col.count_documents({
            "account_number": account["account_number"]
        }) != TRANSACTIONS_PER_ACCOUNT:
            raise ValueError("New account transaction count mismatch.")

    print("\nMIGRATION SUCCESSFUL")
    print("Final accounts:", accounts_col.count_documents({}))
    print("Final transactions:", transactions_col.count_documents({}))
    print("New accounts inserted:", len(inserted_accounts))
    print("New transactions inserted:", len(inserted_transactions))

except Exception:

    print("\nMIGRATION ERROR. Rolling back writes from this run...")

    if updated_customer_ids:
        accounts_col.update_many(
            {"account_number": {"$in": updated_customer_ids}},
            {"$unset": {"customer_id": ""}}
        )

    if inserted_transactions:
        transactions_col.delete_many({
            "transaction_id": {"$in": inserted_transactions}
        })

    if inserted_accounts:
        accounts_col.delete_many({
            "account_number": {"$in": inserted_accounts}
        })

    print("Rollback of this run completed.")
    raise
