
from app.database.mongodb import db

accounts = list(
    db.accounts.find(
        {},
        {
            "_id": 0,
            "account_holder": 1,
            "account_number": 1,
            "account_type": 1,
            "phone": 1
        }
    ).sort("account_number", 1)
)

existing_numbers = [
    str(account["account_number"])
    for account in accounts
]

if len(existing_numbers) != len(set(existing_numbers)):
    raise ValueError("Duplicate account numbers already exist!")

next_number = max(int(number) for number in existing_numbers) + 1

account_types = ["Savings", "Current", "Salary"]

print("MIGRATION PREVIEW")
print("-" * 50)

total_new = 0

for account in accounts:
    existing_type = account["account_type"]

    missing_types = [
        account_type
        for account_type in account_types
        if account_type != existing_type
    ]

    print(f"\nCustomer: {account['account_holder']}")
    print(f"Existing account: {existing_type} - {account['account_number']}")

    for account_type in missing_types:
        print(f"  ADD: {account_type} - {next_number}")
        next_number += 1
        total_new += 1

print("\n" + "-" * 50)
print("Existing accounts:", len(accounts))
print("New accounts planned:", total_new)
print("Final account count:", len(accounts) + total_new)
print("\nNO DATABASE CHANGES WERE MADE.")
