
from app.database.mongodb import db

accounts = db["accounts"]
transactions = db["transactions"]

print("MIGRATION SAFETY CHECK")
print("-" * 40)

# Check duplicate transaction IDs
transaction_ids = [
    doc["transaction_id"]
    for doc in transactions.find(
        {},
        {"_id": 0, "transaction_id": 1}
    )
    if doc.get("transaction_id")
]

duplicate_transaction_ids = sorted({
    value for value in transaction_ids
    if transaction_ids.count(value) > 1
})

# Check transaction account references
account_numbers = set(
    doc["account_number"]
    for doc in accounts.find({}, {"_id": 0, "account_number": 1})
)

orphan_transactions = transactions.count_documents({
    "account_number": {"$nin": list(account_numbers)}
})

# Check current indexes
print("Account indexes:", list(accounts.index_information().keys()))
print("Transaction indexes:", list(transactions.index_information().keys()))

print("Duplicate transaction IDs:", duplicate_transaction_ids)
print("Orphan transactions:", orphan_transactions)

print("Account count:", accounts.count_documents({}))
print("Transaction count:", transactions.count_documents({}))

if duplicate_transaction_ids or orphan_transactions:
    print("\nSAFETY CHECK: FAILED")
else:
    print("\nSAFETY CHECK: PASSED")
