"""Print the full account + transaction snapshot for Rahul Sharma so we
have exact expected values to score each tool test against."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.mongodb import db

PHONE = "9876543210"

accounts = list(
    db.accounts.find(
        {"phone": PHONE},
        {"_id": 0, "password_hash": 0},
    ).sort("account_type", 1)
)

if not accounts:
    print(f"No accounts found for phone {PHONE}")
    sys.exit(1)

customer_id = accounts[0].get("customer_id")
print(f"Customer: {accounts[0].get('account_holder')}")
print(f"Customer ID: {customer_id}")
print(f"Phone: {PHONE}")
print()

for a in accounts:
    print(f"  Type: {a.get('account_type')}")
    print(f"  Account number: {a.get('account_number')}")
    print(f"  Balance: {a.get('balance')}")
    print(f"  Email: {a.get('email')}")
    print(f"  Status: {a.get('status')}")
    print()

print("Recent transactions per account:")
for a in accounts:
    txns = list(
        db.transactions.find(
            {"account_number": a["account_number"]},
            {"_id": 0}
        ).sort("transaction_date", -1).limit(3)
    )
    print(f"\n  {a.get('account_type')} ({a.get('account_number')}) — "
          f"{len(txns)} txn(s) shown:")
    for t in txns:
        date = t.get("transaction_date")
        date_str = date.strftime("%d %b %Y") if hasattr(date, "strftime") else str(date)
        print(f"    {date_str} | {t.get('transaction_type')} | "
              f"{t.get('amount')} | {t.get('description', '')}")

# Pending cheque requests
cheque_reqs = list(
    db.cheque_requests.find(
        {"account_number": {"$in": [a["account_number"] for a in accounts]}},
        {"_id": 0}
    )
)
print(f"\nExisting cheque requests on this customer's accounts: {len(cheque_reqs)}")
for r in cheque_reqs[-3:]:
    print(f"  {r.get('request_id')}  acct={r.get('account_number')}  "
          f"status={r.get('status')}  qty={r.get('cheque_count')}")
