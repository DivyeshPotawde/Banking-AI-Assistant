
from collections import defaultdict

from app.database.mongodb import db


groups = defaultdict(list)

accounts = db.accounts.find(
    {},
    {
        "_id": 0,
        "phone": 1,
        "account_holder": 1,
        "account_type": 1
    }
)

for account in accounts:
    phone = str(account.get("phone", ""))
    groups[phone].append(account)

print("TOTAL ACCOUNTS:", db.accounts.count_documents({}))
print("\nCUSTOMER MAPPING:")

for phone, customer_accounts in groups.items():
    print({
        "phone": "******" + phone[-4:],
        "account_count": len(customer_accounts),
        "account_types": list({
            account.get("account_type")
            for account in customer_accounts
        }),
        "holders": list({
            account.get("account_holder")
            for account in customer_accounts
        })
    })
