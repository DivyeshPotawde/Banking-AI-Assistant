
from app.database.mongodb import db

print("TOTAL ACCOUNTS:", db.accounts.count_documents({}))

print("\nCUSTOMER ACCOUNT DETAILS:")

for account in db.accounts.find(
    {},
    {
        "_id": 0,
        "account_holder": 1,
        "account_number": 1,
        "account_type": 1,
        "balance": 1,
        "phone": 1,
        "status": 1
    }
).sort("account_number", 1):

    phone = str(account.get("phone", ""))

    print({
        "holder": account.get("account_holder"),
        "account_last4": str(account.get("account_number", ""))[-4:],
        "type": account.get("account_type"),
        "balance": account.get("balance"),
        "phone_last4": phone[-4:],
        "status": account.get("status")
    })
