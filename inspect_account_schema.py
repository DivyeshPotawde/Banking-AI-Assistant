
from app.database.mongodb import db

sample = db.accounts.find_one()

print("ACCOUNT FIELD NAMES:")
print(sorted(sample.keys()) if sample else "No account found")

print("\nACCOUNT TYPE DISTRIBUTION:")
for item in db.accounts.aggregate([
    {
        "$group": {
            "_id": "$account_type",
            "count": {"$sum": 1}
        }
    }
]):
    print(item)

print("\nTRANSACTIONS PER ACCOUNT:")
for item in db.transactions.aggregate([
    {
        "$group": {
            "_id": "$account_number",
            "count": {"$sum": 1}
        }
    },
    {"$sort": {"_id": 1}}
]):
    print({
        "account_last4": str(item["_id"])[-4:],
        "transaction_count": item["count"]
    })
