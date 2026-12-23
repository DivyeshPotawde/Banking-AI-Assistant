
from app.database.mongodb import db

transactions = db.transactions

print("TOTAL TRANSACTIONS:", transactions.count_documents({}))

print("\nTRANSACTIONS PER ACCOUNT:")

pipeline = [
    {
        "$group": {
            "_id": "$account_number",
            "count": {"$sum": 1}
        }
    },
    {"$sort": {"_id": 1}}
]

for item in transactions.aggregate(pipeline):
    print(item)

print("\nSAMPLE TRANSACTIONS:")

for transaction in transactions.find(
    {},
    {"_id": 0}
).limit(3):
    print(transaction)
