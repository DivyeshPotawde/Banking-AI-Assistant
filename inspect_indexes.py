
from app.database.mongodb import db

print("ACCOUNT COLLECTION INDEXES:")
for index in db.accounts.list_indexes():
    print({
        "name": index["name"],
        "keys": list(index["key"].items()),
        "unique": index.get("unique", False)
    })

print("\nTRANSACTION COLLECTION INDEXES:")
for index in db.transactions.list_indexes():
    print({
        "name": index["name"],
        "keys": list(index["key"].items()),
        "unique": index.get("unique", False)
    })

print("\nACCOUNT NUMBER RANGE:")
numbers = [
    int(value)
    for value in db.accounts.distinct("account_number")
    if str(value).isdigit()
]

print("Minimum:", min(numbers))
print("Maximum:", max(numbers))
