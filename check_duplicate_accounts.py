
from app.database.mongodb import db

accounts = list(
    db.accounts.find(
        {},
        {"_id": 0, "account_number": 1}
    )
)

numbers = [str(a["account_number"]) for a in accounts]

duplicates = sorted({
    number for number in numbers
    if numbers.count(number) > 1
})

print("Total accounts:", len(accounts))
print("Unique account numbers:", len(set(numbers)))
print("Duplicate account numbers:", duplicates)
print("Total transactions:", db.transactions.count_documents({}))
