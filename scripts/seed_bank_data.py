
import bcrypt
from app.database.mongodb import db

from datetime import datetime, timedelta, timezone
import uuid
import random

FAKE_ACCOUNTS = [
    {
        "account_number": "1000001234",
        "account_holder": "Rahul Sharma",
        "account_type": "Savings",
        "balance": 75000.00,
        "email": "rahul@example.com",
        "phone": "9876543210",
        "status": "active",
        "password": "Rahul@123"
    },
    {
        "account_number": "1000001235",
        "account_holder": "Priya Patel",
        "account_type": "Current",
        "balance": 125000.00,
        "email": "priya@example.com",
        "phone": "9876543211",
        "status": "active",
        "password": "Priya@123"
    },
    {
        "account_number": "1000001236",
        "account_holder": "Amit Verma",
        "account_type": "Savings",
        "balance": 50000.00,
        "email": "amit@example.com",
        "phone": "9876543212",
        "status": "active",
        "password": "Amit@123"
    },
    {
        "account_number": "1000001237",
        "account_holder": "Sneha Desai",
        "account_type": "Savings",
        "balance": 92000.00,
        "email": "sneha@example.com",
        "phone": "9876543213",
        "status": "active",
        "password": "Sneha@123"
    },
    {
        "account_number": "1000001238",
        "account_holder": "Karan Mehta",
        "account_type": "Current",
        "balance": 210000.00,
        "email": "karan@example.com",
        "phone": "9876543214",
        "status": "active",
        "password": "Karan@123"
    },
    {
        "account_number": "1000001239",
        "account_holder": "Neha Joshi",
        "account_type": "Savings",
        "balance": 68000.00,
        "email": "neha@example.com",
        "phone": "9876543215",
        "status": "active",
        "password": "Neha@123"
    },
    {
        "account_number": "1000001240",
        "account_holder": "Arjun Nair",
        "account_type": "Savings",
        "balance": 115000.00,
        "email": "arjun@example.com",
        "phone": "9876543216",
        "status": "active",
        "password": "Arjun@123"
    },
    {
        "account_number": "1000001241",
        "account_holder": "Pooja Shah",
        "account_type": "Current",
        "balance": 180000.00,
        "email": "pooja@example.com",
        "phone": "9876543217",
        "status": "active",
        "password": "Pooja@123"
    },
    {
        "account_number": "1000001242",
        "account_holder": "Rohan Kulkarni",
        "account_type": "Savings",
        "balance": 43000.00,
        "email": "rohan@example.com",
        "phone": "9876543218",
        "status": "active",
        "password": "Rohan@123"
    },
    {
        "account_number": "1000001243",
        "account_holder": "Ananya Rao",
        "account_type": "Savings",
        "balance": 135000.00,
        "email": "ananya@example.com",
        "phone": "9876543219",
        "status": "active",
        "password": "Ananya@123"
    }
]


def hash_password(password: str) -> str:
    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    )
    return hashed.decode("utf-8")


def prepare_accounts():
    prepared_accounts = []

    for account in FAKE_ACCOUNTS:
        account_data = account.copy()

        password = account_data["password"]
        account_data["password_hash"] = hash_password(password)

        del account_data["password"]

        prepared_accounts.append(account_data)

    return prepared_accounts
#isse fake accunts upar banaye hue insert honge compass mai
def insert_accounts():
    accounts_collection = db["accounts"]

    accounts = prepare_accounts()

    if accounts_collection.count_documents({}) > 0:
        print("Accounts collection already contains data.")
        print("Skipping insertion to avoid duplicates.")
        return

    result = accounts_collection.insert_many(accounts)

    print(f"Successfully inserted {len(result.inserted_ids)} accounts!")


def generate_transactions():
    transactions_collection = db["transactions"]
    accounts_collection = db["accounts"]

    # Avoid duplicate transaction insertion
    if transactions_collection.count_documents({}) > 0:
        print("Transactions already exist. Skipping insertion.")
        return

    accounts = list(accounts_collection.find())

    transactions = []

    for account in accounts:
        balance = account["balance"]

        for i in range(10):
            transaction_type = random.choice(["Credit", "Debit"])
            amount = round(random.uniform(500, 5000), 2)

            if transaction_type == "Debit":
                amount = min(amount, balance)
                balance -= amount
                description = random.choice([
                    "Online Shopping",
                    "Electricity Bill",
                    "Grocery Payment",
                    "Restaurant Payment",
                    "Mobile Recharge"
                ])
            else:
                balance += amount
                description = random.choice([
                    "Salary Credit",
                    "Refund Received",
                    "Bank Transfer",
                    "Cash Deposit"
                ])

            transaction_date = (
                datetime.now(timezone.utc)
                - timedelta(days=random.randint(1, 90))
            )

            transactions.append({
                "transaction_id": str(uuid.uuid4()),
                "account_number": account["account_number"],
                "transaction_date": transaction_date,
                "transaction_type": transaction_type,
                "amount": amount,
                "description": description,
                "available_balance": round(balance, 2)
            })

    result = transactions_collection.insert_many(transactions)

    print(f"Successfully inserted {len(result.inserted_ids)} transactions!")

def generate_cheque_requests():
    cheque_collection = db["cheque_requests"]
    accounts_collection = db["accounts"]

    if cheque_collection.count_documents({}) > 0:
        print("Cheque requests already exist. Skipping insertion.")
        return

    accounts = list(accounts_collection.find())
    cheque_requests = []

    for account in accounts[:5]:
        cheque_requests.append({
            "request_id": str(uuid.uuid4()),
            "account_number": account["account_number"],
            "request_type": "Cheque Book",
            "status": random.choice(["Pending", "Approved", "Dispatched"]),
            "request_date": datetime.now(timezone.utc)
            - timedelta(days=random.randint(1, 15)),
            "cheque_count": 25
        })

    result = cheque_collection.insert_many(cheque_requests)

    print(f"Successfully inserted {len(result.inserted_ids)} cheque requests!")

if __name__ == "__main__":
    insert_accounts()
    generate_transactions()
    generate_cheque_requests()

    