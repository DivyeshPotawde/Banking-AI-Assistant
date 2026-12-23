
from collections import defaultdict
from app.database.mongodb import db

customers = defaultdict(list)

for account in db.accounts.find({}):
    phone = str(account.get("phone", "")).strip()

    customers[phone].append(account)

checks_passed = True

print("CUSTOMER VALIDATION")
print("-" * 40)

for phone, accounts in customers.items():
    account = accounts[0]

    checks = {
        "phone_available": bool(phone),
        "email_available": bool(account.get("email")),
        "password_hash_available": bool(account.get("password_hash")),
        "one_existing_account": len(accounts) == 1
    }

    valid = all(checks.values())
    checks_passed = checks_passed and valid

    print({
        "phone_last4": phone[-4:] if phone else "MISSING",
        "checks": checks,
        "valid": valid
    })

print("\nUNIQUE PHONE NUMBERS:", len(customers))
print("TOTAL CUSTOMERS:", db.accounts.count_documents({}))
print("VALIDATION:", "PASSED" if checks_passed else "FAILED")
