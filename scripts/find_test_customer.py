"""Find a seeded customer that satisfies the OTP auth preconditions.

Rules the auth flow enforces (see app/services/auth_service.py):
  * Look up customer by normalized phone.
  * Customer must have exactly 3 accounts under one customer_id.
  * Account types must include Savings / Current / Salary to pass the
    cheque-book flow cleanly (UI only lets you pick one of those three).
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.mongodb import db
from app.services.auth_service import normalize_phone


by_customer = defaultdict(list)
for acct in db.accounts.find({}, {
    "_id": 0,
    "account_number": 1,
    "account_holder": 1,
    "account_type": 1,
    "balance": 1,
    "customer_id": 1,
    "phone": 1,
}):
    cid = acct.get("customer_id")
    if not cid:
        continue
    by_customer[cid].append(acct)


print(f"Total customer_ids in accounts: {len(by_customer)}\n")

candidates = []
for cid, accts in by_customer.items():
    if len(accts) != 3:
        continue
    types = {a.get("account_type") for a in accts}
    phones = {normalize_phone(a.get("phone", "")) for a in accts if a.get("phone")}
    phones.discard("")
    if not phones:
        continue
    canonical = {"Savings", "Current", "Salary"}
    is_canonical = types == canonical
    candidates.append({
        "customer_id": cid,
        "holder": accts[0].get("account_holder"),
        "phone": sorted(phones)[0],
        "types": sorted(types),
        "is_canonical": is_canonical,
    })

canonical = [c for c in candidates if c["is_canonical"]]
others = [c for c in candidates if not c["is_canonical"]]

print(f"Canonical 3-account customers (Savings/Current/Salary):  {len(canonical)}")
for c in canonical[:5]:
    print(f"  - {c['holder']}  phone={c['phone']}  cust_id={c['customer_id']}")

if others:
    print(f"\nOther 3-account customers (types vary):  {len(others)}")
    for c in others[:5]:
        print(f"  - {c['holder']}  phone={c['phone']}  types={c['types']}")

print()
print(f"DEMO_OTP (from .env): {__import__('app.config', fromlist=['DEMO_OTP']).DEMO_OTP!r}")
