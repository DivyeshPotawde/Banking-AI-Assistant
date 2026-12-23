
from pathlib import Path
from bson import json_util

backup_folder = Path("database_backups/20261123_125603")

expected_counts = {
    "accounts": 10,
    "transactions": 100,
    "conversations": 848,
    "cheque_requests": 15,
    "documents": 5
}

all_valid = True

for collection, expected in expected_counts.items():
    file_path = backup_folder / f"{collection}.json"

    if not file_path.exists():
        print(f"MISSING: {collection}")
        all_valid = False
        continue

    data = json_util.loads(file_path.read_text(encoding="utf-8"))

    actual = len(data)
    status = "OK" if actual == expected else "COUNT MISMATCH"

    print(f"{collection}: {actual}/{expected} - {status}")

    if actual != expected:
        all_valid = False

print("\nBACKUP VERIFICATION:", "PASSED" if all_valid else "FAILED")
