
from app.database.mongodb import db

# Create collections
COLLECTIONS = [
    "accounts",
    "transactions",
    "cheque_requests",
    "conversations",
    "documents"
]

existing_collections = db.list_collection_names()

for collection_name in COLLECTIONS:
    if collection_name not in existing_collections:
        db.create_collection(collection_name)
        print(f"Created: {collection_name}")
    else:
        print(f"Already exists: {collection_name}")

print("\nAll collections are ready!")
