
from datetime import datetime
from pathlib import Path

from bson import json_util
from app.database.mongodb import db

backup_folder = (
    Path("database_backups")
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup_folder.mkdir(parents=True, exist_ok=True)

collections = db.list_collection_names()

print("Starting MongoDB backup...")
print("Collections found:", len(collections))

for collection_name in collections:
    collection = db[collection_name]

    documents = list(collection.find({}))

    backup_file = backup_folder / f"{collection_name}.json"

    backup_file.write_text(
        json_util.dumps(documents, indent=2),
        encoding="utf-8"
    )

    print(
        f"Backed up: {collection_name} | "
        f"Documents: {len(documents)}"
    )

print("\nBACKUP COMPLETED")
print("Backup location:", backup_folder.resolve())
