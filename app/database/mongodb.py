
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

from app.config import MONGODB_URI, DATABASE_NAME


try:
    client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=5000
    )

    # Check MongoDB connection
    client.admin.command("ping")

    # Select our application database
    db = client[DATABASE_NAME]

    print("MongoDB Connected Successfully!")
    print(f"Database: {DATABASE_NAME}")

except ConnectionFailure as error:
    print("MongoDB Connection Failed!")
    print(error)
