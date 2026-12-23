import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME")

GEMINI_MODEL = os.getenv("GEMINI_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db"
)

DEMO_OTP = os.getenv("DEMO_OTP")