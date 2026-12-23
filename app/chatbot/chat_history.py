
from datetime import datetime, timezone
from uuid import uuid4

from app.database.mongodb import db


conversations = db["conversations"]


# Pipeline tags written on every message so the chat threads
# (LangChain vs Custom RAG vs LangGraph) stay completely separate in the UI.
PIPELINE_LANGCHAIN = "langchain"
PIPELINE_CUSTOM = "custom"
PIPELINE_LANGGRAPH = "langgraph"


def create_session_id():
    return str(uuid4())


def save_message(
    session_id: str,
    role: str,
    content: str,
    account_number=None,
    pipeline: str = PIPELINE_LANGCHAIN,
    turn_id: str | None = None,
):
    """Persist one chat turn. Default `pipeline` is langchain so existing
    callers keep working without any change in behaviour.

    `turn_id` is an optional dedupe key. When supplied, the (turn_id, role)
    partial-filter unique index on `conversations` (created by
    `app.langgraph_chatbot.checkpointer.ensure_indexes`) rejects duplicate
    inserts for the same turn + role. Legacy callers pass no turn_id and
    are unaffected. Duplicate inserts raise `pymongo.errors.DuplicateKeyError`
    which the caller can catch; we don't swallow it here so callers stay in
    control of their retry logic.
    """

    if role not in ["user", "assistant"]:
        raise ValueError("Invalid message role")

    message = {
        "session_id": session_id,
        "account_number": account_number,
        "role": role,
        "content": content,
        "pipeline": pipeline,
        "timestamp": datetime.now(timezone.utc)
    }
    if turn_id:
        message["turn_id"] = turn_id

    conversations.insert_one(message)



def get_chat_history(
    session_id: str,
    limit: int = 20,
    account_number=None,
    pipeline: str | None = None,
):
    """Return the last `limit` messages for a session.

    When `pipeline` is None, no filtering is applied (keeps the original
    behaviour). When set to "langchain", legacy messages that predate the
    `pipeline` field are included so older conversations don't vanish.
    When set to "custom", only messages explicitly tagged "custom" are
    returned.
    """

    query: dict = {
        "session_id": session_id,
        "account_number": {
            "$in": [None, account_number]
        },
    }

    if pipeline == PIPELINE_LANGCHAIN:
        query["$or"] = [
            {"pipeline": PIPELINE_LANGCHAIN},
            {"pipeline": {"$exists": False}},
        ]
    elif pipeline == PIPELINE_CUSTOM:
        query["pipeline"] = PIPELINE_CUSTOM
    elif pipeline == PIPELINE_LANGGRAPH:
        query["pipeline"] = PIPELINE_LANGGRAPH

    messages = list(
        conversations.find(
            query,
            {
                "_id": 0,
                "role": 1,
                "content": 1,
                "timestamp": 1,
                "pipeline": 1,
            }
        )
        .sort("timestamp", -1)
        .limit(limit)
    )

    return list(reversed(messages))
