"""Process-level MongoDB checkpointer + compiled-graph cache.

The Phase-0 smoke verified `MongoDBSaver.from_conn_string` works. For
production use under Streamlit — which reruns on every keystroke — we
cache a long-lived `MongoClient`, `MongoDBSaver`, and compiled `graph`
at module level. `MongoClient` is thread-safe and holds its own
connection pool, so sharing across reruns is the standard pattern.

Hard rule: no silent fallback to ``MemorySaver``. If MongoDB is
unreachable we raise and surface the error to the caller.

`open_checkpointer()` remains available as a short-lived context manager
for one-off scripts (smoke tests, migrations). Production code should
call `get_saver()` / `get_compiled_graph()` instead.
"""

from __future__ import annotations

import atexit
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from app.langgraph_chatbot.config import (
    CHECKPOINT_COLLECTION,
    DATABASE_NAME,
    MONGODB_URI,
    WRITES_COLLECTION,
)


if TYPE_CHECKING:
    from pymongo import MongoClient
    from langgraph.checkpoint.mongodb import MongoDBSaver
    from langgraph.pregel import Pregel


# ---------------------------------------------------------------------------
# Module-level cache (guarded by _lock)
# Reentrant on purpose — `get_compiled_graph()` calls `get_saver()`
# while already holding the lock; a plain Lock would deadlock there.
# ---------------------------------------------------------------------------
_lock = threading.RLock()
_client: "MongoClient | None" = None
_saver: "MongoDBSaver | None" = None
_graph: "Pregel | None" = None
_indexes_ready: bool = False


# ---------------------------------------------------------------------------
# Env guards
# ---------------------------------------------------------------------------

def _check_env() -> None:
    if not MONGODB_URI:
        raise RuntimeError(
            "MONGODB_URI is not set — LangGraph checkpointer requires MongoDB."
        )
    if not DATABASE_NAME:
        raise RuntimeError(
            "DATABASE_NAME is not set — LangGraph checkpointer requires it."
        )


# ---------------------------------------------------------------------------
# Index migration (idempotent)
# ---------------------------------------------------------------------------

def ensure_indexes() -> None:
    """Create the partial-filter unique indexes LangGraph relies on.

    Idempotent: ``create_index`` is a no-op when the index already exists
    with the same specification.

    Indexes:
      - ``conversations``: (turn_id, role) unique, partial on turn_id.
        Prevents duplicate user/assistant message pairs on retries.
      - ``cheque_requests``: op_id unique, partial on op_id.
      - ``appointments``: op_id unique, partial on op_id.

    Legacy documents without those fields are untouched (partial filter).
    """
    global _indexes_ready
    if _indexes_ready:
        return

    from pymongo import ASCENDING
    from app.database.mongodb import db

    db["conversations"].create_index(
        [("turn_id", ASCENDING), ("role", ASCENDING)],
        unique=True,
        partialFilterExpression={"turn_id": {"$exists": True}},
        name="turn_role_unique_partial",
    )
    db["cheque_requests"].create_index(
        [("op_id", ASCENDING)],
        unique=True,
        partialFilterExpression={"op_id": {"$exists": True}},
        name="opid_unique_partial",
    )
    db["appointments"].create_index(
        [("op_id", ASCENDING)],
        unique=True,
        partialFilterExpression={"op_id": {"$exists": True}},
        name="opid_unique_partial",
    )
    _indexes_ready = True


# ---------------------------------------------------------------------------
# Cached saver
# ---------------------------------------------------------------------------

def get_saver() -> "MongoDBSaver":
    """Return the process-wide MongoDBSaver, constructing it on first call.

    Raises ``RuntimeError`` if MongoDB URI or DB name are empty, and lets
    pymongo errors propagate on connection failure — never silently falls
    back to an in-memory store.
    """
    global _client, _saver
    _check_env()
    with _lock:
        if _saver is not None:
            return _saver

        from pymongo import MongoClient
        from langgraph.checkpoint.mongodb import MongoDBSaver

        _client = MongoClient(MONGODB_URI)
        _saver = MongoDBSaver(
            _client,
            DATABASE_NAME,
            CHECKPOINT_COLLECTION,
            WRITES_COLLECTION,
        )
        return _saver


# ---------------------------------------------------------------------------
# Cached compiled graph
# ---------------------------------------------------------------------------

def get_compiled_graph() -> "Pregel":
    """Return the process-wide compiled LangGraph, building it on first call.

    Compiling binds the saver, which must be the cached one. Rebuilding
    on every Streamlit rerun would be wasteful; one build per process
    keeps the hot path lean.
    """
    global _graph
    with _lock:
        if _graph is not None:
            return _graph

        # Lazy import so test scripts that only need the saver don't
        # pull every node module at import time.
        from app.langgraph_chatbot.graph import build_graph

        ensure_indexes()
        _graph = build_graph(get_saver())
        return _graph


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def close_all() -> None:
    """Close the cached Mongo client. Idempotent; safe to call from atexit."""
    global _client, _saver, _graph
    with _lock:
        if _saver is not None:
            try:
                _saver.close()
            except Exception:
                pass
        if _client is not None:
            try:
                _client.close()
            except Exception:
                pass
        _client = None
        _saver = None
        _graph = None


atexit.register(close_all)


# ---------------------------------------------------------------------------
# Short-lived context manager (unchanged from Phase 2 — for scripts only)
# ---------------------------------------------------------------------------

@contextmanager
def open_checkpointer() -> Iterator["MongoDBSaver"]:
    """Yield a short-lived MongoDBSaver bound to this project's Mongo URI + DB.

    For one-off scripts (smoke tests, migrations) that want a fresh client
    they can close when done. Production code should prefer ``get_saver()``.
    """
    _check_env()

    from langgraph.checkpoint.mongodb import MongoDBSaver

    with MongoDBSaver.from_conn_string(
        MONGODB_URI,
        db_name=DATABASE_NAME,
        checkpoint_collection_name=CHECKPOINT_COLLECTION,
        writes_collection_name=WRITES_COLLECTION,
    ) as saver:
        yield saver


__all__ = [
    "ensure_indexes",
    "get_saver",
    "get_compiled_graph",
    "close_all",
    "open_checkpointer",
]
