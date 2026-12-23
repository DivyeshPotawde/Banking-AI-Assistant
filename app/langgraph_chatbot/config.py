"""Central constants for the LangGraph pipeline.

Kept separate from `app.config` so the two existing pipelines stay
completely untouched. This module only imports from `app.config` and
never mutates it.
"""

from __future__ import annotations

from app.config import DATABASE_NAME, GROQ_API_KEY, MONGODB_URI


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
# Same Groq model the Custom RAG pipeline uses so answers have a
# consistent voice across all three toggle options.
LANGGRAPH_MODEL = "openai/gpt-oss-20b"


# ---------------------------------------------------------------------------
# RAG retry policy
# ---------------------------------------------------------------------------
# Phase-1 decision: max 2 attempts TOTAL, including the initial fetch.
# i.e.  retrieve -> grade  -> (if bad) rewrite -> retrieve -> grade -> stop.
RAG_MAX_ATTEMPTS = 2


# ---------------------------------------------------------------------------
# Multi-intent policy
# ---------------------------------------------------------------------------
# The router may emit multiple operations in one turn; we cap at 3 so a
# confused classifier can never explode the graph. Extra operations
# beyond this cap are discarded with a log line.
MAX_OPERATIONS_PER_TURN = 3


# ---------------------------------------------------------------------------
# Recursion limit (per-invoke superstep cap)
# ---------------------------------------------------------------------------
# Worst-case supersteps in one invoke, with 3 RAG operations each going
# through the web_search fallback path:
#   router (1) + 3 x (dispatch + auth_gate + rag + grader + rewrite +
#   rag + grader + web_search + rag_generate_web + advance) (10 each) +
#   response (1) = 32 supersteps.
# 50 gives ~18 steps of headroom for one unforeseen subgraph.
RECURSION_LIMIT = 50


# ---------------------------------------------------------------------------
# Retrieval knobs (used by utils.retrieval_adapter)
# ---------------------------------------------------------------------------
# k requested from each individual store before the merge step.
PER_STORE_K = 5
# Final cap on the merged, de-duplicated list (matches the Phase-1 probe).
MERGE_K = 8
# Chroma uses LangChain's 0..1 "relevance_score". We keep a threshold only
# to reject obviously-off hits; the real quality gate is the grader node.
CHROMA_SCORE_FLOOR = 0.0


# ---------------------------------------------------------------------------
# Web search knobs
# ---------------------------------------------------------------------------
# Hard cap on DuckDuckGo results fed into rag_generate_web.
WEB_SEARCH_MAX_RESULTS = 5
# Seconds to wait for DDG before giving up.
WEB_SEARCH_TIMEOUT = 10


# ---------------------------------------------------------------------------
# Checkpointer
# ---------------------------------------------------------------------------
# Separate Mongo collections so LangGraph bookkeeping never collides with
# business data in `conversations`, `accounts`, `transactions`, etc.
CHECKPOINT_COLLECTION = "langgraph_checkpoints"
WRITES_COLLECTION = "langgraph_writes"


# ---------------------------------------------------------------------------
# Thread-id convention
# ---------------------------------------------------------------------------
# One LangGraph thread == one logical chat conversation.
# Streamlit's `session_id` already resets on logout / new-chat /
# continue-from-history, so prefixing it is sufficient.
THREAD_ID_PREFIX = "lg-"


def build_thread_id(session_id: str) -> str:
    """Compose the LangGraph thread id for a given Streamlit session_id."""
    if not session_id:
        raise ValueError(
            "session_id is required to build a LangGraph thread id"
        )
    return f"{THREAD_ID_PREFIX}{session_id}"


# ---------------------------------------------------------------------------
# Pipeline tag
# ---------------------------------------------------------------------------
# Written to `conversations.pipeline` so chat history can be filtered
# independently from the langchain and custom threads.
PIPELINE_TAG = "langgraph"


__all__ = [
    "LANGGRAPH_MODEL",
    "RAG_MAX_ATTEMPTS",
    "MAX_OPERATIONS_PER_TURN",
    "RECURSION_LIMIT",
    "PER_STORE_K",
    "MERGE_K",
    "CHROMA_SCORE_FLOOR",
    "WEB_SEARCH_MAX_RESULTS",
    "WEB_SEARCH_TIMEOUT",
    "CHECKPOINT_COLLECTION",
    "WRITES_COLLECTION",
    "THREAD_ID_PREFIX",
    "build_thread_id",
    "PIPELINE_TAG",
    "MONGODB_URI",
    "DATABASE_NAME",
    "GROQ_API_KEY",
]
