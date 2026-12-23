"""Verify that get_chat_history() filters correctly for each of the three
pipelines, so the Chat History section in Streamlit shows isolated threads."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.chatbot.chat_history import (
    PIPELINE_CUSTOM,
    PIPELINE_LANGCHAIN,
    PIPELINE_LANGGRAPH,
    get_chat_history,
    save_message,
)
from app.database.mongodb import db


def main() -> int:
    sid = f"regress-iso-{uuid.uuid4().hex[:8]}"
    try:
        # Seed 2 messages in each pipeline for the same session_id.
        save_message(sid, "user", "LC-q1", None, pipeline=PIPELINE_LANGCHAIN)
        save_message(sid, "assistant", "LC-a1", None, pipeline=PIPELINE_LANGCHAIN)
        save_message(sid, "user", "CR-q1", None, pipeline=PIPELINE_CUSTOM)
        save_message(sid, "assistant", "CR-a1", None, pipeline=PIPELINE_CUSTOM)
        save_message(sid, "user", "LG-q1", None, pipeline=PIPELINE_LANGGRAPH)
        save_message(sid, "assistant", "LG-a1", None, pipeline=PIPELINE_LANGGRAPH)

        lc = get_chat_history(sid, pipeline=PIPELINE_LANGCHAIN)
        cr = get_chat_history(sid, pipeline=PIPELINE_CUSTOM)
        lg = get_chat_history(sid, pipeline=PIPELINE_LANGGRAPH)
        no_filter = get_chat_history(sid, pipeline=None)

        # Isolation: each filtered set contains exactly its own messages,
        # nothing from the other two pipelines.
        ok_lc = {m["content"] for m in lc} == {"LC-q1", "LC-a1"}
        ok_cr = {m["content"] for m in cr} == {"CR-q1", "CR-a1"}
        ok_lg = {m["content"] for m in lg} == {"LG-q1", "LG-a1"}
        # When pipeline=None, no filtering (all three).
        ok_all = {m["content"] for m in no_filter} == {
            "LC-q1", "LC-a1", "CR-q1", "CR-a1", "LG-q1", "LG-a1"
        }

        print(f"langchain -> {sorted(m['content'] for m in lc)} (ok={ok_lc})")
        print(f"custom    -> {sorted(m['content'] for m in cr)} (ok={ok_cr})")
        print(f"langgraph -> {sorted(m['content'] for m in lg)} (ok={ok_lg})")
        print(f"no filter -> {sorted(m['content'] for m in no_filter)} (ok={ok_all})")

        all_ok = ok_lc and ok_cr and ok_lg and ok_all
        print(f"\nIsolation: {'OK' if all_ok else 'FAIL'}")
        return 0 if all_ok else 1
    finally:
        n = db["conversations"].delete_many({"session_id": sid}).deleted_count
        print(f"cleanup: removed {n} test rows")


if __name__ == "__main__":
    sys.exit(main())
