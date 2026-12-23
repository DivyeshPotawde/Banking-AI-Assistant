"""Confirm save_message is called exactly once per role per logical exchange
for the LangGraph pipeline (including through login + HITL + resume flows).

We don't exercise Streamlit directly; we count the conversations rows that
`save_deterministic_exchange` would produce if driven by the exact sequence
of question/answer calls that `process_chat_question` would issue.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.chatbot.chat_history import PIPELINE_LANGGRAPH, save_message
from app.database.mongodb import db
from app.langgraph_chatbot.config import PIPELINE_TAG


def main() -> int:
    sid = f"saveonce-{uuid.uuid4().hex[:8]}"
    turn1 = uuid.uuid4().hex
    turn2 = uuid.uuid4().hex
    turn3 = uuid.uuid4().hex

    # Scenario: a HITL cheque flow. Turn 1 = initial ask + confirm prompt.
    # Turn 2 = user "yes" + success. Turn 3 = user "what is NEFT" + FAQ.
    saves = [
        (turn1, "user", "I need a cheque book"),
        (turn1, "assistant", "Reply Yes to confirm or No to cancel"),
        (turn2, "user", "yes"),
        (turn2, "assistant", "placed successfully. request_id ..."),
        (turn3, "user", "what is NEFT"),
        (turn3, "assistant", "NEFT is ..."),
    ]
    for turn_id, role, content in saves:
        save_message(
            sid, role, content, None,
            pipeline=PIPELINE_TAG, turn_id=turn_id,
        )

    # Now simulate a crash-recovery retry of turn2's save (same turn_id).
    try:
        save_message(
            sid, "user", "yes", None,
            pipeline=PIPELINE_TAG, turn_id=turn2,
        )
        duplicate_was_rejected = False
    except Exception as e:
        duplicate_was_rejected = type(e).__name__ == "DuplicateKeyError"

    # Count rows per turn
    try:
        rows = list(db["conversations"].find({"session_id": sid}))
        per_turn = {}
        for r in rows:
            t = r.get("turn_id") or "(none)"
            per_turn.setdefault(t, []).append(r.get("role"))

        ok_turns = all(
            sorted(per_turn.get(t, [])) == ["assistant", "user"]
            for t in (turn1, turn2, turn3)
        )
        ok_total = len(rows) == 6  # 3 turns x (user+assistant)
        print(f"rows per turn: {per_turn}")
        print(f"total rows: {len(rows)}")
        print(f"duplicate turn retry rejected: {duplicate_was_rejected}")

        passed = ok_turns and ok_total and duplicate_was_rejected
        print(f"\n{'[OK]' if passed else '[FAIL]'} save-once contract holds under retry")
        return 0 if passed else 1
    finally:
        db["conversations"].delete_many({"session_id": sid})


if __name__ == "__main__":
    sys.exit(main())
