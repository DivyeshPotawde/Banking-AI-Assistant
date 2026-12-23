"""Regression smoke — existing LangChain and Custom RAG pipelines.

Verifies that the additive changes needed for LangGraph (optional
`op_id` kwarg on auth_service functions, `turn_id` kwarg on
`save_message`, PIPELINE_LANGGRAPH constant) did not break the two
pre-existing pipelines.

Covers:
  - LangChain pipeline: unauthenticated FAQ (same path Streamlit takes).
  - Custom RAG pipeline: unauthenticated FAQ (same path).
  - `request_cheque_book` works WITHOUT op_id (legacy caller path).
  - `schedule_appointment` works WITHOUT op_id (legacy caller path).
  - `save_message` works WITHOUT turn_id (legacy caller path).

Cleans up every write it makes.
"""

from __future__ import annotations

import sys
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.chatbot.chat_history import PIPELINE_LANGCHAIN, PIPELINE_CUSTOM, save_message
from app.chatbot.unified_chatbot import get_chatbot_response
from app.custom_rag.rag_pipeline import get_response as custom_get_response
from app.database.mongodb import db
from app.services.auth_service import request_cheque_book, schedule_appointment

RESULTS: list[tuple[str, bool, str]] = []
CLEANUP_OP_IDS: list[str] = []
CLEANUP_REQUEST_IDS: list[str] = []
CLEANUP_APPOINTMENT_IDS: list[str] = []
CLEANUP_SESSION_IDS: list[str] = []


def _ascii(s: str) -> str:
    if not isinstance(s, str):
        s = str(s)
    return s.encode("ascii", errors="replace").decode("ascii")


def record(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, ok, note))
    tag = "[OK]  " if ok else "[FAIL]"
    print(_ascii(f"{tag} {name}  {note}"))


# ------------------------------------------------------------------

def test_langchain_faq() -> None:
    sid = f"regress-lc-{uuid.uuid4().hex[:8]}"
    CLEANUP_SESSION_IDS.append(sid)
    try:
        answer = get_chatbot_response(
            "what is NEFT",
            sid,
            account_number=None,
            customer_accounts=None,
        )
        ok = isinstance(answer, str) and len(answer) > 20
        record(
            "LangChain unified_chatbot still answers FAQ",
            ok,
            f"len={len(answer or '')}",
        )
    except Exception:
        traceback.print_exc()
        record("LangChain pipeline", False, "exception")


def test_custom_rag_faq() -> None:
    sid = f"regress-cr-{uuid.uuid4().hex[:8]}"
    CLEANUP_SESSION_IDS.append(sid)
    try:
        answer = custom_get_response(
            "what is RTGS",
            sid,
            account_number=None,
            customer_accounts=None,
            conversation_history=[],
        )
        ok = isinstance(answer, str) and len(answer) > 20
        record(
            "Custom RAG get_response still answers FAQ",
            ok,
            f"len={len(answer or '')}",
        )
    except Exception:
        traceback.print_exc()
        record("Custom RAG pipeline", False, "exception")


# ------------------------------------------------------------------

def test_request_cheque_book_without_op_id() -> None:
    # Pick any seeded account; we insert and immediately delete.
    acc = db["accounts"].find_one({}, {"account_number": 1})
    if not acc:
        record("cheque_requests legacy path", False, "no seed account")
        return
    try:
        created = request_cheque_book(acc["account_number"], 25)
        if created and created.get("request_id"):
            CLEANUP_REQUEST_IDS.append(created["request_id"])
            # The legacy insert should NOT carry an op_id.
            row = db["cheque_requests"].find_one(
                {"request_id": created["request_id"]}, {"_id": 0}
            )
            has_opid = "op_id" in row
            record(
                "request_cheque_book() still works without op_id",
                not has_opid,
                f"row has op_id? {has_opid}",
            )
        else:
            record("request_cheque_book() returned None", False)
    except Exception:
        traceback.print_exc()
        record("request_cheque_book legacy path", False, "exception")


def test_schedule_appointment_without_op_id() -> None:
    acc = db["accounts"].find_one({}, {"account_number": 1})
    if not acc:
        record("appointments legacy path", False, "no seed account")
        return
    # Pick a weekday tomorrow (well within the booking window).
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    d = today + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    try:
        appt = schedule_appointment(
            acc["account_number"],
            "Pune - Koregaon Park Branch",
            d,
            "10:00 AM",
            "regression legacy test",
        )
        if appt and appt.get("appointment_id"):
            CLEANUP_APPOINTMENT_IDS.append(appt["appointment_id"])
            row = db["appointments"].find_one(
                {"appointment_id": appt["appointment_id"]}, {"_id": 0}
            )
            has_opid = "op_id" in row
            record(
                "schedule_appointment() still works without op_id",
                not has_opid,
                f"row has op_id? {has_opid}",
            )
        else:
            record("schedule_appointment() returned None", False)
    except Exception:
        traceback.print_exc()
        record("schedule_appointment legacy path", False, "exception")


def test_save_message_without_turn_id() -> None:
    sid = f"regress-msg-{uuid.uuid4().hex[:8]}"
    CLEANUP_SESSION_IDS.append(sid)
    try:
        save_message(sid, "user", "regression test msg", None, pipeline=PIPELINE_LANGCHAIN)
        row = db["conversations"].find_one(
            {"session_id": sid}, {"_id": 0}
        )
        has_turn = row and "turn_id" in row
        ok = row is not None and not has_turn
        record(
            "save_message() legacy path still writes without turn_id",
            ok,
            f"row_present={row is not None}, has_turn_id={bool(has_turn)}",
        )
    except Exception:
        traceback.print_exc()
        record("save_message legacy path", False, "exception")


# ------------------------------------------------------------------

def cleanup() -> None:
    if CLEANUP_REQUEST_IDS:
        n = db["cheque_requests"].delete_many(
            {"request_id": {"$in": CLEANUP_REQUEST_IDS}}
        ).deleted_count
        print(f"cleanup: cheque_requests {n}")
    if CLEANUP_APPOINTMENT_IDS:
        n = db["appointments"].delete_many(
            {"appointment_id": {"$in": CLEANUP_APPOINTMENT_IDS}}
        ).deleted_count
        print(f"cleanup: appointments {n}")
    if CLEANUP_SESSION_IDS:
        n = db["conversations"].delete_many(
            {"session_id": {"$in": CLEANUP_SESSION_IDS}}
        ).deleted_count
        print(f"cleanup: conversations {n}")


def main() -> int:
    print("--- Regression tests for existing pipelines ---\n")
    test_langchain_faq()
    test_custom_rag_faq()
    test_request_cheque_book_without_op_id()
    test_schedule_appointment_without_op_id()
    test_save_message_without_turn_id()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\n--- {passed}/{total} regression tests passed ---")
    cleanup()
    return 0 if passed == total else 1


if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
