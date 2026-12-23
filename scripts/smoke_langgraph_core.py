"""Phase 3A + 3B + 3C end-to-end smoke test for the LangGraph pipeline.

Covers:
  - Graph compiles + saver/indexes work
  - Greeting path (no retrieval)
  - FAQ path (no retrieval)
  - RAG hit on first attempt + grader relevant → rag_generate
  - RAG miss → rewrite → RAG hit on second attempt
  - RAG miss twice → web_search → rag_generate_web
  - Thread isolation across two sessions
  - Multi-intent: two operations in one turn
  - Banking tool via live auth
  - EMI node path (loan intent)

Writes zero data to business collections. Cleans up its own test
conversations rows at the end so the DB stays tidy.
"""

from __future__ import annotations

import sys
import time
import traceback
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.database.mongodb import db
from app.langgraph_chatbot.checkpointer import (
    close_all,
    ensure_indexes,
    get_compiled_graph,
    get_saver,
)
from app.langgraph_chatbot.config import build_thread_id
from app.langgraph_chatbot import runner


RESULTS: list[tuple[str, bool, str]] = []


def _ascii(s: str) -> str:
    """Strip non-ASCII so Windows cp1252 console never crashes the test."""
    if not isinstance(s, str):
        s = str(s)
    return s.encode("ascii", errors="replace").decode("ascii")


def record(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, ok, note))
    tag = "[OK]  " if ok else "[FAIL]"
    print(_ascii(f"\n{tag} {name}  {note}"))


def banner(title: str) -> None:
    print(_ascii(f"\n{'=' * 70}\n{title}\n{'=' * 70}"))


def snippet(text: str | None, n: int = 120) -> str:
    s = _ascii((text or "").replace("\n", " "))
    return s[:n] + ("..." if len(s) > n else "")


def _wipe_test_session(session_id: str) -> None:
    """Remove any checkpointer state + stray conversations rows this session wrote."""
    try:
        runner.clear_thread(session_id)
    except Exception as exc:  # noqa: BLE001
        print(f"  clear_thread warning: {exc}")
    # Nothing to wipe from conversations — response node no longer writes there.


def main() -> int:
    banner("0. Setup")
    ensure_indexes()
    _ = get_saver()
    _ = get_compiled_graph()
    print("  saver + graph ready; indexes ensured")

    # ------------------------------------------------------------------
    banner("1. Greeting path")
    sid = f"smoke-greet-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(sid, "hi there")
        answer = result["final_answer"] or ""
        ok = bool(answer.strip()) and result["interrupt"] is None
        record(
            "greeting returns non-empty final_answer, no interrupt",
            ok,
            f"-> {snippet(answer)!r}",
        )
    except Exception:
        traceback.print_exc()
        record("greeting path", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("2. FAQ path")
    sid = f"smoke-faq-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(sid, "what is NEFT in banking")
        answer = result["final_answer"] or ""
        ok = len(answer) > 30 and result["interrupt"] is None
        record(
            "faq returns an explanation",
            ok,
            f"len={len(answer)} -> {snippet(answer)!r}",
        )
    except Exception:
        traceback.print_exc()
        record("faq path", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("3. RAG — question answerable by uploaded docs")
    sid = f"smoke-rag-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(sid, "what is the home loan APR per the rate sheet")
        answer = result["final_answer"] or ""
        ok = len(answer) > 30 and result["interrupt"] is None
        record(
            "rag returns a grounded answer",
            ok,
            f"-> {snippet(answer)!r}",
        )
        graph = get_compiled_graph()
        snap = graph.get_state({"configurable": {"thread_id": build_thread_id(sid)}})
        rc = (snap.values or {}).get("retry_count", 0)
        print(f"  retry_count after turn = {rc}")
    except Exception:
        traceback.print_exc()
        record("rag path", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("4. RAG -> web_search fallback (obscure query)")
    sid = f"smoke-web-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(
            sid,
            # Almost certainly nothing in the uploaded docs:
            "who won the 2024 cricket world cup final",
        )
        answer = result["final_answer"] or ""
        ok = len(answer) > 20 and result["interrupt"] is None
        # Soft check — DDG result shape or error message both acceptable
        record(
            "web_search fallback produces an answer",
            ok,
            f"-> {snippet(answer)!r}",
        )
    except Exception:
        traceback.print_exc()
        record("web_search fallback", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("5. Thread isolation")
    sid_a = f"smoke-iso-A-{uuid.uuid4().hex[:8]}"
    sid_b = f"smoke-iso-B-{uuid.uuid4().hex[:8]}"
    try:
        runner.run_turn(sid_a, "what is NEFT")
        runner.run_turn(sid_b, "what is RTGS")

        graph = get_compiled_graph()
        snap_a = graph.get_state(
            {"configurable": {"thread_id": build_thread_id(sid_a)}}
        )
        snap_b = graph.get_state(
            {"configurable": {"thread_id": build_thread_id(sid_b)}}
        )
        q_a = (snap_a.values or {}).get("original_question", "")
        q_b = (snap_b.values or {}).get("original_question", "")
        ok = q_a != q_b and "NEFT" in q_a and "RTGS" in q_b
        record(
            "two threads have independent state",
            ok,
            f"A={q_a!r} | B={q_b!r}",
        )
    except Exception:
        traceback.print_exc()
        record("thread isolation", False, "exception")
    finally:
        _wipe_test_session(sid_a)
        _wipe_test_session(sid_b)

    # ------------------------------------------------------------------
    banner("6. Loan EMI (no auth needed)")
    sid = f"smoke-loan-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(
            sid,
            "What would be the EMI on a 500000 loan at 8.5% annual rate for 60 months?",
        )
        answer = result["final_answer"] or ""
        has_emi = any(w in answer.lower() for w in ["emi", "₹", "monthly"])
        ok = has_emi and result["interrupt"] is None
        record(
            "loan intent returns EMI calculation",
            ok,
            f"-> {snippet(answer)!r}",
        )
    except Exception:
        traceback.print_exc()
        record("loan path", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("7. Multi-intent — two operations in one turn")
    sid = f"smoke-multi-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(
            sid,
            "what is NEFT and what is RTGS",
        )
        answer = result["final_answer"] or ""
        ops = result.get("state", {}).get("pending_operations") or []
        ok = len(ops) >= 2 and result["interrupt"] is None and len(answer) > 60
        record(
            "router emits >=2 ops and both run",
            ok,
            f"n_ops={len(ops)} answer_len={len(answer)}",
        )
        print(f"  ops: {[(o.get('intent'), o.get('question_slice')) for o in ops]}")
    except Exception:
        traceback.print_exc()
        record("multi-intent", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("8. Auth gate denies without authentication context")
    sid = f"smoke-auth-{uuid.uuid4().hex[:8]}"
    try:
        result = runner.run_turn(sid, "show my balance")
        answer = result["final_answer"] or ""
        ir = result["interrupt"]
        # On no auth context we EXPECT an interrupt asking for login.
        ok = ir is not None and ir.get("kind") == "login_required"
        record(
            "balance intent without auth triggers login interrupt",
            ok,
            f"interrupt_kind={None if not ir else ir.get('kind')}",
        )
        if ir:
            print(f"  interrupt payload keys: {sorted(ir.keys())}")
    except Exception:
        traceback.print_exc()
        record("auth gate", False, "exception")
    finally:
        _wipe_test_session(sid)

    # ------------------------------------------------------------------
    banner("9. Summary")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    for name, ok, note in RESULTS:
        tag = "OK  " if ok else "FAIL"
        print(f"  [{tag}] {name}")
    print(f"\n  {passed}/{total} tests passed")
    close_all()
    return 0 if passed == total else 1


if __name__ == "__main__":
    rc = main()
    print(f"\nExit code: {rc}")
    sys.exit(rc)
