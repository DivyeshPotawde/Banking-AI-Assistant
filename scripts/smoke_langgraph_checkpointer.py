"""Phase 0 smoke test for langgraph-checkpoint-mongodb.

Objectives:
  1. Confirm we can construct a MongoDBSaver against the existing cluster.
  2. Build a trivial StateGraph, compile with the saver, invoke twice with
     the same thread_id, and confirm state persists across invocations.
  3. Confirm thread isolation.
  4. Confirm interrupt + Command(resume=...) round-trip works.
  5. Clean up smoke-test collections at the end so the DB stays tidy.

If anything fails, print the traceback and exit non-zero so we do NOT
silently proceed to node implementation.
"""
from __future__ import annotations

import sys
import traceback
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Module-level imports so Annotated forward refs resolve on Python 3.13.
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage

from app.config import DATABASE_NAME, MONGODB_URI


SMOKE_CHECKPOINT_COL = "_smoke_lg_checkpoints"
SMOKE_WRITES_COL = "_smoke_lg_writes"


# -----------------------------------------------------------------------------
# Trivial state for persistence / isolation tests
# -----------------------------------------------------------------------------

class CounterState(TypedDict):
    counter: int
    messages: Annotated[list, add_messages]


def bump(state: CounterState):
    new_counter = int(state.get("counter", 0)) + 1
    return {
        "counter": new_counter,
        "messages": [AIMessage(content=f"bump -> {new_counter}")],
    }


# -----------------------------------------------------------------------------
# HITL state for interrupt/resume test
# -----------------------------------------------------------------------------

class HitlState(TypedDict):
    step: str
    approval: str
    messages: Annotated[list, add_messages]


def propose(state: HitlState):
    return {"step": "proposed", "messages": [AIMessage("proposal made")]}


def await_approval(state: HitlState):
    decision = interrupt({"ask": "approve?"})
    return {"approval": str(decision), "step": "resumed"}


def finalize(state: HitlState):
    return {
        "step": "done",
        "messages": [AIMessage(f"final: {state['approval']}")],
    }


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n=== {title} ===")


def cleanup():
    """Drop the smoke test collections unconditionally."""
    try:
        from pymongo import MongoClient
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
        db = client[DATABASE_NAME]
        for col in [SMOKE_CHECKPOINT_COL, SMOKE_WRITES_COL]:
            if col in db.list_collection_names():
                db.drop_collection(col)
                print(f"  dropped {col}")
        client.close()
    except Exception as e:
        print(f"  cleanup warning: {type(e).__name__}: {e}")


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main() -> int:
    section("1. Imports")
    print("  all imports OK")

    section("2. MongoDBSaver construction")
    try:
        saver_ctx = MongoDBSaver.from_conn_string(
            MONGODB_URI,
            db_name=DATABASE_NAME,
            checkpoint_collection_name=SMOKE_CHECKPOINT_COL,
            writes_collection_name=SMOKE_WRITES_COL,
        )
        saver = saver_ctx.__enter__()
    except Exception:
        traceback.print_exc()
        return 2
    print(f"  saver type: {type(saver).__name__}")

    try:
        # -----------------------------------------------------------
        section("3. Build & compile counter graph")
        counter_builder = StateGraph(CounterState)
        counter_builder.add_node("bump", bump)
        counter_builder.add_edge(START, "bump")
        counter_builder.add_edge("bump", END)
        counter_graph = counter_builder.compile(checkpointer=saver)
        print("  compiled OK")

        # -----------------------------------------------------------
        section("4. State persistence across invocations (same thread_id)")
        thread_id = f"smoke-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        print(f"  thread_id = {thread_id}")

        r1 = counter_graph.invoke(
            {"counter": 0, "messages": [HumanMessage("first")]},
            config=config,
        )
        print(f"  invoke #1 -> counter={r1['counter']}, msgs={len(r1['messages'])}")

        r2 = counter_graph.invoke(
            {"messages": [HumanMessage("second")]},
            config=config,
        )
        print(f"  invoke #2 -> counter={r2['counter']}, msgs={len(r2['messages'])}")

        assert r1["counter"] == 1, f"expected 1, got {r1['counter']}"
        assert r2["counter"] == 2, f"expected 2, got {r2['counter']}"
        assert len(r2["messages"]) >= 3, (
            f"expected >=3 accumulated messages, got {len(r2['messages'])}"
        )

        # -----------------------------------------------------------
        section("5. Snapshot via get_state")
        snap = counter_graph.get_state(config)
        print(f"  snapshot counter = {snap.values.get('counter')}")
        assert snap.values.get("counter") == 2

        # -----------------------------------------------------------
        section("6. Thread isolation")
        other_thread = f"smoke-{uuid.uuid4().hex[:8]}"
        other_cfg = {"configurable": {"thread_id": other_thread}}
        r3 = counter_graph.invoke(
            {"counter": 0, "messages": [HumanMessage("isolated")]},
            config=other_cfg,
        )
        print(f"  thread {other_thread} -> counter={r3['counter']}")
        assert r3["counter"] == 1, "new thread should start fresh"

        # -----------------------------------------------------------
        section("7. interrupt + Command(resume=...)")
        hitl_builder = StateGraph(HitlState)
        hitl_builder.add_node("propose", propose)
        hitl_builder.add_node("await_approval", await_approval)
        hitl_builder.add_node("finalize", finalize)
        hitl_builder.add_edge(START, "propose")
        hitl_builder.add_edge("propose", "await_approval")
        hitl_builder.add_edge("await_approval", "finalize")
        hitl_builder.add_edge("finalize", END)
        hitl_graph = hitl_builder.compile(checkpointer=saver)

        hitl_thread = f"smoke-hitl-{uuid.uuid4().hex[:8]}"
        hitl_cfg = {"configurable": {"thread_id": hitl_thread}}

        first = hitl_graph.invoke(
            {"step": "start", "approval": "", "messages": []},
            config=hitl_cfg,
        )
        print(f"  pre-interrupt step={first.get('step')}")

        snap2 = hitl_graph.get_state(hitl_cfg)
        pending = [t for t in snap2.tasks if t.interrupts]
        assert pending, "expected an interrupt to be recorded"
        interrupt_val = pending[0].interrupts[0].value
        print(f"  interrupt value = {interrupt_val!r}")

        resumed = hitl_graph.invoke(
            Command(resume="approved"), config=hitl_cfg,
        )
        print(f"  resumed step={resumed.get('step')}, approval={resumed.get('approval')}")
        assert resumed["step"] == "done"
        assert resumed["approval"] == "approved"

        # -----------------------------------------------------------
        section("8. Verification summary")
        print("  [OK] saver construction")
        print("  [OK] compile graph with checkpointer")
        print("  [OK] state persists across invokes on same thread")
        print("  [OK] threads isolated")
        print("  [OK] interrupt + Command(resume=...) round-trip")

        return 0

    except Exception:
        traceback.print_exc()
        return 3
    finally:
        try:
            saver_ctx.__exit__(None, None, None)
        except Exception:
            pass
        section("9. Cleanup smoke collections")
        cleanup()


if __name__ == "__main__":
    rc = main()
    print(f"\nExit code: {rc}")
    sys.exit(rc)
