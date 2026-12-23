"""LLM-based intent classifier for the custom RAG pipeline.

Lives on its own, as the spec asked. Returns a structured dict:

    {
        "intent": "banking_tool" | "cheque_book_request" | "loan_calc"
                  | "rag" | "faq" | "smalltalk" | "out_of_scope",
        "tool":   "check_balance" | "view_account_details" |
                  "view_recent_transactions" | "check_cheque_request_status"
                  | None,
        "args":   { ... extracted numbers / ids ... },
        "confidence": 0.0 - 1.0
    }

A small rule-based fallback catches cases where the LLM returns malformed JSON.
"""

import json
import re
from typing import Any

from app.custom_rag.llm_client import chat_simple


INTENTS = {
    "banking_tool",
    "cheque_book_request",
    "appointment_request",
    "loan_calc",
    "rag",
    "faq",
    "smalltalk",
    "out_of_scope",
}

TOOLS = {
    "check_balance",
    "view_account_details",
    "view_recent_transactions",
    "check_cheque_request_status",
}


SYSTEM_PROMPT = """You are an intent classifier for a Bank of America banking assistant.

Classify the user's latest message into exactly ONE intent from this list:

- "banking_tool": user asks about their own balance, account details, recent transactions, or the status of a cheque-book request they already placed.
- "cheque_book_request": user wants to ORDER / REQUEST a new cheque book.
- "appointment_request": user wants to SCHEDULE / BOOK a branch appointment, or asks to visit / meet someone at a Bank of America branch.
- "loan_calc": user wants an EMI or loan calculation.
- "rag": user asks about an uploaded document (any subject).
- "faq": general Bank of America banking concept, policy, or how-it-works question.
- "smalltalk": greeting, thanks, acknowledgement.
- "out_of_scope": question unrelated to banking or uploaded documents.

If the intent is "banking_tool", also return a "tool" value from this exact list:
    check_balance | view_account_details | view_recent_transactions | check_cheque_request_status

If the intent is "loan_calc", extract into "args" any of these that the user supplied:
    principal (number), annual_interest_rate (number, in %), tenure_months (integer).
Use null for anything the user did not mention.

For "check_cheque_request_status", extract a UUID-like request_id into args.request_id if present.

Reply with ONLY a single JSON object. No prose, no code fences.

Schema:
{"intent": "<one_of_above>", "tool": "<tool_or_null>", "args": {}, "confidence": 0.0}
"""


def detect_intent(
    query: str,
    conversation_history: list[dict] | None = None,
) -> dict[str, Any]:
    system_prompt = SYSTEM_PROMPT + _sources_hint()
    user_prompt = _build_user_prompt(query, conversation_history)

    try:
        raw = chat_simple(system_prompt, user_prompt, temperature=0.0, max_tokens=256)
    except Exception:
        return _rule_fallback(query)

    parsed = _extract_json(raw)
    if parsed is None:
        return _rule_fallback(query)

    intent = parsed.get("intent")
    if intent not in INTENTS:
        return _rule_fallback(query)

    tool = parsed.get("tool")
    if tool is not None and tool not in TOOLS:
        tool = None

    args = parsed.get("args") or {}
    if not isinstance(args, dict):
        args = {}

    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5

    return {
        "intent": intent,
        "tool": tool,
        "args": args,
        "confidence": max(0.0, min(1.0, confidence)),
    }


# ---------------- helpers ----------------


def _sources_hint() -> str:
    """List currently-ingested sources so the classifier can prefer "rag".

    Without this, the model doesn't know a question like
    "what is the home loan APR" could be answered by an uploaded
    rate sheet, and routes it to "faq" which then hallucinates.
    """
    try:
        from app.custom_rag.vector_store import get_store

        sources = get_store().sources()
    except Exception:
        return ""

    if not sources:
        return ""

    # Cap the list so the prompt stays compact.
    shown = sources[:20]
    lines = "\n".join(f"- {s}" for s in shown)
    extra = ""
    if len(sources) > len(shown):
        extra = f"\n(... and {len(sources) - len(shown)} more)"
    return (
        "\n\nCurrently ingested documents / URLs:\n"
        f"{lines}{extra}\n"
        "If the user's question could plausibly be answered by any of "
        "these, prefer the \"rag\" intent even when the user does not "
        "explicitly mention the document."
    )


def _build_user_prompt(query: str, history: list[dict] | None) -> str:
    history_block = ""
    if history:
        tail = [m for m in history[-4:] if m.get("role") in ("user", "assistant")]
        if tail:
            rendered = "\n".join(
                f"{m['role']}: {str(m.get('content', ''))[:200]}"
                for m in tail
            )
            history_block = f"Recent conversation (for context only):\n{rendered}\n\n"
    return f"{history_block}Classify this user message:\n{query}"


def _extract_json(raw: str) -> dict | None:
    """LLMs sometimes wrap JSON in code fences — strip and parse first object."""
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _rule_fallback(query: str) -> dict[str, Any]:
    text = query.lower().strip()

    if len(text) < 40 and any(
        g in text for g in ["hi", "hello", "hey", "thanks", "thank you", "good morning", "good evening"]
    ):
        return {"intent": "smalltalk", "tool": None, "args": {}, "confidence": 0.5}

    if "balance" in text:
        return {"intent": "banking_tool", "tool": "check_balance", "args": {}, "confidence": 0.4}

    if "transaction" in text or "statement" in text or "passbook" in text:
        return {
            "intent": "banking_tool",
            "tool": "view_recent_transactions",
            "args": {},
            "confidence": 0.4,
        }

    if "account" in text and any(w in text for w in ["detail", "info", "number"]):
        return {
            "intent": "banking_tool",
            "tool": "view_account_details",
            "args": {},
            "confidence": 0.4,
        }

    if "cheque" in text or "check book" in text or "checkbook" in text:
        if any(w in text for w in ["status", "track", "tracking"]):
            uuid_match = re.search(
                r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                query,
            )
            args = {"request_id": uuid_match.group(0)} if uuid_match else {}
            return {
                "intent": "banking_tool",
                "tool": "check_cheque_request_status",
                "args": args,
                "confidence": 0.5,
            }
        if any(w in text for w in ["request", "order", "apply", "need", "want", "get"]):
            return {
                "intent": "cheque_book_request",
                "tool": None,
                "args": {},
                "confidence": 0.5,
            }

    if "appointment" in text or "meeting" in text or (
        "visit" in text and "branch" in text
    ) or ("book" in text and "branch" in text):
        return {
            "intent": "appointment_request",
            "tool": None,
            "args": {},
            "confidence": 0.5,
        }

    if "emi" in text or "loan" in text:
        return {"intent": "loan_calc", "tool": None, "args": {}, "confidence": 0.4}

    return {"intent": "faq", "tool": None, "args": {}, "confidence": 0.3}
