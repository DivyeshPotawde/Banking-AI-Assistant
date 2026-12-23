"""Central LLM router.

One ChatGroq call with ``with_structured_output`` produces a Pydantic
list of up to ``MAX_OPERATIONS_PER_TURN`` operations. The router's input
is deliberately minimal — no customer PII, no account numbers, no
balances, no authentication status — only the current question, trimmed
history, and the names of ingested documents.

Routing decisions that depend on auth/account state are enforced AFTER
the router by ``auth_gate`` and the tool nodes, which read non-LLM
state fields.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.langgraph_chatbot.config import (
    GROQ_API_KEY,
    LANGGRAPH_MODEL,
    MAX_OPERATIONS_PER_TURN,
)
from app.langgraph_chatbot.utils.history import format_history


IntentLiteral = Literal[
    "greeting",
    "faq",
    "rag",
    "web_search",
    "banking_tool",
    "loan",
    "cheque_book",
    "appointment",
    "fallback",
]

ToolLiteral = Literal[
    "check_balance",
    "view_account_details",
    "view_recent_transactions",
    "check_cheque_request_status",
]


class Operation(BaseModel):
    intent: IntentLiteral = Field(
        description="The user's intent for this slice of the request."
    )
    tool: Optional[ToolLiteral] = Field(
        default=None,
        description=(
            "When intent is 'banking_tool', the exact tool name. Null otherwise."
        ),
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extracted structured arguments for the node. Keys for loan "
            "intent: principal, annual_interest_rate, tenure_months. Keys "
            "for check_cheque_request_status: request_id."
        ),
    )
    question_slice: Optional[str] = Field(
        default=None,
        description=(
            "The sub-part of the user's utterance that this operation "
            "handles. Null if the whole utterance applies."
        ),
    )
    reason: str = Field(
        default="",
        description="One short sentence explaining the routing choice (for logs).",
    )


class RouteSchema(BaseModel):
    operations: list[Operation] = Field(
        default_factory=list,
        description=(
            "Ordered list of operations to run, up to 3. Order matters: "
            "they run sequentially and share context."
        ),
    )


SYSTEM_PROMPT = """You are a routing classifier for a Bank of America banking assistant.

For the user's latest message, decide which operation(s) to run. You may \
return 1 to 3 operations; order them the way the user naturally asked.

SCOPE OF THIS ASSISTANT:
This assistant ONLY helps with Bank of America banking, general banking \
concepts (NEFT, RTGS, UPI, Zelle, EMIs, KYC, etc.), the customer's own \
accounts, uploaded documents, branch appointments, cheque-book \
requests, and small-talk. Anything outside that — celebrities, sports, \
general knowledge, people, politics, weather, programming, other named \
banks — is OUT OF SCOPE and MUST be routed to "fallback".

INTENT OPTIONS:
- "greeting": pure hello / thanks / small-talk, no banking task.
- "faq": general banking concept, policy, or how-it-works question.
- "rag": question that could be answered by the uploaded BANKING \
documents. Do NOT choose "rag" for general-knowledge questions ("who is X", \
"describe Y", "what is cricket") even if they look like "about-a-thing" \
queries — those are out of scope.
- "web_search": current BANKING facts about Bank of America that are \
likely NOT in the uploaded documents (e.g. "who is the current BoA CEO", \
"latest BoA share price", "BoA branch count in Texas"). Do NOT choose \
"web_search" for non-banking topics.
- "banking_tool": user asks about their OWN account data (balance, \
details, transactions, cheque-book request status).
- "loan": user wants an EMI or loan payment calculation.
- "cheque_book": user wants to ORDER / REQUEST a new cheque book.
- "appointment": user wants to SCHEDULE / BOOK a branch appointment.
- "fallback": anything else — unclear OR not banking-related. "Describe \
<famous person>", "who won <sports event>", "weather in X", "write me a \
poem", "what is capital of Y", etc. ALL route to "fallback".

WHEN INTENT IS "banking_tool", set `tool` to one of:
check_balance | view_account_details | view_recent_transactions | \
check_cheque_request_status.

WHEN INTENT IS "loan", extract into `arguments`:
  principal (number), annual_interest_rate (number in %), tenure_months (integer).
Use null for anything the user did not mention.

WHEN INTENT IS "check_cheque_request_status", extract a UUID-like \
`request_id` into arguments if present.

CRITICAL RULES:
- Prefer "rag" over "faq" if the question could plausibly be answered \
by one of the ingested documents listed below.
- Prefer "faq" when it is a banking concept not tied to an uploaded doc.
- Do not invent arguments — use null for anything the user did not say.
- Keep `question_slice` short (one clause). Omit it if the whole \
message applies.

COMPOUND REQUEST SPLITTING (very important):
If the user asks about more than one topic in a single message, you MUST \
split into one Operation per topic. The `question_slice` of each Operation \
is the sub-phrase that handles that topic.

Examples (follow this style exactly):

User: "show my balance and explain NEFT"
-> Operation(intent="banking_tool", tool="check_balance", question_slice="show my balance")
-> Operation(intent="faq", question_slice="explain NEFT")

User: "what is NEFT and what is RTGS"
-> Operation(intent="faq", question_slice="what is NEFT")
-> Operation(intent="faq", question_slice="what is RTGS")

User: "explain Zelle, then order a cheque book"
-> Operation(intent="faq", question_slice="explain Zelle")
-> Operation(intent="cheque_book", question_slice="order a cheque book")

Only use ONE operation when the question has a single topic. Do NOT split \
a single question like "what is the home loan APR" into multiple ops.
"""


_cached_model = None


def _get_router_model():
    """Build or return the cached ChatGroq model with structured output."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model
    # Lazy import so test scripts that don't exercise routing don't pull
    # the langchain-groq wrapper.
    from langchain_groq import ChatGroq

    llm = ChatGroq(
        model=LANGGRAPH_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.0,
    )
    _cached_model = llm.with_structured_output(RouteSchema)
    return _cached_model


def _sources_hint() -> str:
    """Append ingested source names so the router can prefer 'rag'. Mirrors
    the hint produced by the existing custom_rag.intent_detector."""
    try:
        from app.custom_rag.vector_store import get_store as faiss_store

        faiss_sources = faiss_store().sources()
    except Exception:
        faiss_sources = []

    try:
        from app.rag.vector_store import get_vector_store as chroma_store

        peek = chroma_store()._collection.get(include=["metadatas"])
        chroma_sources = sorted({
            md.get("source") for md in (peek.get("metadatas") or [])
            if md and md.get("source")
        })
    except Exception:
        chroma_sources = []

    sources = sorted(set(faiss_sources) | set(chroma_sources))
    if not sources:
        return ""
    shown = sources[:20]
    tail = "" if len(sources) <= len(shown) else f"\n(... and {len(sources) - len(shown)} more)"
    lines = "\n".join(f"- {s}" for s in shown)
    return (
        "\n\nCurrently ingested documents / URLs (safe to route to 'rag'):\n"
        f"{lines}{tail}\n"
    )


import re as _re


_FALLBACK_BANKING_TOOL = _re.compile(
    r"\b(my\s+balance|balance\s+of\s+my|check\s+my\s+balance|"
    r"my\s+account\s+(?:details?|number|info)|"
    r"my\s+(?:recent|last)\s+transactions|"
    r"show\s+(?:me\s+)?my\s+(?:balance|transactions|account))\b",
    _re.IGNORECASE,
)

_FALLBACK_LOAN = _re.compile(
    r"\b(emi|loan\s+emi|calculate\s+emi|monthly\s+payment|"
    r"loan\s+payment|installment)\b",
    _re.IGNORECASE,
)

_FALLBACK_CHEQUE = _re.compile(
    r"\b(cheque\s*book|check\s*book|checkbook)\b",
    _re.IGNORECASE,
)

_FALLBACK_APPOINTMENT = _re.compile(
    r"\b(appointment|schedule.*(?:branch|visit)|visit.*branch|meet.*branch)\b",
    _re.IGNORECASE,
)

_FALLBACK_GREETING = _re.compile(
    r"^\s*(hi+|hello+|hey+|namaste|good\s+(morning|afternoon|evening|day)|"
    r"thanks|thank\s+you|thx)\b",
    _re.IGNORECASE,
)

# A tiny loan-arg extractor so even the fallback path fills the EMI inputs
# when they appear in the question. Keeps "EMI on 500000 at 8.5% for 60
# months" working end-to-end without the router.
_LOAN_PRINCIPAL = _re.compile(r"(?<![\d.])(\d{4,10})(?:\.\d+)?(?![\d.])")
_LOAN_RATE = _re.compile(r"(\d{1,2}(?:\.\d+)?)\s*%|(\d{1,2}(?:\.\d+)?)\s*(?:percent|pa|annual)")
_LOAN_TENURE = _re.compile(
    r"(\d{1,3})\s*(?:months?|mo\b)|(\d{1,2})\s*(?:years?|yrs?)",
    _re.IGNORECASE,
)


def _rescue_loan_args(text: str) -> dict:
    """Pull principal/rate/tenure out of the text with regex only.

    Only used when the router itself failed — the LLM path extracts
    structured output in the happy case.
    """
    args: dict[str, Any] = {}
    nums = [int(m.group(1)) for m in _LOAN_PRINCIPAL.finditer(text)]
    if nums:
        # Pick the largest number as the principal — rate and tenure
        # tend to be small integers; principal is at least 4 digits.
        args["principal"] = max(nums)
    m = _LOAN_RATE.search(text)
    if m:
        try:
            args["annual_interest_rate"] = float(m.group(1) or m.group(2))
        except (TypeError, ValueError):
            pass
    m = _LOAN_TENURE.search(text)
    if m:
        try:
            if m.group(1):
                args["tenure_months"] = int(m.group(1))
            elif m.group(2):
                args["tenure_months"] = int(m.group(2)) * 12
        except (TypeError, ValueError):
            pass
    return args


def _fallback_operations(question: str) -> list[dict[str, Any]]:
    """Degrade gracefully when the LLM router fails.

    First tries a few conservative regex rescues for intents that have
    user-visible side effects (balance lookup, EMI, cheque book,
    appointment, greeting). Only falls back to a plain FAQ operation
    for everything else — safer than refusing when Groq is rate-limited.
    """
    text = (question or "").strip()
    if not text:
        return [{
            "intent": "faq",
            "tool": None,
            "arguments": {},
            "question_slice": question,
            "reason": "router_failed_empty_question",
        }]

    if _FALLBACK_GREETING.match(text) and len(text.split()) <= 4:
        return [{
            "intent": "greeting",
            "tool": None,
            "arguments": {},
            "question_slice": question,
            "reason": "router_failed_rescue_greeting",
        }]

    if _FALLBACK_APPOINTMENT.search(text):
        return [{
            "intent": "appointment",
            "tool": None,
            "arguments": {},
            "question_slice": question,
            "reason": "router_failed_rescue_appointment",
        }]

    if _FALLBACK_CHEQUE.search(text):
        # "status" wording means the user wants the lookup tool,
        # not a new request. Reuse the LLM-side convention.
        if _re.search(r"\b(status|track|tracking)\b", text, _re.IGNORECASE):
            return [{
                "intent": "banking_tool",
                "tool": "check_cheque_request_status",
                "arguments": {},
                "question_slice": question,
                "reason": "router_failed_rescue_cheque_status",
            }]
        return [{
            "intent": "cheque_book",
            "tool": None,
            "arguments": {},
            "question_slice": question,
            "reason": "router_failed_rescue_cheque_request",
        }]

    if _FALLBACK_BANKING_TOOL.search(text):
        if _re.search(r"\btransactions?\b|\bstatement\b|\bpassbook\b", text, _re.IGNORECASE):
            tool = "view_recent_transactions"
        elif _re.search(r"\b(details?|info|number)\b", text, _re.IGNORECASE):
            tool = "view_account_details"
        else:
            tool = "check_balance"
        return [{
            "intent": "banking_tool",
            "tool": tool,
            "arguments": {},
            "question_slice": question,
            "reason": "router_failed_rescue_banking_tool",
        }]

    if _FALLBACK_LOAN.search(text):
        return [{
            "intent": "loan",
            "tool": None,
            "arguments": _rescue_loan_args(text),
            "question_slice": question,
            "reason": "router_failed_rescue_loan",
        }]

    return [{
        "intent": "faq",
        "tool": None,
        "arguments": {},
        "question_slice": question,
        "reason": "router_failed_fallback",
    }]


def route_question(
    question: str,
    history_messages: list | None,
) -> list[dict[str, Any]]:
    """Return a list of operation dicts for the given user turn.

    Pure, no side-effects: safe to call from a node or from a test.
    """
    if not question or not question.strip():
        return _fallback_operations(question or "")

    history_block = format_history(history_messages)
    user_prompt = (
        f"{history_block}Classify this user message into one to three "
        f"operations:\n{question}"
    )
    system_prompt = SYSTEM_PROMPT + _sources_hint()

    try:
        model = _get_router_model()
        parsed: RouteSchema = model.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        operations = [
            {
                "intent": op.intent,
                "tool": op.tool,
                "arguments": op.arguments or {},
                "question_slice": op.question_slice,
                "reason": op.reason,
            }
            for op in (parsed.operations or [])
        ]
    except Exception as exc:  # noqa: BLE001
        print(f"[router] structured output failed: {type(exc).__name__}: {exc}")
        return _fallback_operations(question)

    if not operations:
        return _fallback_operations(question)

    # Hard cap. Extras discarded with a log line.
    if len(operations) > MAX_OPERATIONS_PER_TURN:
        print(
            f"[router] LLM returned {len(operations)} ops, "
            f"truncating to {MAX_OPERATIONS_PER_TURN}"
        )
        operations = operations[:MAX_OPERATIONS_PER_TURN]

    return operations


def router_node(state: dict) -> dict:
    """Graph node wrapper around ``route_question``."""
    current_question = state.get("current_question") or state.get("original_question", "")
    history_messages = state.get("messages") or []
    operations = route_question(current_question, history_messages)
    return {
        "pending_operations": operations,
        "current_operation_index": 0,
        "intent": operations[0]["intent"] if operations else "fallback",
        "retry_count": 0,
    }


__all__ = ["router_node", "route_question", "RouteSchema", "Operation"]
