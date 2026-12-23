"""Custom RAG orchestrator — ingest and chat entry points.

Shape of the chat side:

    user question ──► intent_detector ──► one of:
                                            • banking tool  → tools.banking
                                            • cheque book   → UI deterministic flow
                                            • loan calc     → tools.loan
                                            • rag           → retriever + LLM
                                            • faq           → tools.faq
                                            • smalltalk     → LLM small reply
                                            • out_of_scope  → refusal

Single-hop by design, as agreed. The LangChain pipeline still handles
multi-hop via its agent loop.
"""

from pathlib import Path
from urllib.parse import urlparse

from app.custom_rag.chunking.splitter import split_documents
from app.custom_rag.ingestion.loader import load_source
from app.custom_rag.intent_detector import detect_intent
from app.custom_rag.llm_client import chat_simple
from app.custom_rag.retriever import CustomRetriever
from app.custom_rag.tools.banking import execute_tool
from app.custom_rag.tools.faq import answer_faq
from app.custom_rag.tools.loan import calculate_emi
from app.custom_rag.vector_store import get_store


REFUSAL = (
    "I'm sorry, I can only assist with banking-related questions, "
    "uploaded documents, and supported account services."
)
NO_DOCS = (
    "I could not find relevant information about this question "
    "in the uploaded documents."
)
CHEQUE_BOOK_SIGNAL = "__REQUEST_CHEQUE_BOOK__"
APPOINTMENT_SIGNAL = "__SCHEDULE_APPOINTMENT__"


# ============================================================
# INGESTION
# ============================================================

def ingest_source(
    source: str,
    strategy: str = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> dict:
    """Ingest a local file path or an http(s) URL into the FAISS store."""
    documents = load_source(source)
    if not documents:
        return {
            "source_name": _source_name(source),
            "page_count": 0,
            "chunk_count": 0,
        }

    source_name = _source_name(source)
    for doc in documents:
        doc.metadata.setdefault("source", source_name)
        # Normalise to the canonical source name for replace_by_source.
        doc.metadata["source"] = source_name

    chunks = split_documents(
        documents,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    for chunk in chunks:
        chunk.metadata["source"] = source_name
        chunk.metadata["chunking_strategy"] = strategy
        chunk.metadata["chunk_size"] = int(chunk_size)
        chunk.metadata["chunk_overlap"] = int(chunk_overlap)

    added = get_store().replace_by_source(chunks, source=source_name)

    return {
        "source_name": source_name,
        "page_count": len(documents),
        "chunk_count": added,
    }


_re = __import__("re")
_ACCOUNT_NUM_RE = _re.compile(r"\b\d{10,16}\b")
_ACCOUNT_TYPE_RE = _re.compile(r"\b(savings|current|salary)\b", _re.IGNORECASE)


def _mentioned_account_numbers(text: str) -> list[str]:
    """Pull out 10-16 digit number sequences that look like account numbers."""
    if not text:
        return []
    return _ACCOUNT_NUM_RE.findall(text)


def _resolve_target_account(
    question: str,
    default_account: str,
    customer_accounts: list[dict] | None,
) -> str:
    """Pick which of the customer's accounts the question is about.

    Looks for 'savings', 'current', or 'salary' in the question. If found,
    returns that account's number. Otherwise returns the currently
    selected account.
    """
    if not customer_accounts:
        return default_account
    match = _ACCOUNT_TYPE_RE.search(question or "")
    if not match:
        return default_account
    requested = match.group(1).lower()
    for acc in customer_accounts:
        if (acc.get("account_type") or "").lower() == requested:
            return acc["account_number"]
    return default_account


def _source_name(source: str) -> str:
    if source.startswith(("http://", "https://")):
        parsed = urlparse(source)
        name = (parsed.netloc + parsed.path).rstrip("/")
        return name or source
    return Path(source).name


def delete_source(source_name: str, delete_upload_file: bool = True) -> dict:
    """Remove a source completely: FAISS chunks + Mongo registry + raw file.

    Returns a summary dict so the UI can report what happened.
    """
    # Lazy import so this module stays lightweight at import time.
    from app.database.mongodb import db

    # 1. Look up the registry row first, so we know whether there's a raw
    #    file on disk and what its display name is.
    record = db.documents_custom.find_one({"source_name": source_name})

    # 2. Drop every chunk with this source from the FAISS index.
    chunks_removed = get_store().delete_by_source(source_name)

    # 3. Remove the Mongo registry row.
    mongo_result = db.documents_custom.delete_one({"source_name": source_name})
    metadata_removed = mongo_result.deleted_count > 0

    # 4. Remove the raw uploaded file, if this was a file ingest.
    file_removed = False
    if delete_upload_file and record and record.get("source_type") == "file":
        upload_dir = (
            Path(__file__).resolve().parent.parent.parent
            / "storage"
            / "uploads_custom"
        )
        candidate = upload_dir / (
            record.get("display_name") or record.get("source_name") or ""
        )
        try:
            if candidate.is_file():
                candidate.unlink()
                file_removed = True
        except OSError:
            pass

    return {
        "source_name": source_name,
        "chunks_removed": int(chunks_removed),
        "metadata_removed": metadata_removed,
        "file_removed": file_removed,
    }


# ============================================================
# CHAT
# ============================================================

def get_response(
    question: str,
    session_id: str,
    account_number: str | None = None,
    customer_accounts: list[dict] | None = None,
    conversation_history: list[dict] | None = None,
    retrieval_strategy: str = "mmr",
) -> str:
    """Route one user turn through the custom pipeline and return the answer."""

    intent_result = detect_intent(question, conversation_history)
    intent = intent_result["intent"]
    tool = intent_result.get("tool")
    args = intent_result.get("args", {}) or {}

    if intent == "smalltalk":
        return _smalltalk(question, conversation_history)

    if intent == "out_of_scope":
        return REFUSAL

    if intent == "banking_tool":
        if not account_number:
            return (
                "Please verify your mobile number and OTP first so I can "
                "access your personal account information."
            )

        # Route to whichever of the customer's accounts the question is
        # about — Savings / Current / Salary if mentioned by name, else
        # fall back to the currently selected account.
        target_account = _resolve_target_account(
            question, account_number, customer_accounts
        )

        tool_name = tool or "check_balance"
        tool_result = execute_tool(tool_name, session_id, target_account, args)

        # If the user typed a literal account number that belongs to
        # someone else, be explicit that we can only read their own.
        own_numbers = {
            acc.get("account_number")
            for acc in (customer_accounts or [])
        }
        own_numbers.add(account_number)
        mentioned_numbers = _mentioned_account_numbers(question)
        foreign = [a for a in mentioned_numbers if a not in own_numbers]
        if foreign:
            return (
                "Note: For your security I can only access accounts that "
                "belong to you. I cannot access account "
                f"{foreign[0]}.\n\n{tool_result}"
            )
        return tool_result

    if intent == "cheque_book_request":
        # Hand control back to the UI's deterministic confirmation flow.
        return CHEQUE_BOOK_SIGNAL

    if intent == "appointment_request":
        # UI picks a branch and schedules via auth_service.schedule_appointment.
        return APPOINTMENT_SIGNAL

    if intent == "loan_calc":
        principal = args.get("principal")
        rate = args.get("annual_interest_rate")
        tenure = args.get("tenure_months")
        if principal is None or rate is None or tenure is None:
            return (
                "To calculate an EMI I need three numbers: loan amount, "
                "annual interest rate (in %), and tenure in months. "
                "Please share all three."
            )
        try:
            return calculate_emi(float(principal), float(rate), int(tenure))
        except (TypeError, ValueError):
            return (
                "I couldn't parse those numbers. Please provide the loan "
                "amount, annual interest rate (%), and tenure in months."
            )

    # For "rag", "faq", and any unclassified intent: try retrieving from
    # uploaded documents first; only fall through to the general FAQ chain
    # when the vector store has nothing sufficiently relevant.
    #
    # "rag" is permissive — any match above the retriever's threshold counts.
    # "faq" is stricter — only override when a chunk is clearly on-topic,
    # so unrelated FAQ questions don't get force-answered from the docs.
    min_score = 0.20 if intent == "rag" else 0.35
    rag_answer = _try_rag(
        question,
        retrieval_strategy,
        min_score=min_score,
        history=conversation_history,
    )
    if rag_answer is not None:
        return rag_answer

    if intent == "rag":
        return NO_DOCS

    # Default → FAQ
    return answer_faq(question, conversation_history)


# ---------------- internals ----------------

def _format_history(history: list[dict] | None) -> str:
    """Render the last few turns as plain text, or '' if nothing useful.

    Used so every LLM-powered branch (RAG, FAQ, smalltalk) can read the
    most recent conversation and interpret pronouns / follow-ups
    correctly.
    """
    if not history:
        return ""
    tail = [
        m for m in history[-6:]
        if m.get("role") in ("user", "assistant")
        and (m.get("content") or "").strip()
    ]
    if not tail:
        return ""
    rendered = "\n".join(
        f"{m['role']}: {str(m.get('content', ''))[:600]}" for m in tail
    )
    return f"PREVIOUS CONVERSATION:\n{rendered}\n\n"


def _smalltalk(question: str, history: list[dict] | None = None) -> str:
    system = (
        "You are the Bank of America banking assistant. Respond to greetings "
        "and small talk briefly and warmly. Do not provide any account "
        "details or make up banking information. If PREVIOUS CONVERSATION "
        "is supplied, acknowledge any ongoing topic naturally."
    )
    history_block = _format_history(history)
    user_msg = f"{history_block}Current message:\n{question}" if history_block else question
    return chat_simple(system, user_msg, temperature=0.5, max_tokens=120)


def _try_rag(
    question: str,
    retrieval_strategy: str,
    min_score: float,
    history: list[dict] | None = None,
) -> str | None:
    """Attempt a RAG answer. Return None when no sufficiently relevant docs.

    `min_score` controls the confidence floor on the top retrieved chunk's
    cosine similarity. When below it, the caller can fall back to FAQ.
    """
    retriever = CustomRetriever(
        strategy=retrieval_strategy,
        k=5,
        score_threshold=0.2,
        fetch_k=20,
        lambda_mult=0.5,
    )
    docs = retriever.retrieve(question)
    if not docs:
        return None

    top_score = max(
        float(d.metadata.get("relevance_score", 0.0) or 0.0) for d in docs
    )
    if top_score < min_score:
        return None

    context_blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        section = doc.metadata.get("section")
        header = f"Source: {source} (page {page})"
        if section:
            header += f" — section: {section}"
        context_blocks.append(f"{header}\n{doc.page_content}")

    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You answer strictly from the supplied document context. "
        "If the answer is not there, clearly say so. Cite source "
        "filename and page when relevant. If PREVIOUS CONVERSATION is "
        "supplied, treat the current question as a follow-up — resolve "
        "pronouns and short requests (e.g. 'add 2 more points', "
        "'explain further') against the latest answer, but still only "
        "use facts from the CONTEXT section below."
    )
    history_block = _format_history(history)
    user_prompt = (
        "STRICT RULES:\n"
        "1. The uploaded documents can be about ANY subject.\n"
        "2. Answer using ONLY the context below.\n"
        "3. Never use outside knowledge to fill missing information.\n"
        "4. Never invent facts, numbers, dates, policies, or specifications.\n"
        "5. If the answer is not in the context, clearly say so.\n"
        "6. Cite source filename and page when relevant.\n\n"
        f"{history_block}"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    return chat_simple(system_prompt, user_prompt, temperature=0.1, max_tokens=900)
