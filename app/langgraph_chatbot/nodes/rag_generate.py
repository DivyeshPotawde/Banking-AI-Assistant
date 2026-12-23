"""RAG answer generator — two variants sharing one skeleton.

- ``node_rag_generate`` renders filename + page citations from the
  uploaded-document chunks (source attribute = original filename).
- ``node_rag_generate_web`` renders URL citations from DDG results and
  runs a URL validator that strips any fabricated URL — we never let
  the model emit a link that wasn't actually fetched.
"""

from __future__ import annotations

import re
from typing import Iterable

from app.custom_rag.llm_client import GroqDailyLimitError, chat_simple
from app.langgraph_chatbot.utils.history import format_history


_SCOPE_RULE = (
    "SCOPE: You only help with Bank of America banking, general banking "
    "concepts (NEFT, RTGS, UPI, Zelle, EMIs, KYC, etc.), uploaded banking "
    "documents, and branch services. If the user's question is clearly "
    "NOT banking-related (celebrities, sports, general knowledge, "
    "weather, politics, etc.), DO NOT answer from the context even if "
    "it looks informative. Instead reply with exactly: \"I'm sorry, I "
    "can only assist with banking-related questions, uploaded "
    "documents, and supported account services.\" and stop."
)

_SYSTEM_DOCS = (
    "You answer strictly from the supplied document context. "
    "If the answer is not fully there, clearly say so. Always cite the "
    "source filename and page when you use a fact. If PREVIOUS "
    "CONVERSATION is supplied, resolve pronouns and short follow-ups "
    "('explain more', 'add two points') against the latest answer, but "
    "still only use facts from CONTEXT. Cite each distinct source and "
    "page at most ONCE per answer; never repeat the same citation.\n\n"
    + _SCOPE_RULE
)

_SYSTEM_WEB = (
    "You answer strictly from the supplied web search results. "
    "Use ONLY the sources numbered below. When you use a fact, append "
    "the citation in the form `([N] <exact url>)` where N is the source "
    "number and the URL is copied verbatim from the LIST. Do NOT emit "
    "any URL that is not in the list. If the question cannot be "
    "answered from the sources, say so plainly. Keep the answer "
    "concise.\n\n" + _SCOPE_RULE
)


def _render_doc_context(chunks: list[dict]) -> str:
    blocks = []
    for doc in chunks:
        src = doc.get("source") or "Unknown"
        page = doc.get("page")
        content = (doc.get("content") or "").strip()
        header = f"Source: {src} (page {page})"
        blocks.append(f"{header}\n{content}")
    return "\n\n---\n\n".join(blocks)


def _render_web_context(chunks: list[dict]) -> str:
    blocks = []
    for i, doc in enumerate(chunks, start=1):
        title = (doc.get("title") or doc.get("source") or "").strip()
        href = (doc.get("source") or "").strip()
        content = (doc.get("content") or "").strip()
        if len(content) > 900:
            content = content[:900] + "..."
        blocks.append(f"[{i}] {title} — {href}\n{content}")
    return "\n\n---\n\n".join(blocks)


_URL_RE = re.compile(r"https?://[^\s)\]\"']+", re.IGNORECASE)


def _sanitise_urls(answer: str, allowed_urls: Iterable[str]) -> tuple[str, int]:
    """Strip any URL from `answer` that isn't in `allowed_urls`.

    Returns ``(sanitised, number_of_stripped_urls)``. Normalises both
    sides by stripping a trailing punctuation so '...org.' matches '...org'.
    """
    allowed_norm = {u.strip().rstrip(".,;:!?)") for u in allowed_urls}
    stripped = 0

    def _repl(match: re.Match) -> str:
        nonlocal stripped
        raw = match.group(0)
        norm = raw.rstrip(".,;:!?)")
        if norm in allowed_norm:
            return raw
        stripped += 1
        return "[URL removed — not in retrieved sources]"

    return _URL_RE.sub(_repl, answer), stripped


def _common_user_prompt(
    *,
    system_header_strict_rules: str,
    context: str,
    question: str,
    history_block: str,
) -> str:
    return (
        f"{system_header_strict_rules}\n\n"
        f"{history_block}"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )


def node_rag_generate(state: dict) -> dict:
    """Generate the answer from uploaded-document chunks."""
    question = state.get("current_question") or state.get("original_question") or ""
    chunks = list(state.get("relevant_documents") or [])
    if not chunks:
        return {
            "final_answer": (
                "I couldn't find enough relevant information in the "
                "uploaded documents to answer that."
            )
        }

    history_block = format_history(state.get("messages") or [])
    context = _render_doc_context(chunks)

    user_prompt = _common_user_prompt(
        system_header_strict_rules=(
            "STRICT RULES:\n"
            "1. The uploaded documents can be about any subject.\n"
            "2. Answer using ONLY the context below.\n"
            "3. Never use outside knowledge to fill missing information.\n"
            "4. Never invent facts, numbers, dates, policies, or "
            "specifications.\n"
            "5. If the answer is not fully in the context, say so.\n"
            "6. Cite source filename and page when relevant."
        ),
        context=context,
        question=question,
        history_block=history_block,
    )

    try:
        # Big budget: reasoning model + citation-heavy answer.
        answer = chat_simple(
            _SYSTEM_DOCS, user_prompt, temperature=0.1, max_tokens=1600,
        )
    except GroqDailyLimitError as exc:
        print(f"[rag_generate] Groq daily limit hit: {exc}")
        answer = (
            "The AI service has hit today's usage limit on this account. "
            "Please retry after it resets, or upgrade the Groq tier."
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[rag_generate] LLM failed: {type(exc).__name__}: {exc}")
        answer = (
            "I retrieved relevant documents but couldn't generate an "
            "answer just now. Please try again."
        )
    if not (answer or "").strip():
        answer = (
            "I couldn't put together a grounded answer this time. "
            "Please rephrase or try again."
        )
    return {"final_answer": answer}


def node_rag_generate_web(state: dict) -> dict:
    """Generate the answer from DDG web results.

    Enforces URL citation integrity: any URL emitted by the LLM that
    is not in the fetched list is stripped from the output.
    """
    question = state.get("current_question") or state.get("original_question") or ""
    chunks = list(state.get("relevant_documents") or [])
    if not chunks:
        return {
            "final_answer": (
                "I couldn't find relevant web results for that right now."
            )
        }

    history_block = format_history(state.get("messages") or [])
    context = _render_web_context(chunks)
    allowed_urls = [c.get("source", "") for c in chunks if c.get("source")]

    user_prompt = _common_user_prompt(
        system_header_strict_rules=(
            "STRICT RULES:\n"
            "1. Use ONLY the sources listed in CONTEXT below.\n"
            "2. When you use a fact, add the citation `([N] <url>)` "
            "where N is the source number and the URL is copied "
            "verbatim from the LIST.\n"
            "3. NEVER emit a URL that is not in the LIST.\n"
            "4. If the sources do not answer the question, say so."
        ),
        context=context,
        question=question,
        history_block=history_block,
    )

    try:
        answer = chat_simple(
            _SYSTEM_WEB, user_prompt, temperature=0.1, max_tokens=1200,
        )
    except GroqDailyLimitError as exc:
        print(f"[rag_generate_web] Groq daily limit hit: {exc}")
        return {
            "final_answer": (
                "I found web results but the AI service has hit today's "
                "usage limit on this account. Please retry after it resets."
            )
        }
    except Exception as exc:  # noqa: BLE001
        print(f"[rag_generate_web] LLM failed: {type(exc).__name__}: {exc}")
        return {
            "final_answer": (
                "I retrieved web results but couldn't produce a "
                "well-grounded answer. Please try again."
            )
        }

    if not (answer or "").strip():
        return {
            "final_answer": (
                "I couldn't put together a well-grounded answer from the "
                "web results this time. Please try again."
            )
        }
    # URL integrity validator
    sanitised, stripped = _sanitise_urls(answer or "", allowed_urls)
    if stripped:
        print(f"[rag_generate_web] stripped {stripped} fabricated URL(s)")
    return {"final_answer": sanitised}


__all__ = ["node_rag_generate", "node_rag_generate_web"]
