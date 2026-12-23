"""DuckDuckGo web search node.

Only ever hit as the final RAG fallback (grader said nothing was
relevant AND we've used both retrieval attempts). Writes results back
into ``retrieved_documents`` with ``from="web"`` so the downstream
``rag_generate_web`` node renders them with explicit URL citations.

**URL integrity rule:** we store ``source=href`` exactly as returned by
DDG. The generator is instructed to cite ONLY these URLs, and a
post-generation validator strips any fabricated URL.
"""

from __future__ import annotations

from app.langgraph_chatbot.config import (
    WEB_SEARCH_MAX_RESULTS,
    WEB_SEARCH_TIMEOUT,
)


def _ddg_text(query: str, max_results: int) -> list[dict]:
    """Isolate the DDG import + call so failure modes are easy to handle.

    Returns a list of {title, href, body} dicts. [] on any failure.
    """
    try:
        from ddgs import DDGS  # ddgs 9.x
    except Exception as exc:  # noqa: BLE001
        print(f"[web_search] ddgs import failed: {exc}")
        return []
    try:
        with DDGS(timeout=WEB_SEARCH_TIMEOUT) as ddgs:
            results = list(ddgs.text(query, max_results=max_results)) or []
    except Exception as exc:  # noqa: BLE001
        print(f"[web_search] DDG call failed: {type(exc).__name__}: {exc}")
        return []
    return [r for r in results if isinstance(r, dict) and r.get("href")]


def node_web_search(state: dict) -> dict:
    question = state.get("current_question") or state.get("original_question") or ""
    if not question.strip():
        return {
            "final_answer": (
                "I couldn't find relevant information online for that right now."
            ),
        }

    results = _ddg_text(question, WEB_SEARCH_MAX_RESULTS)
    if not results:
        return {
            "final_answer": (
                "I couldn't reach the web right now. Please try again in a moment."
            ),
        }

    web_docs: list[dict] = []
    for idx, r in enumerate(results):
        href = (r.get("href") or "").strip()
        title = (r.get("title") or "").strip() or href
        body = (r.get("body") or "").strip()
        if not href:
            continue
        web_docs.append({
            "rank": idx + 1,
            "score": None,  # DDG does not expose a relevance score
            "source": href,
            "title": title,
            "page": None,
            "content": body,
            "from": "web",
            "metadata": {"href": href, "title": title},
        })

    print(f"[web_search] {len(web_docs)} result(s) for query {question!r}")

    return {
        # Replace retrieved_documents entirely so rag_generate_web only
        # sees web hits (not the stale doc chunks the grader rejected).
        "retrieved_documents": web_docs,
        # Mark everything as "relevant" for downstream; the generator
        # prompt will decide what to actually cite.
        "relevant_documents": web_docs,
    }


__all__ = ["node_web_search"]
