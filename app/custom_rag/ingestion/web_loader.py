"""Fetch and clean a web page using crawl4ai.

crawl4ai is async by default; we wrap it with `asyncio.run` so the Streamlit
caller stays synchronous. First use requires Playwright chromium to be
installed: `playwright install chromium`.
"""

import asyncio
from urllib.parse import urlparse

from app.custom_rag.ingestion.base import Document


def load_url(url: str) -> list[Document]:
    """Return one Document holding the cleaned markdown of the page."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Not a URL: {url}")

    markdown = _run_async(_crawl(url))

    parsed = urlparse(url)
    source = (parsed.netloc + parsed.path).rstrip("/") or url

    return [
        Document(
            page_content=markdown,
            metadata={
                "source": source,
                "url": url,
                "page": 1,
                "type": "web",
            },
        )
    ]


async def _crawl(url: str) -> str:
    from crawl4ai import AsyncWebCrawler

    async with AsyncWebCrawler(verbose=False) as crawler:
        result = await crawler.arun(url=url)
        # crawl4ai exposes a markdown property; different versions differ slightly
        markdown = getattr(result, "markdown", None)
        if markdown is None:
            markdown = getattr(result, "cleaned_html", "") or ""
        # Some versions return an object with `.raw_markdown`
        if hasattr(markdown, "raw_markdown"):
            markdown = markdown.raw_markdown
        return str(markdown or "")


def _run_async(coro):
    """Run an async coroutine from a sync caller, even if a loop already exists."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        # Already inside a running loop (rare in Streamlit, but possible).
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()
