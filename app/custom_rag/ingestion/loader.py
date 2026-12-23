"""Dispatch: file path → docling, URL → crawl4ai."""

from app.custom_rag.ingestion.base import Document
from app.custom_rag.ingestion.file_loader import load_file
from app.custom_rag.ingestion.web_loader import load_url


def load_source(source: str) -> list[Document]:
    """Load either a local file or a web URL."""
    if source.startswith(("http://", "https://")):
        return load_url(source)
    return load_file(source)
