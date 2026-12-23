"""Shared dataclass for ingested content.

Deliberately our own class (not `langchain_core.documents.Document`) so the
custom pipeline has zero LangChain dependencies.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """One unit of ingested content with arbitrary metadata."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)
