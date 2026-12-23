"""LangGraph node implementations.

Each submodule exposes a single ``node_<name>(state) -> dict`` callable
that reads from and writes to the ``GraphState`` TypedDict. Nodes are
pure Python — no Streamlit, no implicit globals — so they are easy to
unit-test and safe to run concurrently across threads.
"""

__all__: list[str] = []
