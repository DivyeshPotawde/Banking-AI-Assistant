"""Third chat pipeline, orchestrated with LangGraph.

Runs alongside the existing LangChain (`app/chatbot/`) and Custom RAG
(`app/custom_rag/`) pipelines without touching either. Reuses:

    - auth + banking + appointment services from `app/services/`
    - FAQ and EMI tools from `app/custom_rag/tools/`
    - both existing vector stores through `utils/retrieval_adapter.py`

The LangGraph graph itself is assembled in later phases; this package
currently exposes only the scaffolding (state, config, checkpointer,
runner facade, retrieval adapter). Streamlit integration is deferred
to the final phase so the two existing pipelines keep running untouched
during development.
"""

__all__: list[str] = []
