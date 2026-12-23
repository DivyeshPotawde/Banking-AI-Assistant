"""Graph assembly — StateGraph builder.

All nodes and edges are wired here. The compiled graph is cached at
module level (see ``checkpointer.get_compiled_graph``) so Streamlit
reruns share the same compiled artifact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph

from app.langgraph_chatbot.edges import (
    decide_after_advance,
    decide_after_appointment_init,
    decide_after_appointment_step,
    decide_after_auth_gate,
    decide_after_cheque_confirm,
    decide_after_cheque_init,
    decide_after_dispatch,
    decide_after_grader,
    decide_after_leaf,
)
from app.langgraph_chatbot.nodes.advance import node_advance
from app.langgraph_chatbot.nodes.appointment import (
    node_appointment_execute,
    node_appointment_init,
    node_appointment_step,
)
from app.langgraph_chatbot.nodes.auth_gate import node_auth_gate
from app.langgraph_chatbot.nodes.banking_tools import node_banking_tools
from app.langgraph_chatbot.nodes.cheque_book import (
    node_cheque_confirm,
    node_cheque_execute,
    node_cheque_init,
)
from app.langgraph_chatbot.nodes.dispatch import node_dispatch
from app.langgraph_chatbot.nodes.faq import node_faq
from app.langgraph_chatbot.nodes.grader import node_grader
from app.langgraph_chatbot.nodes.greeting import node_greeting
from app.langgraph_chatbot.nodes.loan import node_loan
from app.langgraph_chatbot.nodes.rag import node_rag
from app.langgraph_chatbot.nodes.rag_generate import (
    node_rag_generate,
    node_rag_generate_web,
)
from app.langgraph_chatbot.nodes.response import node_response
from app.langgraph_chatbot.nodes.rewrite import node_rewrite
from app.langgraph_chatbot.nodes.web_search import node_web_search
from app.langgraph_chatbot.router import router_node
from app.langgraph_chatbot.state import GraphState


if TYPE_CHECKING:
    from langgraph.pregel import Pregel
    from langgraph.checkpoint.base import BaseCheckpointSaver


def build_graph(saver: "BaseCheckpointSaver") -> "Pregel":
    """Assemble and compile the LangGraph with the given checkpointer."""
    builder = StateGraph(GraphState)

    # ---- nodes ----
    builder.add_node("router", router_node)
    builder.add_node("dispatch", node_dispatch)
    builder.add_node("auth_gate", node_auth_gate)
    builder.add_node("greeting", node_greeting)
    builder.add_node("faq", node_faq)
    builder.add_node("rag", node_rag)
    builder.add_node("grader", node_grader)
    builder.add_node("rewrite", node_rewrite)
    builder.add_node("web_search", node_web_search)
    builder.add_node("rag_generate", node_rag_generate)
    builder.add_node("rag_generate_web", node_rag_generate_web)
    builder.add_node("banking_tools", node_banking_tools)
    builder.add_node("loan", node_loan)
    builder.add_node("cheque_init", node_cheque_init)
    builder.add_node("cheque_confirm", node_cheque_confirm)
    builder.add_node("cheque_execute", node_cheque_execute)
    builder.add_node("appointment_init", node_appointment_init)
    builder.add_node("appointment_step", node_appointment_step)
    builder.add_node("appointment_execute", node_appointment_execute)
    builder.add_node("advance", node_advance)
    builder.add_node("response", node_response)

    # ---- edges ----
    builder.add_edge(START, "router")
    builder.add_edge("router", "dispatch")

    builder.add_conditional_edges(
        "dispatch",
        decide_after_dispatch,
        {
            "greeting": "greeting",
            "faq": "faq",
            "rag": "rag",
            "auth_gate": "auth_gate",
            "loan": "loan",
        },
    )

    builder.add_conditional_edges(
        "auth_gate",
        decide_after_auth_gate,
        {
            "banking_tools": "banking_tools",
            "cheque_init": "cheque_init",
            "appointment_init": "appointment_init",
            "advance": "advance",
            "faq": "faq",
        },
    )

    # RAG loop
    builder.add_edge("rag", "grader")
    builder.add_conditional_edges(
        "grader",
        decide_after_grader,
        {
            "rag_generate": "rag_generate",
            "rewrite": "rewrite",
            "web_search": "web_search",
        },
    )
    builder.add_edge("rewrite", "rag")
    builder.add_edge("web_search", "rag_generate_web")

    # Leaf nodes all flow into advance
    for leaf in (
        "greeting", "faq", "loan",
        "rag_generate", "rag_generate_web",
        "banking_tools",
        "cheque_execute",
        "appointment_execute",
    ):
        builder.add_conditional_edges(
            leaf, decide_after_leaf, {"advance": "advance"},
        )

    # HITL routing — Cheque: init -> confirm -> execute
    builder.add_conditional_edges(
        "cheque_init",
        decide_after_cheque_init,
        {"cheque_confirm": "cheque_confirm", "advance": "advance"},
    )
    builder.add_conditional_edges(
        "cheque_confirm",
        decide_after_cheque_confirm,
        {"cheque_execute": "cheque_execute", "advance": "advance"},
    )
    # Appointment: init -> step (fixed point) -> execute
    builder.add_conditional_edges(
        "appointment_init",
        decide_after_appointment_init,
        {"appointment_step": "appointment_step", "advance": "advance"},
    )
    builder.add_conditional_edges(
        "appointment_step",
        decide_after_appointment_step,
        {
            "appointment_execute": "appointment_execute",
            "appointment_step": "appointment_step",
            "advance": "advance",
        },
    )

    # Multi-op pump
    builder.add_conditional_edges(
        "advance",
        decide_after_advance,
        {"dispatch": "dispatch", "response": "response"},
    )

    builder.add_edge("response", END)

    return builder.compile(checkpointer=saver)


__all__ = ["build_graph"]
