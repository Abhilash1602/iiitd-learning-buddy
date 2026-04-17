from langgraph.graph import END, START, StateGraph

from app.graph.nodes.generate_answer import generate_answer_node
from app.graph.nodes.graph_nodes import (
    extract_documents_node,
    process_regulations_node,
    retrieve_regulation_context_node,
)
from app.graph.nodes.query_planner import query_planner_node
from app.graph.nodes.retrieve_graph import retrieve_graph_context_node
from app.graph.state import AdvisorState
from app.graph.nodes.academic_analyzer import academic_analyzer_node


def should_extract_documents(state: AdvisorState) -> str:
    if state.get("resume_file") or state.get("transcript_file") or state.get("regulation_file"):
        return "extract_documents"
    return "query_planner"


def should_process_regulations(state: AdvisorState) -> str:
    if state.get("regulation_text", "").strip():
        return "process_regulations"
    return "query_planner"


def route_after_planner(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    intent = state.get("intent", "general_query").strip().lower()

    requires_academic_analysis = query_context.get("requires_academic_analysis", False)
    requires_regulation_retrieval = query_context.get("requires_regulation_retrieval", False)

    if requires_academic_analysis or intent in {
        "course_query",
        "pathway_query",
        "profile_query",
        "mixed_query",
    }:
        return "retrieve_graph_context"

    if requires_regulation_retrieval or intent == "regulation_query":
        return "retrieve_regulation_context"

    return "generate_answer"


def route_after_graph(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    intent = state.get("intent", "general_query").strip().lower()

    requires_regulation_retrieval = query_context.get("requires_regulation_retrieval", False)

    if intent == "mixed_query" or requires_regulation_retrieval:
        return "retrieve_regulation_context"

    return "generate_answer"


def build_graph():
    graph = StateGraph(AdvisorState)

    graph.add_node("extract_documents", extract_documents_node)
    graph.add_node("process_regulations", process_regulations_node)
    graph.add_node("query_planner", query_planner_node)
    graph.add_node("retrieve_graph_context", retrieve_graph_context_node)
    graph.add_node("retrieve_regulation_context", retrieve_regulation_context_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("academic_analyzer", academic_analyzer_node)

    graph.add_conditional_edges(
        START,
        should_extract_documents,
        ["extract_documents", "query_planner"],
    )

    graph.add_conditional_edges(
        "extract_documents",
        should_process_regulations,
        ["process_regulations", "query_planner"],
    )

    graph.add_edge("process_regulations", "query_planner")

    graph.add_conditional_edges(
        "query_planner",
        route_after_planner,
        ["retrieve_graph_context", "retrieve_regulation_context", "generate_answer"],
    )

    graph.add_conditional_edges(
        "retrieve_graph_context",
        route_after_graph,
        ["retrieve_regulation_context", "generate_answer"],
    )

    graph.add_edge("retrieve_regulation_context", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()
