"""LangGraph wiring for the advisor.

START
 -> ingest_user_request -> load_session_memory -> [summarize_session_memory]
 -> process_optional_uploads -> store_or_update_uploaded_data
 -> query_planner -> load_relevant_context_based_on_intent -> normalize_and_prepare_context
 -> run_advisor_tools                      (deterministic audit / recommendations / matching)
 -> [retrieve_regulation_context]          (if the plan needs regulation evidence)
 -> analysis_fanout ==> academic_analyzer  || profile_career_analyzer   (run in parallel)
 -> analysis_join -> [pathway_planner] -> final_advisor_synthesizer
 -> verify_answer -> (retry synthesizer once if it cited unknown courses) -> END
"""

from functools import wraps
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.graph.nodes.agents_nodes import (
    academic_analyzer_node,
    final_advisor_synthesizer_node,
    pathway_planner_node,
    profile_career_analyzer_node,
)
from app.graph.nodes.query_planner import query_planner_node
from app.graph.nodes.system_nodes import (
    ingest_user_request_node,
    load_relevant_context_based_on_intent_node,
    load_session_memory_node,
    normalize_and_prepare_context_node,
    process_optional_uploads_node,
    retrieve_regulation_context_node,
    store_or_update_uploaded_data_node,
    summarize_session_memory_node,
)
from app.graph.nodes.tool_nodes import run_advisor_tools_node, should_retry_synthesis, verify_answer_node
from app.graph.state import AdvisorState


def passthrough_node(state: AdvisorState) -> dict:
    return {}


def delta_only(node: Callable[[AdvisorState], dict]) -> Callable[[AdvisorState], dict]:
    """Return only the keys a node changed.

    Legacy nodes return ``{**state, ...}``. Parallel branches may not both write
    the same key, so the wrapper drops every value that is unchanged (same object).
    """

    @wraps(node)
    def wrapper(state: AdvisorState) -> dict:
        result = node(state) or {}
        return {key: value for key, value in result.items() if state.get(key, _MISSING) is not value}

    return wrapper


_MISSING: Any = object()


def should_summarize_session_memory(state: AdvisorState) -> str:
    if state.get("needs_memory_summarization", False):
        return "summarize_session_memory"
    return "process_optional_uploads"


def should_retrieve_regulations(state: AdvisorState) -> str:
    if (state.get("query_context") or {}).get("requires_regulation_retrieval", False):
        return "retrieve_regulation_context"
    return "analysis_fanout"


def select_analyzers(state: AdvisorState) -> list[str]:
    """Fan out to the analyzers the plan needs; they run in the same step."""
    query_context = state.get("query_context") or {}
    branches = []
    if query_context.get("requires_academic_analysis", False):
        branches.append("academic_analyzer")
    if query_context.get("requires_career_analysis", False):
        branches.append("profile_career_analyzer")
    return branches or ["analysis_join"]


def should_run_pathway_planner(state: AdvisorState) -> str:
    if (state.get("query_context") or {}).get("requires_pathway_generation", False):
        return "pathway_planner"
    return "final_advisor_synthesizer"


def build_graph(checkpointer: Any = None):
    graph = StateGraph(AdvisorState)

    # System nodes
    graph.add_node("ingest_user_request", ingest_user_request_node)
    graph.add_node("load_session_memory", load_session_memory_node)
    graph.add_node("summarize_session_memory", summarize_session_memory_node)
    graph.add_node("process_optional_uploads", process_optional_uploads_node)
    graph.add_node("store_or_update_uploaded_data", store_or_update_uploaded_data_node)
    graph.add_node("query_planner", query_planner_node)
    graph.add_node("load_relevant_context_based_on_intent", load_relevant_context_based_on_intent_node)
    graph.add_node("normalize_and_prepare_context", normalize_and_prepare_context_node)
    graph.add_node("run_advisor_tools", run_advisor_tools_node)
    graph.add_node("retrieve_regulation_context", retrieve_regulation_context_node)

    # Fan-out / join
    graph.add_node("analysis_fanout", passthrough_node)
    graph.add_node("analysis_join", passthrough_node)

    # Agent nodes (analyzers run in parallel, so they must return deltas only)
    graph.add_node("academic_analyzer", delta_only(academic_analyzer_node))
    graph.add_node("profile_career_analyzer", delta_only(profile_career_analyzer_node))
    graph.add_node("pathway_planner", pathway_planner_node)
    graph.add_node("final_advisor_synthesizer", final_advisor_synthesizer_node)
    graph.add_node("verify_answer", verify_answer_node)

    graph.add_edge(START, "ingest_user_request")
    graph.add_edge("ingest_user_request", "load_session_memory")
    graph.add_conditional_edges(
        "load_session_memory",
        should_summarize_session_memory,
        {
            "summarize_session_memory": "summarize_session_memory",
            "process_optional_uploads": "process_optional_uploads",
        },
    )
    graph.add_edge("summarize_session_memory", "process_optional_uploads")
    graph.add_edge("process_optional_uploads", "store_or_update_uploaded_data")
    graph.add_edge("store_or_update_uploaded_data", "query_planner")
    graph.add_edge("query_planner", "load_relevant_context_based_on_intent")
    graph.add_edge("load_relevant_context_based_on_intent", "normalize_and_prepare_context")
    graph.add_edge("normalize_and_prepare_context", "run_advisor_tools")

    graph.add_conditional_edges(
        "run_advisor_tools",
        should_retrieve_regulations,
        {
            "retrieve_regulation_context": "retrieve_regulation_context",
            "analysis_fanout": "analysis_fanout",
        },
    )
    graph.add_edge("retrieve_regulation_context", "analysis_fanout")

    graph.add_conditional_edges(
        "analysis_fanout",
        select_analyzers,
        ["academic_analyzer", "profile_career_analyzer", "analysis_join"],
    )
    graph.add_edge("academic_analyzer", "analysis_join")
    graph.add_edge("profile_career_analyzer", "analysis_join")

    graph.add_conditional_edges(
        "analysis_join",
        should_run_pathway_planner,
        {
            "pathway_planner": "pathway_planner",
            "final_advisor_synthesizer": "final_advisor_synthesizer",
        },
    )
    graph.add_edge("pathway_planner", "final_advisor_synthesizer")
    graph.add_edge("final_advisor_synthesizer", "verify_answer")
    graph.add_conditional_edges(
        "verify_answer",
        should_retry_synthesis,
        {"final_advisor_synthesizer": "final_advisor_synthesizer", "end": END},
    )

    return graph.compile(checkpointer=checkpointer)
