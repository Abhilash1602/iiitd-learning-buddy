from langgraph.graph import END, START, StateGraph

from app.graph.state import AdvisorState

from app.graph.nodes.system_nodes import (
    ingest_user_request_node,
    load_session_memory_node,
    summarize_session_memory_node,
    process_optional_uploads_node,
    store_or_update_uploaded_data_node,
    load_relevant_context_based_on_intent_node,
    normalize_and_prepare_context_node,
    retrieve_regulation_context_node,
)

from app.graph.nodes.query_planner import query_planner_node

from app.graph.nodes.agents_nodes import (
    academic_analyzer_node,
    profile_career_analyzer_node,
    pathway_planner_node,
    final_advisor_synthesizer_node,
)


def passthrough_node(state: AdvisorState) -> AdvisorState:
    return state


def should_summarize_session_memory(state: AdvisorState) -> str:
    if state.get("needs_memory_summarization", False):
        return "summarize_session_memory"
    return "process_optional_uploads"


def should_retrieve_regulations(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    if query_context.get("requires_regulation_retrieval", False):
        return "retrieve_regulation_context"
    return "academic_gate"


def should_run_academic_analyzer(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    if query_context.get("requires_academic_analysis", False):
        return "academic_analyzer"
    return "career_gate"


def should_run_profile_career_analyzer(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    if query_context.get("requires_career_analysis", False):
        return "profile_career_analyzer"
    return "pathway_gate"


def should_run_pathway_planner(state: AdvisorState) -> str:
    query_context = state.get("query_context", {})
    if query_context.get("requires_pathway_generation", False):
        return "pathway_planner"
    return "final_advisor_synthesizer"


def build_graph():
    graph = StateGraph(AdvisorState)

    # System nodes
    graph.add_node("ingest_user_request", ingest_user_request_node)
    graph.add_node("load_session_memory", load_session_memory_node)
    graph.add_node("summarize_session_memory", summarize_session_memory_node)
    graph.add_node("process_optional_uploads", process_optional_uploads_node)
    graph.add_node("store_or_update_uploaded_data", store_or_update_uploaded_data_node)
    graph.add_node("query_planner", query_planner_node)
    graph.add_node(
        "load_relevant_context_based_on_intent",
        load_relevant_context_based_on_intent_node,
    )
    graph.add_node("normalize_and_prepare_context", normalize_and_prepare_context_node)
    graph.add_node("retrieve_regulation_context", retrieve_regulation_context_node)

    # Gate / passthrough nodes
    graph.add_node("academic_gate", passthrough_node)
    graph.add_node("career_gate", passthrough_node)
    graph.add_node("pathway_gate", passthrough_node)

    # Agent nodes
    graph.add_node("academic_analyzer", academic_analyzer_node)
    graph.add_node("profile_career_analyzer", profile_career_analyzer_node)
    graph.add_node("pathway_planner", pathway_planner_node)
    graph.add_node("final_advisor_synthesizer", final_advisor_synthesizer_node)

    # Graph edges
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

    # Planner
    graph.add_edge("store_or_update_uploaded_data", "query_planner")

    # Load relevant stored context based on the planner output
    graph.add_edge("query_planner", "load_relevant_context_based_on_intent")
    graph.add_edge(
        "load_relevant_context_based_on_intent",
        "normalize_and_prepare_context",
    )

    # Conditional: regulation retrieval
    graph.add_conditional_edges(
        "normalize_and_prepare_context",
        should_retrieve_regulations,
        {
            "retrieve_regulation_context": "retrieve_regulation_context",
            "academic_gate": "academic_gate",
        },
    )

    graph.add_edge("retrieve_regulation_context", "academic_gate")

    # Conditional: academic analyzer
    graph.add_conditional_edges(
        "academic_gate",
        should_run_academic_analyzer,
        {
            "academic_analyzer": "academic_analyzer",
            "career_gate": "career_gate",
        },
    )

    graph.add_edge("academic_analyzer", "career_gate")

    # Conditional: profile/career analyzer
    graph.add_conditional_edges(
        "career_gate",
        should_run_profile_career_analyzer,
        {
            "profile_career_analyzer": "profile_career_analyzer",
            "pathway_gate": "pathway_gate",
        },
    )

    graph.add_edge("profile_career_analyzer", "pathway_gate")

    graph.add_conditional_edges(
        "pathway_gate",
        should_run_pathway_planner,
        {
            "pathway_planner": "pathway_planner",
            "final_advisor_synthesizer": "final_advisor_synthesizer",
        },
    )

    graph.add_edge("pathway_planner", "final_advisor_synthesizer")
    graph.add_edge("final_advisor_synthesizer", END)

    return graph.compile()
