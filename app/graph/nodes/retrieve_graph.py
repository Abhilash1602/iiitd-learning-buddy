from app.graph.state import AdvisorState
from app.services.neo4j_service import neo4j_service


def retrieve_graph_context_node(state: AdvisorState) -> AdvisorState:
    """
    Pull personalized student data from the local Neo4j knowledge graph.
    """
    student_id = (state.get("student_id") or "").strip()

    if not student_id:
        return {
            **state,
            "neo4j_context": "No Student ID provided. Cannot retrieve personalized Knowledge Graph data.",
        }

    context = neo4j_service.get_student_context(student_id)

    return {
        **state,
        "neo4j_context": context,
    }
