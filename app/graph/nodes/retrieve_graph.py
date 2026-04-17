from app.graph.state import AdvisorState
from app.services.neo4j_service import neo4j_service

def retrieve_graph_context_node(state: AdvisorState) -> dict:
    """
    LangGraph Node: Pulls personalized student data from the local Neo4j Knowledge Graph.
    """
    student_id = state.get("student_id")
    
    if not student_id:
        return {"neo4j_context": "No Student ID provided. Cannot retrieve personalized Knowledge Graph data."}
    
    # Call the service we built in the previous step
    context = neo4j_service.get_student_context(student_id)
    
    return {"neo4j_context": context}