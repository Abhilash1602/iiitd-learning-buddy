from app.graph.nodes.agents_nodes import query_planner_router_node


def run_case(message: str):
    state = {
        "message": message,
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "specialization": "AI Specialization",
        "upload_processing": {
            "resume_uploaded": True,
            "transcript_uploaded": True,
            "regulation_uploaded": False,
        },
        "recent_chat_history": [],
        "session_summary": {},
        "memory_context": {},
        "reasoning": {},
    }

    updated_state = query_planner_router_node(state)
    print("=" * 80)
    print("Query:", message)
    print("Query context:")
    print(updated_state.get("query_context", {}))
    print("Reasoning:")
    print(updated_state.get("reasoning", {}))


def main():
    run_case("What courses should I take next semester?")
    run_case("Can I do thesis instead of capstone?")
    run_case("What companies fit my profile?")
    run_case("Suggest a research pathway for NLP.")
    run_case("What should I take next semester if I want research in NLP?")


if __name__ == "__main__":
    main()
