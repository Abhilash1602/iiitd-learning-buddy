import asyncio

from app.graph.builder import build_graph


async def main():
    graph = build_graph()

    initial_state = {
        "message": "Suggest a good path for placements in AI.",
        "session_id": "test-graph-smoke-001",
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "specialization": "AI Specialization",
    }

    final_state = await graph.ainvoke(initial_state)

    print("Graph executed successfully.")
    print("Final answer:")
    print(final_state.get("final_answer", "No answer"))
    print("\nQuery context:")
    print(final_state.get("query_context", {}))
    print("\nAcademic analysis:")
    print(final_state.get("academic_analysis", {}))
    print("\nProfile career analysis:")
    print(final_state.get("profile_career_analysis", {}))
    print("\nPathway analysis:")
    print(final_state.get("pathway_analysis", {}))


if __name__ == "__main__":
    asyncio.run(main())
