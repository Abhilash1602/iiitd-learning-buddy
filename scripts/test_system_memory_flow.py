import asyncio

from app.graph.nodes.system_nodes import (
    ingest_user_request_node,
    load_session_memory_node,
    summarize_session_memory_node,
)
from app.memory.session_store import initialize_session_store, append_session_turn


async def main():
    session_id = "test-memory-flow-001"

    initialize_session_store()

    for i in range(14):
        append_session_turn(
            session_id=session_id,
            user_message=f"user message {i}",
            assistant_message=f"assistant reply {i}",
            intent="general_query",
            metadata={"turn": i},
        )

    state = {
        "message": "What should I do next semester?",
        "session_id": session_id,
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "specialization": "AI Specialization",
    }

    state = ingest_user_request_node(state)
    state = load_session_memory_node(state)

    print("After load_session_memory_node:")
    print("recent_chat_history length:", len(state.get("recent_chat_history", [])))
    print("needs_memory_summarization:", state.get("needs_memory_summarization"))

    state = summarize_session_memory_node(state)

    print("\nAfter summarize_session_memory_node:")
    print("session_summary:", state.get("session_summary", {}))
    print("reasoning:", state.get("reasoning", {}))


if __name__ == "__main__":
    asyncio.run(main())
