from app.memory.session_store import (
    initialize_session_store,
    append_session_turn,
    load_session_history,
    load_session_summary,
)
from app.graph.nodes.system_nodes import (
    ingest_user_request_node,
    load_session_memory_node,
    summarize_session_memory_node,
)


def main():
    session_id = "test-compaction-session-001"

    initialize_session_store()

    for i in range(15):
        append_session_turn(
            session_id=session_id,
            user_message=f"user message {i}",
            assistant_message=f"assistant reply {i}",
            intent="general_query",
            metadata={"turn": i},
        )

    state = {
        "message": "Continue helping me with my academic planning.",
        "session_id": session_id,
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "specialization": "AI Specialization",
        "query_context": {},
        "user_context": {},
        "institutional_context": {},
        "retrieved_context": {},
        "upload_processing": {},
        "memory_context": {},
        "reasoning": {},
    }

    state = ingest_user_request_node(state)
    state = load_session_memory_node(state)

    print("Before summarization:")
    print("recent_chat_history count:", len(state.get("recent_chat_history", [])))
    print("needs_memory_summarization:", state.get("needs_memory_summarization"))

    state = summarize_session_memory_node(state)

    print("\nAfter summarization:")
    print("session_summary:")
    print(state.get("session_summary", {}))
    print("reasoning:")
    print(state.get("reasoning", {}))

    history_after = load_session_history(session_id)
    print("\nRemaining raw history after compaction:")
    print("count:", len(history_after))
    print(history_after)

    summary_after = load_session_summary(session_id)
    print("\nStored session summary:")
    print(summary_after)


if __name__ == "__main__":
    main()
