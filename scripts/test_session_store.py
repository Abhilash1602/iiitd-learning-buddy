from app.memory.session_store import (
    initialize_session_store,
    append_session_turn,
    load_session_history,
    get_session_message_count,
    save_session_summary,
    load_session_summary,
    save_session_artifact,
    load_session_artifact,
    delete_old_chat_turns_keep_latest,
)


def main():
    session_id = "test-session-001"

    initialize_session_store()

    print("Appending chat turns...")
    append_session_turn(
        session_id=session_id,
        user_message="Hello",
        assistant_message="Hi there",
        intent="general_query",
        metadata={"source": "test"},
    )
    append_session_turn(
        session_id=session_id,
        user_message="What courses should I take?",
        assistant_message="That depends on your background.",
        intent="course_query",
        metadata={"source": "test"},
    )

    history = load_session_history(session_id)
    print(f"Loaded history count: {len(history)}")
    print(history)

    message_count = get_session_message_count(session_id)
    print(f"Message count: {message_count}")

    print("\nSaving session summary...")
    save_session_summary(
        session_id=session_id,
        summary_data={
            "student_info": {"student_roll_number": "MT99999"},
            "resolved_decisions": ["testing session summary"],
            "open_questions": ["none"],
        },
    )

    summary = load_session_summary(session_id)
    print("Loaded summary:")
    print(summary)

    print("\nSaving artifact...")
    save_session_artifact(
        session_id=session_id,
        artifact_type="upload_processing",
        artifact_key="resume",
        artifact_data={
            "raw_text": "Sample resume text",
            "structured_data": {"skills": ["Python", "ML"]},
        },
    )

    artifact = load_session_artifact(
        session_id=session_id,
        artifact_type="upload_processing",
        artifact_key="resume",
    )
    print("Loaded artifact:")
    print(artifact)

    print("\nCompacting history...")
    compact_result = delete_old_chat_turns_keep_latest(session_id=session_id, keep_latest=1)
    print(compact_result)

    history_after_compaction = load_session_history(session_id)
    print("History after compaction:")
    print(history_after_compaction)


if __name__ == "__main__":
    main()
