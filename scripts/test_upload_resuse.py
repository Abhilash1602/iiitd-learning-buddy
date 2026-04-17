import asyncio

from app.graph.nodes.system_nodes import process_optional_uploads_node
from app.memory.session_store import initialize_session_store, save_session_artifact


async def main():
    session_id = "test-upload-reuse-001"

    initialize_session_store()

    save_session_artifact(
        session_id=session_id,
        artifact_type="upload_processing",
        artifact_key="resume",
        artifact_data={
            "raw_text": "Previously uploaded resume text",
            "structured_data": {
                "hometown": "Delhi",
                "work_experience": [{"company": "ABC", "role": "Intern"}],
                "projects": [{"name": "ML Project", "description": "prediction system"}],
            },
            "document_type": "resume",
            "extraction_method": "session_memory",
        },
    )

    state = {
        "session_id": session_id,
        "message": "What jobs suit me?",
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "resume_file": None,
        "transcript_file": None,
        "regulation_file": None,
        "memory_context": {},
        "reasoning": {},
        "upload_processing": {},
    }

    updated_state = await process_optional_uploads_node(state)

    print("Resume text:")
    print(updated_state.get("resume_text", ""))

    print("\nResume structured data:")
    print(updated_state.get("resume_structured_data", {}))

    print("\nUpload processing:")
    print(updated_state.get("upload_processing", {}))

    print("\nMemory context:")
    print(updated_state.get("memory_context", {}))


if __name__ == "__main__":
    asyncio.run(main())
