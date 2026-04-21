from typing import List, Optional

from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel

from app.graph.builder import build_graph
from app.graph.schemas.pathway_graph import PathwayGraphPayload
from app.memory.session_store import append_session_turn, save_session_artifact

router = APIRouter()

advisor_graph = build_graph()


class ChatRequest(BaseModel):
    message: str
    session_id: str
    student_roll_number: Optional[str] = None
    career_preference: Optional[str] = "Placement"
    specialization: Optional[str] = "AI Specialization"


class ChatResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    pathway_graph: Optional[PathwayGraphPayload] = None


@router.post("/chat/query", response_model=ChatResponse)
async def chat_query(
    message: str = Form(...),
    session_id: str = Form(...),
    student_roll_number: Optional[str] = Form(None),
    career_preference: Optional[str] = Form("Placement"),
    specialization: Optional[str] = Form("AI Specialization"),
    resume_file: Optional[UploadFile] = File(None),
    transcript_files: Optional[List[UploadFile]] = File(None),
    regulation_files: Optional[List[UploadFile]] = File(None),
):
    transcript_files = transcript_files or []
    regulation_files = regulation_files or []

    initial_state = {
        "message": message,
        "session_id": session_id,
        "student_roll_number": student_roll_number,
        "career_preference": career_preference,
        "specialization": specialization,
        "resume_file": resume_file,
        "transcript_files": transcript_files,
        "regulation_files": regulation_files,
    }

    final_state = await advisor_graph.ainvoke(initial_state)
    query_context = final_state.get("query_context") or {}
    assistant_message = (
        final_state.get("final_answer")
        or "I could not generate a complete answer for this request."
    )

    try:
        append_session_turn(
            session_id=session_id,
            user_message=message,
            assistant_message=assistant_message,
            intent=query_context.get("intent", ""),
            metadata={
                "student_roll_number": student_roll_number,
                "career_preference": career_preference,
                "specialization": specialization,
                "resume_uploaded": resume_file is not None,
                "resume_filename": resume_file.filename if resume_file else None,
                "transcript_uploaded": bool(transcript_files),
                "regulation_uploaded": bool(regulation_files),
                "transcript_file_count": len(transcript_files),
                "regulation_file_count": len(regulation_files),
                "transcript_filenames": [
                    uploaded_file.filename for uploaded_file in transcript_files
                ],
                "regulation_filenames": [
                    uploaded_file.filename for uploaded_file in regulation_files
                ],
            },
        )
    except Exception as exc:
        print(f"[SESSION STORE ERROR] failed to append session turn: {exc}")

    try:
        save_session_artifact(
            session_id=session_id,
            artifact_type="conversation_state",
            artifact_key="latest_turn_context",
            artifact_data={
                "user_query": message,
                "assistant_message": assistant_message,
                "intent": query_context.get("intent", ""),
                "query_context": query_context,
                "academic_analysis": final_state.get("academic_analysis", {}) or {},
                "profile_career_analysis": (
                    final_state.get("profile_career_analysis", {}) or {}
                ),
                "pathway_graph": final_state.get("pathway_graph", {}) or {},
                "final_response_context": (
                    final_state.get("final_response_context", {}) or {}
                ),
            },
        )
    except Exception as exc:
        print(f"[SESSION STORE ERROR] failed to save latest_turn_context: {exc}")

    return ChatResponse(
        answer=assistant_message,
        intent=query_context.get("intent"),
        pathway_graph=final_state.get("pathway_graph") or None,
    )
