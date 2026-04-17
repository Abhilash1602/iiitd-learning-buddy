from fastapi import APIRouter, Form, File, UploadFile
from pydantic import BaseModel
from typing import Optional
from app.memory.session_store import append_session_turn


from app.graph.builder import build_graph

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


@router.post("/chat/query", response_model=ChatResponse)
async def chat_query(
    message: str = Form(...),
    session_id: str = Form(...),
    student_roll_number: Optional[str] = Form(None),
    career_preference: Optional[str] = Form("Placement"),
    specialization: Optional[str] = Form("AI Specialization"),
    resume_file: Optional[UploadFile] = File(None),
    transcript_file: Optional[UploadFile] = File(None),
    regulation_file: Optional[UploadFile] = File(None)
    ):
    
    initial_state = {
        "message": message,
        "session_id": session_id,
        "student_roll_number": student_roll_number,
        "career_preference": career_preference,
        "specialization": specialization,
        "resume_file": resume_file,
        "transcript_file": transcript_file,
        "regulation_file": regulation_file,
    }


    final_state = await advisor_graph.ainvoke(initial_state)

    try:
        append_session_turn(
            session_id=session_id,
            user_message=message,
            assistant_message=final_state.get("final_answer", "No response generated"),
            intent=final_state.get("query_context", {}).get("intent", ""),
            metadata={
                "student_roll_number": student_roll_number,
                "career_preference": career_preference,
                "specialization": specialization,
                "resume_uploaded": resume_file is not None,
                "transcript_uploaded": transcript_file is not None,
                "regulation_uploaded": regulation_file is not None,
            },
        )
    except Exception:
        assert False, "Failed to log session turn, but response will still be returned"
        pass



    return ChatResponse(
    answer=final_state.get("final_answer", "No response generated"),
    intent=final_state.get("query_context", {}).get("intent"),
    )