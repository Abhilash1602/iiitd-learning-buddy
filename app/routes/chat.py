from fastapi import APIRouter, Form, File, UploadFile
from pydantic import BaseModel
from typing import Optional

from app.graph.builder import build_graph

router = APIRouter()

advisor_graph = build_graph()

class ChatRequest(BaseModel):
    message: str
    student_id: Optional[str] = None
    career_goal: Optional[str] = "Placement"
    specialization: Optional[str] = "AI Specialization"


class ChatResponse(BaseModel):
    answer: str
    intent: Optional[str] = None


@router.post("/chat/query", response_model=ChatResponse)
async def chat_query(
    message: str = Form(...),
    student_id: Optional[str] = Form(None),
    career_goal: Optional[str] = Form("Placement"),
    specialization: Optional[str] = Form("AI Specialization"),
    resume_file: Optional[UploadFile] = File(None),
    transcript_file: Optional[UploadFile] = File(None),
    regulation_file: Optional[UploadFile] = File(None)
    ):
    
    initial_state = {
        "message": message,
        "student_id": student_id,
        "career_goal": career_goal,
        "specialization": specialization,
        "resume_file": resume_file,
        "transcript_file": transcript_file,
        "regulation_file": regulation_file,
    }

    final_state = await advisor_graph.ainvoke(initial_state)

    return ChatResponse(
        answer=final_state.get("answer", "No response generated"),
        intent=final_state.get("intent"),
    )