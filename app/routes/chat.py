from typing import List, Optional
import re

from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel

from app.graph.builder import build_graph
from app.graph.schemas.pathway_graph import PathwayGraphPayload
from app.memory.session_store import append_session_turn
from app.services.faiss_course_retriever import faiss_course_retriever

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


def is_course_query(message: str) -> bool:
    """Detect if query is about courses"""
    keywords = [
        "course", "courses", "subject", "subjects", "class", "classes",
        "offered", "monsoon", "winter", "semester", "elective", "mandatory",
        "ai", "machine learning", "deep learning", "nlp", "computer vision",
        "specialization", "requirement"
    ]
    message_lower = message.lower()
    return any(keyword in message_lower for keyword in keywords)


def handle_course_query(message: str) -> str:
    """Fast course query handler using FAISS - NO Ollama needed"""
    if not faiss_course_retriever:
        return None
    
    # Extract semester if mentioned
    semester = None
    if "monsoon" in message.lower():
        semester = "Monsoon"
    elif "winter" in message.lower():
        semester = "Winter"
    
    # Search courses - VERY FAST
    result = faiss_course_retriever.search_courses(message, semester=semester)
    
    if not result.get('courses'):
        return None
    
    # Organize courses by requirement type
    courses = result['courses']
    mandatory_courses = []
    core_ai_courses = []
    elective_courses = []
    
    for course in courses:
        req_type = course.get('requirement_type', '').upper()
        
        # Categorize by requirement type
        if 'MANDATORY' in req_type and 'CORE AI' in req_type:
            core_ai_courses.append(course)
        elif 'MANDATORY' in req_type:
            mandatory_courses.append(course)
        else:
            elective_courses.append(course)
    
    # Build response with 3 tables
    response = f"Found {len(courses)} courses matching your query:\n\n"
    
    # Helper function to create table
    def create_table(courses_list, title):
        if not courses_list:
            return f"### {title}\n_No courses found in this category._\n\n"
        
        table = f"### {title}\n"
        table += "| Course Name | Course Code | Acronym | Semester | Requirement Type | Offered By |\n"
        table += "|---|---|---|---|---|---|\n"
        
        for course in courses_list:
            name = course.get('name', '')
            code = course.get('code', '')
            acronym = course.get('acronym', '')
            semester = course.get('semester', '')
            req_type = course.get('requirement_type', '')
            offered_by = course.get('offered_by', '')
            
            table += f"| {name} | {code} | {acronym} | {semester} | {req_type} | {offered_by} |\n"
        
        table += "\n"
        return table
    
    # Add tables in order
    response += create_table(mandatory_courses, "📋 Mandatory Courses")
    response += create_table(core_ai_courses, "🤖 Core AI Courses")
    response += create_table(elective_courses, "⭐ Regular Elective Courses")
    
    return response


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
    # Fast path for course queries
    if is_course_query(message):
        fast_answer = handle_course_query(message)
        if fast_answer:
            return ChatResponse(
                answer=fast_answer,
                intent="course_query",
                pathway_graph=None
            )
    
    # Slow path for complex queries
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
    except Exception:
        pass

    return ChatResponse(
        answer=assistant_message,
        intent=query_context.get("intent"),
        pathway_graph=final_state.get("pathway_graph") or None,
    )
