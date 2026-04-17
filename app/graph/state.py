from typing import TypedDict, Optional, Dict, Any, List
from fastapi import UploadFile

class AdvisorState(TypedDict, total=False):
    message: str
    student_id: Optional[str]
    career_goal: Optional[str]
    specialization: Optional[str]

    intent: str
    context: Dict[str, Any]
    reasoning: Dict[str, Any]

    resume_file: Optional[UploadFile]
    transcript_file: Optional[UploadFile]
    regulation_file: Optional[UploadFile]

    resume_text: str
    transcript_text: str
    regulation_text: str

    regulation_chunks: List[Dict[str, Any]] 
    regulation_store_info: Dict[str, Any]
    retrieved_regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_context: str

    # NEW: The bucket for our Knowledge Graph data
    neo4j_context: str

    answer: str