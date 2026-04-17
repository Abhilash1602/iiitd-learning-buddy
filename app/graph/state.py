from typing import Any, Dict, List, Optional, TypedDict

from fastapi import UploadFile


class AdvisorState(TypedDict, total=False):
    # Request inputs
    message: str
    student_id: Optional[str]
    career_goal: Optional[str]
    specialization: Optional[str]

    # Routing / reasoning
    intent: str
    context: Dict[str, Any]
    reasoning: Dict[str, Any]
    query_context: Dict[str, Any]
    academic_analysis: Dict[str, Any]

    # Uploaded files
    resume_file: Optional[UploadFile]
    transcript_file: Optional[UploadFile]
    regulation_file: Optional[UploadFile]

    # Extracted text
    resume_text: str
    transcript_text: str
    regulation_text: str

    # Optional structured extraction
    resume_structured_data: Dict[str, Any]
    transcript_structured_data: List[Dict[str, Any]]

    # Regulation retrieval data
    regulation_chunks: List[Dict[str, Any]]
    regulation_store_info: Dict[str, Any]
    retrieved_regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_context: str

    # Knowledge graph context
    neo4j_context: str

    # Final output
    answer: str
