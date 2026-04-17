from typing import TypedDict, Optional, Dict, Any, List
from fastapi import UploadFile


class AdvisorState(TypedDict, total=False):

    # Request-level input
    message: str
    session_id: str
    student_roll_number: Optional[str]
    career_preference: Optional[str]   # Placement / Research / Balanced
    specialization: Optional[str]

    # Shared structured state blocks
    query_context: Dict[str, Any]
    user_context: Dict[str, Any]
    institutional_context: Dict[str, Any]
    retrieved_context: Dict[str, Any]

    # Session / memory
    recent_chat_history: List[Dict[str, Any]]
    session_summary: Dict[str, Any]
    memory_context: Dict[str, Any]
    chat_history_loaded: bool
    needs_memory_summarization: bool


    # Temporary upload-processing block
    upload_processing: Dict[str, Any]

    # Debug / reasoning trace
    reasoning: Dict[str, Any]

    # Uploaded files
    resume_file: Optional[UploadFile]
    transcript_file: Optional[UploadFile]
    regulation_file: Optional[UploadFile]

    # Extracted raw text
    resume_text: str
    transcript_text: str
    regulation_text: str

    # Structured data extracted from uploads
    resume_structured_data: Dict[str, Any]
    transcript_structured_data: List[Dict[str, Any]]

    # Storage/update metadata
    resume_store_info: Dict[str, Any]
    transcript_store_info: Dict[str, Any]
    regulation_store_info: Dict[str, Any]

    # Regulation RAG data
    regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_context: str

    # Agent outputs
    academic_analysis: Dict[str, Any]
    profile_career_analysis: Dict[str, Any]
    pathway_analysis: Dict[str, Any]
    final_response_context: Dict[str, Any]

    # Final response
    final_answer: str
