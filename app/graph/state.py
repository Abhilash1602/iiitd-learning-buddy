from typing import Annotated, Any, Dict, List, Optional, TypedDict

from fastapi import UploadFile


def merge_dicts(left: Optional[Dict[str, Any]], right: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Reducer so parallel branches can each add their own entries to a dict."""
    return {**(left or {}), **(right or {})}


class AdvisorState(TypedDict, total=False):
    # Request-level input
    message: str
    session_id: str
    student_roll_number: Optional[str]
    career_preference: Optional[str]  # Placement / Research / Balanced
    specialization: Optional[str]
    profile_id: Optional[str]
    student_profile: Dict[str, Any]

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

    # Debug / reasoning trace (merged across parallel analyzer branches)
    reasoning: Annotated[Dict[str, Any], merge_dicts]

    # Uploaded files
    # Keep singular fields for backward compatibility with existing nodes.
    resume_file: Optional[UploadFile]
    transcript_file: Optional[UploadFile]
    regulation_file: Optional[UploadFile]

    # New multi-file upload fields for Phase 1
    transcript_files: List[UploadFile]
    regulation_files: List[UploadFile]

    # Extracted raw text
    resume_text: str
    transcript_text: str
    regulation_text: str

    # Structured data extracted from uploads
    resume_structured_data: Dict[str, Any]
    transcript_structured_data: List[Dict[str, Any]]

    # Transcript metadata (programme/track, CGPA) detected by the parser
    transcript_meta: Dict[str, Any]

    # Per-file extracted source payloads
    transcript_sources: List[Dict[str, Any]]
    regulation_sources: List[Dict[str, Any]]

    # Storage/update metadata
    # Keep singular fields for backward compatibility with existing nodes.
    resume_store_info: Dict[str, Any]
    transcript_store_info: Dict[str, Any]
    regulation_store_info: Dict[str, Any]

    # New list-based storage metadata for multi-file handling
    transcript_store_infos: List[Dict[str, Any]]
    regulation_store_infos: List[Dict[str, Any]]

    # Regulation RAG data
    regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_chunks: List[Dict[str, Any]]
    retrieved_regulation_context: str

    # Agent outputs
    academic_analysis: Dict[str, Any]
    profile_career_analysis: Dict[str, Any]
    pathway_analysis: Dict[str, Any]
    pathway_graph: Dict[str, Any]
    final_response_context: Dict[str, Any]

    # Deterministic advisor tools (eligibility, buckets, recommendations, matches)
    tool_results: Dict[str, Any]

    # Grounding verification of the final answer
    verification: Dict[str, Any]
    citations: List[Dict[str, Any]]

    # Planner shortcut copy of query_context["intent"]
    intent: str

    # Final response
    final_answer: str
