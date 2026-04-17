from typing import Dict, Any
import re
import json
from app.graph.state import AdvisorState
from app.services.document_extractor import extract_upload_file_data
from app.database.resume_store import upsert_resume_record
from app.services.document_chunker import document_chunker
from app.services.chromadb_store import chroma_regulation_store
from app.database.resume_store import load_resume_database
from app.services.document_retriever import retrieve_regulation_context
from app.memory.session_store import (
    load_session_history,
    load_session_summary,
    get_session_message_count,
    save_session_summary,
    delete_old_chat_turns_keep_latest,
    save_session_artifact,
    load_session_artifact,
)


from app.services.llm_service import call_llm
from app.prompts.session_summary_prompt import build_session_summary_prompt
from app.services.data_repository import load_institutional_context
from app.services.data_repository import load_institutional_context


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {}
    return {}


def ingest_user_request_node(state: AdvisorState) -> AdvisorState:
    return {
        **state,
        "query_context": state.get("query_context", {}),
        "user_context": state.get("user_context", {}),
        "institutional_context": state.get("institutional_context", {}),
        "retrieved_context": state.get("retrieved_context", {}),
        "upload_processing": state.get("upload_processing", {}),
        "reasoning": {
            **state.get("reasoning", {}),
            "request_ingested": True,
        },
    }


async def process_optional_uploads_node(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()

    resume_file = state.get("resume_file")
    transcript_file = state.get("transcript_file")
    regulation_file = state.get("regulation_file")

    resume_data: Dict[str, Any] = {}
    transcript_data: Dict[str, Any] = {}
    regulation_data: Dict[str, Any] = {}

    if resume_file:
        resume_data = await extract_upload_file_data(
            resume_file,
            expected_document_type="resume",
        )
    elif session_id:
        resume_data = load_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="resume",
        )

    if transcript_file:
        transcript_data = await extract_upload_file_data(
            transcript_file,
            expected_document_type="transcript",
        )
    elif session_id:
        transcript_data = load_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="transcript",
        )

    if regulation_file:
        regulation_data = await extract_upload_file_data(
            regulation_file,
            expected_document_type="regulation",
        )
    elif session_id:
        regulation_data = load_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="regulation",
        )

    return {
    **state,
    "resume_text": resume_data.get("raw_text", ""),
    "transcript_text": transcript_data.get("raw_text", ""),
    "regulation_text": regulation_data.get("raw_text", ""),
    "resume_structured_data": resume_data.get("structured_data", {}),
    "transcript_structured_data": transcript_data.get("structured_data", []),
    "upload_processing": {
        **state.get("upload_processing", {}),
        "resume_uploaded": bool(resume_file) or bool(resume_data),
        "transcript_uploaded": bool(transcript_file) or bool(transcript_data),
        "regulation_uploaded": bool(regulation_file) or bool(regulation_data),
        "resume_extraction_method": resume_data.get("extraction_method", "none"),
        "transcript_extraction_method": transcript_data.get("extraction_method", "none"),
        "regulation_extraction_method": regulation_data.get("extraction_method", "none"),
        "resume_document_type": resume_data.get("document_type", "unknown"),
        "transcript_document_type": transcript_data.get("document_type", "unknown"),
        "regulation_document_type": regulation_data.get("document_type", "unknown"),
        "resume_loaded_from_session": resume_file is None and bool(resume_data),
        "transcript_loaded_from_session": transcript_file is None and bool(transcript_data),
        "regulation_loaded_from_session": regulation_file is None and bool(regulation_data),
    },
    "memory_context": {
        **state.get("memory_context", {}),
        "uploaded_artifact_context": {
            "resume_available": bool(resume_data),
            "resume_source": "current_upload" if resume_file is not None else ("session_memory" if resume_data else "none"),
            "transcript_available": bool(transcript_data),
            "transcript_source": "current_upload" if transcript_file is not None else ("session_memory" if transcript_data else "none"),
            "regulation_available": bool(regulation_data),
            "regulation_source": "current_upload" if regulation_file is not None else ("session_memory" if regulation_data else "none"),
        },
    },
    "reasoning": {
        **state.get("reasoning", {}),
        "uploads_processed": True,
        "resume_reused_from_session": resume_file is None and bool(resume_data),
        "transcript_reused_from_session": transcript_file is None and bool(transcript_data),
        "regulation_reused_from_session": regulation_file is None and bool(regulation_data),
    },
}

def store_or_update_uploaded_data_node(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()
    student_roll_number = state.get("student_roll_number")
    resume_file = state.get("resume_file")
    transcript_file = state.get("transcript_file")
    regulation_file = state.get("regulation_file")

    resume_structured_data = state.get("resume_structured_data", {})
    transcript_structured_data = state.get("transcript_structured_data", [])
    regulation_text = state.get("regulation_text", "").strip()

    resume_store_info = state.get("resume_store_info", {})
    transcript_store_info = state.get("transcript_store_info", {})
    regulation_store_info = state.get("regulation_store_info", {})
    regulation_chunks = state.get("regulation_chunks", [])
    
    
    if session_id and resume_structured_data:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="resume",
            artifact_data={
                "raw_text": state.get("resume_text", ""),
                "structured_data": resume_structured_data,
                "document_type": "resume",
                "extraction_method": state.get("upload_processing", {}).get("resume_extraction_method", "unknown"),
            },
        )
    if session_id and transcript_structured_data:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="transcript",
            artifact_data={
                "raw_text": state.get("transcript_text", ""),
                "structured_data": transcript_structured_data,
                "document_type": "transcript",
                "extraction_method": state.get("upload_processing", {}).get("transcript_extraction_method", "unknown"),
            },
        )
    if session_id and regulation_text:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="regulation",
            artifact_data={
                "raw_text": state.get("regulation_text", ""),
                "structured_data": [],
                "document_type": "regulation",
                "extraction_method": state.get("upload_processing", {}).get("regulation_extraction_method", "unknown"),
                "regulation_store_info": regulation_store_info,
            },
        )


    if resume_file is not None and resume_structured_data:
        resume_store_info = upsert_resume_record(
            student_roll_number=student_roll_number,
            filename=getattr(resume_file, "filename", None),
            extracted_resume=resume_structured_data,
        )

    if transcript_file is not None and transcript_structured_data:
        transcript_store_info = {
            "record_key": student_roll_number,
            "stored": False,
            "message": "Transcript CSV upsert not implemented yet.",
            "row_count": len(transcript_structured_data),
        }

    if regulation_file is not None and regulation_text:
        source_name = getattr(regulation_file, "filename", None) or "regulation.pdf"

        regulation_chunks = document_chunker.chunk_text(
            text=regulation_text,
            source_name=source_name,
        )

        regulation_store_info = chroma_regulation_store.store_regulation_chunks(
            chunks=regulation_chunks,
            source_name=source_name,
        )

    return {
        **state,
        "resume_store_info": resume_store_info,
        "transcript_store_info": transcript_store_info,
        "regulation_store_info": regulation_store_info,
        "regulation_chunks": regulation_chunks,
        "upload_processing": {
            **state.get("upload_processing", {}),
            "resume_stored": bool(resume_store_info.get("record_key")),
            "transcript_stored": transcript_store_info.get("stored", False),
            "regulation_stored": regulation_store_info.get("stored_count", 0) > 0,
        },
        "reasoning": {
            **state.get("reasoning", {}),
            "uploaded_data_stored_or_updated": True,
        },
    }


def load_relevant_context_based_on_intent_node(state: AdvisorState) -> AdvisorState:
    query_context = state.get("query_context", {})
    student_roll_number = (state.get("student_roll_number") or "").strip().upper()
    career_preference = state.get("career_preference", "Placement") or "Placement"

    intent = query_context.get("intent", "general_query")
    requires_academic_analysis = query_context.get("requires_academic_analysis", False)
    requires_career_analysis = query_context.get("requires_career_analysis", False)
    requires_regulation_retrieval = query_context.get("requires_regulation_retrieval", False)

    user_context = {
        **state.get("user_context", {}),
        "student_roll_number": student_roll_number,
        "career_preference": career_preference,
        "resume_uploaded": state.get("upload_processing", {}).get("resume_uploaded", False),
        "transcript_uploaded": state.get("upload_processing", {}).get("transcript_uploaded", False),
        "resume_structured": state.get("resume_structured_data", {}),
        "transcript_structured": state.get("transcript_structured_data", []),
    }

    loaded_institutional_context = load_institutional_context(
        query_context=query_context,
        user_context=user_context,
    )

    institutional_context = {
        **state.get("institutional_context", {}),
        "context_scope": {
            "intent": intent,
            "requires_academic_analysis": requires_academic_analysis,
            "requires_career_analysis": requires_career_analysis,
            "requires_regulation_retrieval": requires_regulation_retrieval,
            "uses_profile_context": bool(user_context.get("resume_structured")),
            "uses_transcript_context": bool(user_context.get("transcript_structured")),
            "uses_graph_context": True,
        },
        "student_grade_records": loaded_institutional_context.get("student_grade_records", []),
        "student_resume_record": loaded_institutional_context.get("student_resume_record", {}),
        "course_catalog_subset": loaded_institutional_context.get("course_catalog_subset", []),
        "course_grade_reviews": loaded_institutional_context.get("course_grade_reviews", []),
        "placement_records_subset": loaded_institutional_context.get("placement_records_subset", []),
        "superset_company_subset": loaded_institutional_context.get("superset_company_subset", []),
        "project_opportunities_subset": loaded_institutional_context.get("project_opportunities_subset", []),
    }

    retrieved_context = {
        **state.get("retrieved_context", {}),
        "graph_course_context": loaded_institutional_context.get("graph_course_context", []),
        "graph_profile_context": loaded_institutional_context.get("graph_profile_context", {}),
        "graph_company_matches": loaded_institutional_context.get("graph_company_matches", []),
        "graph_project_matches": loaded_institutional_context.get("graph_project_matches", []),
    }

    return {
        **state,
        "user_context": user_context,
        "institutional_context": institutional_context,
        "retrieved_context": retrieved_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "relevant_context_loaded": True,
            "context_load_intent": intent,
            "institutional_context_loaded_from_repository": True,
            "graph_context_loaded": True,
        },
    }





def normalize_course_code(course_code: str) -> str:
    if not course_code:
        return ""
    return re.sub(r"[\s\-/]+", "", str(course_code)).upper().strip()


def normalize_company_name(company_name: str) -> str:
    if not company_name:
        return ""
    return re.sub(r"\s+", " ", str(company_name)).strip()


def normalize_preference(preference: str) -> str:
    value = (preference or "").strip().lower()
    if value in {"placement", "research", "balanced"}:
        return value.capitalize()
    return "Placement"


def normalize_and_prepare_context_node(state: AdvisorState) -> AdvisorState:
    student_roll_number = (state.get("student_roll_number") or "").strip().upper()
    career_preference = normalize_preference(state.get("career_preference", "Placement"))

    query_context = {
        **state.get("query_context", {}),
        "career_preference": career_preference,
    }

    user_context = {**state.get("user_context", {})}
    institutional_context = {**state.get("institutional_context", {})}

    user_context["student_roll_number"] = student_roll_number
    user_context["career_preference"] = career_preference

    resume_structured = user_context.get("resume_structured", {})
    transcript_structured = user_context.get("transcript_structured", [])

    if isinstance(transcript_structured, list):
        normalized_transcript = []
        for row in transcript_structured:
            if not isinstance(row, dict):
                continue
            normalized_transcript.append(
                {
                    **row,
                    "course_code": normalize_course_code(row.get("course_code", "")),
                    "course_name": str(row.get("course_name", "")).strip(),
                    "grade": str(row.get("grade", "")).strip().upper(),
                    "credits": str(row.get("credits", "")).strip(),
                }
            )
        user_context["transcript_structured"] = normalized_transcript

    if isinstance(resume_structured, dict):
        normalized_work_experience = []
        for item in resume_structured.get("work_experience", []):
            if not isinstance(item, dict):
                continue
            normalized_work_experience.append(
                {
                    **item,
                    "company": normalize_company_name(item.get("company", "")),
                    "role": str(item.get("role", "")).strip(),
                }
            )

        normalized_projects = []
        for item in resume_structured.get("projects", []):
            if not isinstance(item, dict):
                continue
            normalized_projects.append(
                {
                    **item,
                    "name": str(item.get("name", "")).strip(),
                    "description": str(item.get("description", "")).strip(),
                }
            )

        user_context["resume_structured"] = {
            **resume_structured,
            "hometown": str(resume_structured.get("hometown", "")).strip(),
            "work_experience": normalized_work_experience,
            "projects": normalized_projects,
        }

    student_grade_records = institutional_context.get("student_grade_records", [])
    normalized_grade_records = []
    for row in student_grade_records:
        if not isinstance(row, dict):
            continue
        normalized_grade_records.append(
            {
                **row,
                "course_code": normalize_course_code(row.get("course_code", "")),
                "course_name": str(row.get("course_name", "")).strip(),
                "grade": str(row.get("grade", "")).strip().upper(),
                "semester": str(row.get("semester", "")).strip(),
            }
        )
    institutional_context["student_grade_records"] = normalized_grade_records

    course_catalog_subset = institutional_context.get("course_catalog_subset", [])
    normalized_course_catalog = []
    for row in course_catalog_subset:
        if not isinstance(row, dict):
            continue
        normalized_course_catalog.append(
            {
                **row,
                "course_code": normalize_course_code(
                    row.get("course_code", row.get("Course Code", ""))
                ),
                "course_name": str(
                    row.get("course_name", row.get("Course Name", ""))
                ).strip(),
            }
        )
    institutional_context["course_catalog_subset"] = normalized_course_catalog

    placement_records_subset = institutional_context.get("placement_records_subset", [])
    normalized_placements = []
    for row in placement_records_subset:
        if not isinstance(row, dict):
            continue
        normalized_placements.append(
            {
                **row,
                "company_name": normalize_company_name(
                    row.get("company_name", row.get("company", ""))
                ),
            }
        )
    institutional_context["placement_records_subset"] = normalized_placements

    superset_company_subset = institutional_context.get("superset_company_subset", [])
    normalized_companies = []
    for row in superset_company_subset:
        if not isinstance(row, dict):
            continue
        normalized_companies.append(
            {
                **row,
                "company_name": normalize_company_name(
                    row.get("company_name", row.get("company", ""))
                ),
            }
        )
    institutional_context["superset_company_subset"] = normalized_companies

    final_response_context = {
        **state.get("final_response_context", {}),
        "prepared_user_context": user_context,
        "prepared_institutional_context": institutional_context,
        "prepared_query_context": query_context,
    }

    return {
        **state,
        "student_roll_number": student_roll_number,
        "career_preference": career_preference,
        "query_context": query_context,
        "user_context": user_context,
        "institutional_context": institutional_context,
        "final_response_context": final_response_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "context_normalized_and_prepared": True,
        },
    }

def retrieve_regulation_context_node(state: AdvisorState) -> AdvisorState:
    query_context = state.get("query_context", {})
    user_query = state.get("message", "").strip()

    if not user_query:
        return {
            **state,
            "retrieved_context": {
                **state.get("retrieved_context", {}),
                "regulation_chunks": [],
                "regulation_summary": "",
                "retrieval_evidence": [],
            },
            "retrieved_regulation_chunks": [],
            "retrieved_regulation_context": "",
            "reasoning": {
                **state.get("reasoning", {}),
                "regulation_retrieval_completed": False,
                "regulation_retrieval_reason": "empty_user_query",
            },
        }

    retrieval_result = retrieve_regulation_context(user_query, n_results=4)

    retrieved_chunks = retrieval_result.get("retrieved_chunks", [])
    retrieved_context_text = retrieval_result.get("retrieved_context", "")

    retrieval_evidence = []
    for chunk in retrieved_chunks:
        retrieval_evidence.append(
            {
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "distance": chunk.get("distance"),
            }
        )

    regulation_summary = (
        f"Retrieved {len(retrieved_chunks)} regulation chunk(s) "
        f"for intent '{query_context.get('intent', 'general_query')}'."
    )

    return {
        **state,
        "retrieved_context": {
            **state.get("retrieved_context", {}),
            "regulation_chunks": retrieved_chunks,
            "regulation_summary": regulation_summary,
            "retrieval_evidence": retrieval_evidence,
        },
        "retrieved_regulation_chunks": retrieved_chunks,
        "retrieved_regulation_context": retrieved_context_text,
        "reasoning": {
            **state.get("reasoning", {}),
            "regulation_retrieval_completed": True,
            "retrieved_regulation_chunk_count": len(retrieved_chunks),
        },
    }


def load_session_memory_node(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()

    if not session_id:
        return {
            **state,
            "recent_chat_history": [],
            "session_summary": {},
            "memory_context": {
                "recent_chat_history": [],
                "session_summary": {},
                "stable_user_memory": {},
                "uploaded_artifact_context": {},
            },
            "chat_history_loaded": False,
            "needs_memory_summarization": False,
            "reasoning": {
                **state.get("reasoning", {}),
                "session_memory_loaded": False,
                "session_memory_reason": "missing_session_id",
            },
        }

    full_history = load_session_history(session_id)
    recent_chat_history = full_history[-8:]
    session_summary = load_session_summary(session_id)

    message_count = len(full_history)
    needs_memory_summarization = len(full_history) >= 12
    memory_context = {
    "recent_chat_history": recent_chat_history,
    "session_summary": session_summary,
    "stable_user_memory": {
        "student_roll_number": state.get("student_roll_number", ""),
        "career_preference": state.get("career_preference", ""),
        "specialization": state.get("specialization", ""),
        },
        "uploaded_artifact_context": {},
    }


    return {
        **state,
        "recent_chat_history": recent_chat_history,
        "session_summary": session_summary,
        "memory_context": memory_context,
        "chat_history_loaded": True,
        "needs_memory_summarization": needs_memory_summarization,
        "reasoning": {
            **state.get("reasoning", {}),
            "session_memory_loaded": True,
            "loaded_recent_chat_turns": len(recent_chat_history),
            "session_message_count": message_count,
        },
    }
def summarize_session_memory_node(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()
    recent_chat_history = state.get("recent_chat_history", [])
    existing_summary = state.get("session_summary", {})
    needs_memory_summarization = state.get("needs_memory_summarization", False)
    memory_context = state.get("memory_context", {})

    if not session_id or not needs_memory_summarization:
        return {
            **state,
            "reasoning": {
                **state.get("reasoning", {}),
                "session_summary_updated": False,
                "session_summary_reason": "not_needed",
            },
        }

    full_history = load_session_history(session_id)

    if len(full_history) <= 8:
        return {
            **state,
            "reasoning": {
                **state.get("reasoning", {}),
                "session_summary_updated": False,
                "session_summary_reason": "history_too_small",
            },
        }

    older_chat_history = full_history[:-8]

    if not older_chat_history:
        return {
            **state,
            "reasoning": {
                **state.get("reasoning", {}),
                "session_summary_updated": False,
                "session_summary_reason": "no_old_history",
            },
        }

    prompt = build_session_summary_prompt(
        session_id=session_id,
        existing_summary=existing_summary,
        older_chat_history=older_chat_history,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise memory summarization agent. Return only valid JSON.",
    )

    parsed_summary = extract_json(llm_output)

    if not parsed_summary:
        parsed_summary = existing_summary

    save_session_summary(
        session_id=session_id,
        summary_data=parsed_summary,
    )

    compaction_result = delete_old_chat_turns_keep_latest(
        session_id=session_id,
        keep_latest=8,
    )

    updated_memory_context = {
        **memory_context,
        "recent_chat_history": recent_chat_history,
        "session_summary": parsed_summary,
    }

    return {
        **state,
        "session_summary": parsed_summary,
        "memory_context": updated_memory_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "session_summary_updated": True,
            "session_summary_raw_output": llm_output,
            "older_chat_turns_summarized": len(older_chat_history),
            "chat_history_compacted": True,
            "remaining_raw_chat_turns": compaction_result.get("remaining_count", 0),
        },
    }

