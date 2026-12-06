import json
import re
from typing import Any, Dict, List, Optional

from app.graph.state import AdvisorState
from app.memory.session_store import (
    delete_old_chat_turns_keep_latest,
    load_session_artifact,
    load_session_history,
    load_session_summary,
    save_session_artifact,
    save_session_summary,
)
from app.prompts.session_summary_prompt import build_session_summary_prompt
from app.services.chromadb_store import chroma_regulation_store
from app.services.data_repository import load_institutional_context
from app.services.document_chunker import document_chunker
from app.services.document_extractor import extract_upload_file_data
from app.services.document_retriever import retrieve_regulation_context
from app.services.json_utils import extract_json
from app.services.llm_service import call_llm
from app.services.data_normalizer import has_word




def _build_source_payload(filename: str, data: Dict[str, Any]) -> Dict[str, Any]:
    structured_data = data.get("structured_data", [])
    if structured_data is None:
        structured_data = []

    if not isinstance(structured_data, (list, dict)):
        structured_data = []

    return {
        "filename": filename,
        "raw_text": data.get("raw_text", "") or "",
        "structured_data": structured_data,
        "document_type": data.get("document_type", "unknown") or "unknown",
        "extraction_method": data.get("extraction_method", "none") or "none",
        "transcript_meta": data.get("transcript_meta", {}) or {},
    }


def _transcript_meta_from_sources(sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-file transcript metadata (programme/track, latest CGPA)."""
    merged: Dict[str, Any] = {}
    for document in sources:
        meta = document.get("transcript_meta", {}) if isinstance(document, dict) else {}
        for key in ("programme", "program_scope", "cgpa"):
            if meta.get(key):
                merged[key] = meta[key]
    return merged


def _normalize_filename(value: str) -> str:
    return str(value or "").strip().lower()


def _infer_regulation_metadata_from_filename(filename: str) -> Dict[str, Any]:
    normalized = _normalize_filename(filename)

    inferred = {
        "doc_type": "regulation",
        "regulation_scope": None,
        "program_scope": None,
        "policy_type": None,
        "is_preloaded": False,
    }

    if not normalized:
        return inferred

    if "travel" in normalized and "research" in normalized:
        inferred.update(
            {
                "regulation_scope": "MTECH_RESEARCH_TRAVEL_ASSISTANCE",
                "program_scope": "MTECH_RESEARCH_CSE",
                "policy_type": "research_funding",
            }
        )
        return inferred

    if (
        (has_word(normalized, "ta") and "policy" in normalized)
        or ("attendance" in normalized and "policy" in normalized)
        or "ta performance" in normalized
    ):
        inferred.update(
            {
                "regulation_scope": "TA_POLICY_PG",
                "policy_type": "ta_policy",
            }
        )
        return inferred

    if "internship" in normalized:
        inferred.update(
            {
                "regulation_scope": "INTERNSHIP_GUIDELINES_CSE_2024",
                "policy_type": "internship_policy",
            }
        )
        return inferred

    if (
        "cs & ai" in normalized
        or "cse ai" in normalized
        or "ai specialization" in normalized
        or (has_word(normalized, "ai") and "regulation" in normalized)
    ):
        inferred.update(
            {
                "regulation_scope": "MTECH_CSE_AI",
                "program_scope": "CSE_AI",
                "policy_type": "program_regulation",
            }
        )
        return inferred

    if "regulation" in normalized and (
        "cse" in normalized or "m.tech" in normalized or "mtech" in normalized
    ):
        inferred.update(
            {
                "regulation_scope": "MTECH_CSE_GEN",
                "program_scope": "CSE_GEN",
                "policy_type": "program_regulation",
            }
        )

    return inferred


def _build_regulation_source_payload(
    filename: str,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    payload = _build_source_payload(filename=filename, data=data)
    payload.update(_infer_regulation_metadata_from_filename(filename))
    return payload


def _documents_from_artifact_payload(artifact_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(artifact_data, dict) or not artifact_data:
        return []

    documents = artifact_data.get("documents", [])
    if isinstance(documents, list):
        return [doc for doc in documents if isinstance(doc, dict)]

    if any(
        key in artifact_data
        for key in ("raw_text", "structured_data", "document_type", "extraction_method")
    ):
        return [artifact_data]

    return []


def _load_plural_or_legacy_artifact(
    session_id: str,
    plural_key: str,
    legacy_key: str,
) -> List[Dict[str, Any]]:
    plural_artifact = load_session_artifact(
        session_id=session_id,
        artifact_type="upload_processing",
        artifact_key=plural_key,
    )
    plural_documents = _documents_from_artifact_payload(plural_artifact)
    if plural_documents:
        return plural_documents

    legacy_artifact = load_session_artifact(
        session_id=session_id,
        artifact_type="upload_processing",
        artifact_key=legacy_key,
    )
    return _documents_from_artifact_payload(legacy_artifact)


def _merge_source_text(source_documents: List[Dict[str, Any]]) -> str:
    text_blocks = []
    for document in source_documents:
        raw_text = (document.get("raw_text", "") or "").strip()
        if raw_text:
            text_blocks.append(raw_text)
    return "\n\n".join(text_blocks)


def _merge_transcript_structured_data(
    transcript_sources: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    merged_rows: List[Dict[str, Any]] = []

    for document in transcript_sources:
        structured_data = document.get("structured_data", [])
        if isinstance(structured_data, list):
            merged_rows.extend(row for row in structured_data if isinstance(row, dict))

    return merged_rows


def _build_conversation_continuity(
    recent_chat_history: List[Dict[str, Any]],
    limit: int = 4,
) -> List[Dict[str, str]]:
    continuity: List[Dict[str, str]] = []

    for turn in recent_chat_history[-limit:]:
        if not isinstance(turn, dict):
            continue

        user_message = str(turn.get("user_message", "") or "").strip()
        assistant_message = str(turn.get("assistant_message", "") or "").strip()
        intent = str(turn.get("intent", "") or "").strip()

        if not user_message and not assistant_message:
            continue

        continuity.append(
            {
                "user": user_message,
                "assistant": assistant_message,
                "intent": intent,
            }
        )

    return continuity


def _build_conversation_reference_text(
    recent_chat_history: List[Dict[str, Any]],
    limit: int = 4,
) -> str:
    lines: List[str] = []

    for index, turn in enumerate(recent_chat_history[-limit:], start=1):
        if not isinstance(turn, dict):
            continue

        user_message = str(turn.get("user_message", "") or "").strip()
        assistant_message = str(turn.get("assistant_message", "") or "").strip()

        if user_message:
            lines.append(f"Turn {index} user: {user_message}")
        if assistant_message:
            lines.append(f"Turn {index} assistant: {assistant_message}")

    return "\n".join(lines)


def _collapse_source_value(
    source_documents: List[Dict[str, Any]],
    key: str,
    default: str,
) -> str:
    values: List[str] = []

    for document in source_documents:
        value = str(document.get(key, "") or "").strip()
        if value and value not in values:
            values.append(value)

    if not values:
        return default
    if len(values) == 1:
        return values[0]
    return "multiple"


def _build_regulation_source_names_for_retrieval(
    query_context: Dict[str, Any],
    regulation_sources: List[Dict[str, Any]],
) -> List[str]:
    if not regulation_sources:
        return []

    # If the planner has already narrowed retrieval to explicit regulation scopes,
    # let scoped retrieval search globally instead of restricting to only uploaded docs.
    if query_context.get("regulation_scopes"):
        return []

    source_names: List[str] = []
    for document in regulation_sources:
        filename = str(document.get("filename", "")).strip()
        if filename and filename not in source_names:
            source_names.append(filename)

    return source_names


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


async def _process_uploads(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()

    resume_file = state.get("resume_file")

    transcript_files = state.get("transcript_files", []) or []
    regulation_files = state.get("regulation_files", []) or []

    legacy_transcript_file = state.get("transcript_file")
    legacy_regulation_file = state.get("regulation_file")

    if not transcript_files and legacy_transcript_file is not None:
        transcript_files = [legacy_transcript_file]

    if not regulation_files and legacy_regulation_file is not None:
        regulation_files = [legacy_regulation_file]

    resume_data: Dict[str, Any] = {}
    transcript_sources: List[Dict[str, Any]] = []
    regulation_sources: List[Dict[str, Any]] = []

    resume_loaded_from_session = False
    transcript_loaded_from_session = False
    regulation_loaded_from_session = False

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
        resume_loaded_from_session = bool(resume_data)

    if transcript_files:
        for transcript_file in transcript_files:
            extracted_data = await extract_upload_file_data(
                transcript_file,
                expected_document_type="transcript",
            )
            transcript_sources.append(
                _build_source_payload(
                    filename=getattr(transcript_file, "filename", None)
                    or getattr(transcript_file, "name", None)
                    or "transcript.pdf",
                    data=extracted_data,
                )
            )
    elif session_id:
        transcript_sources = _load_plural_or_legacy_artifact(
            session_id=session_id,
            plural_key="transcripts",
            legacy_key="transcript",
        )
        transcript_loaded_from_session = bool(transcript_sources)

    if regulation_files:
        for regulation_file in regulation_files:
            extracted_data = await extract_upload_file_data(
                regulation_file,
                expected_document_type="regulation",
            )
            regulation_sources.append(
                _build_regulation_source_payload(
                    filename=getattr(regulation_file, "filename", None)
                    or getattr(regulation_file, "name", None)
                    or "regulation.pdf",
                    data=extracted_data,
                )
            )
    elif session_id:
        regulation_sources = _load_plural_or_legacy_artifact(
            session_id=session_id,
            plural_key="regulations",
            legacy_key="regulation",
        )
        regulation_loaded_from_session = bool(regulation_sources)

    transcript_text = _merge_source_text(transcript_sources)
    regulation_text = _merge_source_text(regulation_sources)
    transcript_structured_data = _merge_transcript_structured_data(transcript_sources)

    transcript_filenames = [
        document.get("filename", "transcript.pdf") for document in transcript_sources
    ]
    regulation_filenames = [
        document.get("filename", "regulation.pdf") for document in regulation_sources
    ]

    return {
        **state,
        "resume_text": resume_data.get("raw_text", ""),
        "transcript_text": transcript_text,
        "regulation_text": regulation_text,
        "resume_structured_data": resume_data.get("structured_data", {}),
        "transcript_structured_data": transcript_structured_data,
        "transcript_sources": transcript_sources,
        "transcript_meta": _transcript_meta_from_sources(transcript_sources),
        "regulation_sources": regulation_sources,
        "upload_processing": {
            **state.get("upload_processing", {}),
            "resume_uploaded": bool(resume_file) or bool(resume_data),
            "transcript_uploaded": bool(transcript_files) or bool(transcript_sources),
            "regulation_uploaded": bool(regulation_files) or bool(regulation_sources),
            "resume_extraction_method": resume_data.get("extraction_method", "none"),
            "transcript_extraction_method": _collapse_source_value(
                transcript_sources,
                "extraction_method",
                "none",
            ),
            "regulation_extraction_method": _collapse_source_value(
                regulation_sources,
                "extraction_method",
                "none",
            ),
            "resume_document_type": resume_data.get("document_type", "unknown"),
            "transcript_document_type": _collapse_source_value(
                transcript_sources,
                "document_type",
                "unknown",
            ),
            "regulation_document_type": _collapse_source_value(
                regulation_sources,
                "document_type",
                "unknown",
            ),
            "resume_loaded_from_session": resume_file is None and bool(resume_data),
            "transcript_loaded_from_session": transcript_loaded_from_session,
            "regulation_loaded_from_session": regulation_loaded_from_session,
            "transcript_file_count": len(transcript_sources),
            "regulation_file_count": len(regulation_sources),
            "transcript_filenames": transcript_filenames,
            "regulation_filenames": regulation_filenames,
        },
        "memory_context": {
            **state.get("memory_context", {}),
            "uploaded_artifact_context": {
                "resume_available": bool(resume_data),
                "resume_source": (
                    "current_upload"
                    if resume_file is not None
                    else ("session_memory" if resume_data else "none")
                ),
                "transcript_available": bool(transcript_sources),
                "transcript_source": (
                    "current_upload"
                    if transcript_files
                    else ("session_memory" if transcript_sources else "none")
                ),
                "transcript_file_count": len(transcript_sources),
                "transcript_filenames": transcript_filenames,
                "regulation_available": bool(regulation_sources),
                "regulation_source": (
                    "current_upload"
                    if regulation_files
                    else ("session_memory" if regulation_sources else "none")
                ),
                "regulation_file_count": len(regulation_sources),
                "regulation_filenames": regulation_filenames,
            },
        },
        "reasoning": {
            **state.get("reasoning", {}),
            "uploads_processed": True,
            "resume_reused_from_session": resume_loaded_from_session,
            "transcript_reused_from_session": transcript_loaded_from_session,
            "regulation_reused_from_session": regulation_loaded_from_session,
        },
    }


async def process_optional_uploads_node(state: AdvisorState) -> AdvisorState:
    """Read this turn's uploads; anything not uploaded is filled from the local student profile."""
    result = await _process_uploads(state)
    profile_id = (state.get("profile_id") or "").strip()
    if not profile_id:
        return result
    from app.memory import profile_store
    from app.services.profile_service import profile_context

    profile = profile_store.get_profile(profile_id)
    if not profile:
        return result
    context = profile_context(profile)
    result["student_profile"] = context
    if not result.get("transcript_structured_data") and context["completed_courses"]:
        result["transcript_structured_data"] = context["completed_courses"]
        result["transcript_meta"] = {**(result.get("transcript_meta") or {}), "cgpa": context["cgpa"],
                                     "terms": context["terms"], "program_scope": context["track"] or "",
                                     "course_count": len(context["completed_courses"]), "source": "profile"}
    resume = result.get("resume_structured_data") or {}
    if not (isinstance(resume, dict) and resume.get("skills")) and context["skills"]:
        meta = profile.get("meta") or {}
        result["resume_structured_data"] = {
            "skills": context["skills"], "canonical_skills": context["skills"], "interests": context["interests"],
            "10th": {"marks": meta.get("tenth_marks") or "N/A"}, "12th": {"marks": meta.get("twelfth_marks") or "N/A"},
            "projects": (meta.get("highlights") or {}).get("projects") or [], "work_experience": [],
        }
    return result


def store_or_update_uploaded_data_node(state: AdvisorState) -> AdvisorState:
    session_id = (state.get("session_id") or "").strip()
    student_roll_number = state.get("student_roll_number")
    resume_file = state.get("resume_file")

    transcript_files = state.get("transcript_files", []) or []
    regulation_files = state.get("regulation_files", []) or []

    legacy_transcript_file = state.get("transcript_file")
    legacy_regulation_file = state.get("regulation_file")

    if not transcript_files and legacy_transcript_file is not None:
        transcript_files = [legacy_transcript_file]

    if not regulation_files and legacy_regulation_file is not None:
        regulation_files = [legacy_regulation_file]

    resume_structured_data = state.get("resume_structured_data", {})
    transcript_structured_data = state.get("transcript_structured_data", [])
    regulation_text = (state.get("regulation_text") or "").strip()

    transcript_sources = state.get("transcript_sources", []) or []
    regulation_sources = state.get("regulation_sources", []) or []

    resume_store_info = state.get("resume_store_info", {})
    transcript_store_info = state.get("transcript_store_info", {})
    regulation_store_info = state.get("regulation_store_info", {})

    transcript_store_infos = state.get("transcript_store_infos", []) or []
    regulation_store_infos = state.get("regulation_store_infos", []) or []
    regulation_chunks = state.get("regulation_chunks", []) or []

    has_current_resume_upload = resume_file is not None
    has_current_transcript_uploads = bool(transcript_files)
    has_current_regulation_uploads = bool(regulation_files)

    if has_current_resume_upload and resume_structured_data:
        # Uploaded resumes are personal data: keep them in this session's
        # artifacts only (saved below), never in the shared institutional files.
        resume_store_info = {
            "record_key": student_roll_number or "session",
            "stored": True,
            "storage": "session_artifact",
            "filename": getattr(resume_file, "filename", None),
        }

    if has_current_transcript_uploads and transcript_sources:
        transcript_store_infos = []
        for document in transcript_sources:
            structured_rows = document.get("structured_data", [])
            row_count = len(structured_rows) if isinstance(structured_rows, list) else 0

            transcript_store_infos.append(
                {
                    "record_key": student_roll_number,
                    "stored": False,
                    "message": "Transcript CSV upsert not implemented yet.",
                    "row_count": row_count,
                    "filename": document.get("filename", "transcript.pdf"),
                }
            )

        transcript_store_info = {
            "record_key": student_roll_number,
            "stored": False,
            "message": "Transcript CSV upsert not implemented yet.",
            "row_count": len(transcript_structured_data),
            "file_count": len(transcript_store_infos),
        }

    if has_current_regulation_uploads and regulation_sources and regulation_text:
        regulation_store_infos = []
        regulation_chunks = []

        for document in regulation_sources:
            source_name = document.get("filename", "regulation.pdf")
            source_text = (document.get("raw_text", "") or "").strip()

            if not source_text:
                continue

            inferred_metadata = _infer_regulation_metadata_from_filename(source_name)

            document_chunks = document_chunker.chunk_regulation_text(
                text=source_text,
                source_name=source_name,
            )

            store_info = chroma_regulation_store.store_regulation_chunks(
                chunks=document_chunks,
                source_name=source_name,
                doc_type=inferred_metadata.get("doc_type", "regulation"),
                regulation_scope=inferred_metadata.get("regulation_scope"),
                program_scope=inferred_metadata.get("program_scope"),
                policy_type=inferred_metadata.get("policy_type"),
                is_preloaded=False,
                extra_metadata={
                    "extraction_method": document.get("extraction_method", "unknown"),
                    "upload_source": "session_upload",
                },
            )

            regulation_store_infos.append(
                {
                    **store_info,
                    "filename": source_name,
                    "chunk_count": len(document_chunks),
                    "inferred_regulation_scope": inferred_metadata.get("regulation_scope"),
                    "inferred_program_scope": inferred_metadata.get("program_scope"),
                    "inferred_policy_type": inferred_metadata.get("policy_type"),
                }
            )
            regulation_chunks.extend(document_chunks)

        total_stored_count = sum(
            int(info.get("stored_count", 0)) for info in regulation_store_infos
        )

        regulation_store_info = {
            "stored_count": total_stored_count,
            "source_count": len(regulation_store_infos),
            "source_names": [
                info.get("source_name", info.get("filename", "regulation.pdf"))
                for info in regulation_store_infos
            ],
            "regulation_scopes": [
                info.get("inferred_regulation_scope")
                for info in regulation_store_infos
                if info.get("inferred_regulation_scope")
            ],
            "collection_name": (
                regulation_store_infos[0].get("collection_name")
                if regulation_store_infos
                else chroma_regulation_store.collection_name
            ),
        }

    if session_id and has_current_resume_upload and resume_structured_data:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="resume",
            artifact_data={
                "raw_text": state.get("resume_text", ""),
                "structured_data": resume_structured_data,
                "document_type": "resume",
                "extraction_method": state.get("upload_processing", {}).get(
                    "resume_extraction_method",
                    "unknown",
                ),
            },
        )

    if session_id and has_current_transcript_uploads and transcript_sources:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="transcripts",
            artifact_data={
                "documents": transcript_sources,
            },
        )

    if session_id and has_current_regulation_uploads and regulation_sources:
        save_session_artifact(
            session_id=session_id,
            artifact_type="upload_processing",
            artifact_key="regulations",
            artifact_data={
                "documents": regulation_sources,
                "store_infos": regulation_store_infos,
            },
        )

    return {
        **state,
        "resume_store_info": resume_store_info,
        "transcript_store_info": transcript_store_info,
        "regulation_store_info": regulation_store_info,
        "transcript_store_infos": transcript_store_infos,
        "regulation_store_infos": regulation_store_infos,
        "regulation_chunks": regulation_chunks,
        "upload_processing": {
            **state.get("upload_processing", {}),
            "resume_stored": bool(resume_store_info.get("record_key")),
            "transcript_stored": any(
                info.get("stored", False) for info in transcript_store_infos
            ),
            "regulation_stored": any(
                int(info.get("stored_count", 0)) > 0 for info in regulation_store_infos
            ),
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
    requires_academic_analysis = query_context.get(
        "requires_academic_analysis",
        False,
    )
    requires_career_analysis = query_context.get(
        "requires_career_analysis",
        False,
    )
    requires_regulation_retrieval = query_context.get(
        "requires_regulation_retrieval",
        False,
    )

    user_context = {
        **state.get("user_context", {}),
        "student_roll_number": student_roll_number,
        "career_preference": career_preference,
        "resume_uploaded": state.get("upload_processing", {}).get(
            "resume_uploaded",
            False,
        ),
        "transcript_uploaded": state.get("upload_processing", {}).get(
            "transcript_uploaded",
            False,
        ),
        "resume_structured": state.get("resume_structured_data", {}),
        "transcript_structured": state.get("transcript_structured_data", []),
        "transcript_meta": state.get("transcript_meta", {}),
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
        "student_grade_records": loaded_institutional_context.get(
            "student_grade_records",
            [],
        ),
        "student_resume_record": loaded_institutional_context.get(
            "student_resume_record",
            {},
        ),
        "course_catalog_subset": loaded_institutional_context.get(
            "course_catalog_subset",
            [],
        ),
        "course_grade_reviews": loaded_institutional_context.get(
            "course_grade_reviews",
            [],
        ),
        "academic_rule_context": loaded_institutional_context.get(
            "academic_rule_context",
            {},
        ),
        "graph_program_rule_context": loaded_institutional_context.get(
            "graph_program_rule_context",
            {},
        ),
        "semantic_course_matches": loaded_institutional_context.get(
            "semantic_course_matches",
            [],
        ),
        "placement_records_subset": loaded_institutional_context.get(
            "placement_records_subset",
            [],
        ),
        "superset_company_subset": loaded_institutional_context.get(
            "superset_company_subset",
            [],
        ),
        "project_opportunities_subset": loaded_institutional_context.get(
            "project_opportunities_subset",
            [],
        ),
    }

    retrieved_context = {
        **state.get("retrieved_context", {}),
        "graph_course_context": loaded_institutional_context.get(
            "graph_course_context",
            [],
        ),
        "graph_profile_context": loaded_institutional_context.get(
            "graph_profile_context",
            {},
        ),
        "graph_company_matches": loaded_institutional_context.get(
            "graph_company_matches",
            [],
        ),
        "graph_project_matches": loaded_institutional_context.get(
            "graph_project_matches",
            [],
        ),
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

    semantic_course_matches = institutional_context.get("semantic_course_matches", [])
    normalized_semantic_matches = []
    for row in semantic_course_matches:
        if not isinstance(row, dict):
            continue
        normalized_semantic_matches.append(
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
    institutional_context["semantic_course_matches"] = normalized_semantic_matches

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
    regulation_sources = state.get("regulation_sources", []) or []

    if not user_query:
        return {
            **state,
            "retrieved_context": {
                **state.get("retrieved_context", {}),
                "regulation_chunks": [],
                "regulation_summary": "",
                "retrieval_evidence": [],
                "regulation_applied_filters": {},
            },
            "retrieved_regulation_chunks": [],
            "retrieved_regulation_context": "",
            "reasoning": {
                **state.get("reasoning", {}),
                "regulation_retrieval_completed": False,
                "regulation_retrieval_reason": "empty_user_query",
            },
        }

    source_names = _build_regulation_source_names_for_retrieval(
        query_context=query_context,
        regulation_sources=regulation_sources,
    )

    retrieval_result = retrieve_regulation_context(
        user_query,
        n_results=4,
        query_context=query_context,
        source_names=source_names or None,
    )

    retrieved_chunks = retrieval_result.get("retrieved_chunks", [])
    retrieved_context_text = retrieval_result.get("retrieved_context", "")
    applied_filters = retrieval_result.get("applied_filters", {})
    retrieval_warning = str(
        retrieval_result.get("retrieval_warning", "") or ""
    ).strip()

    retrieval_evidence = []
    for chunk in retrieved_chunks:
        retrieval_evidence.append(
            {
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "distance": chunk.get("distance"),
            }
        )

    filter_notes: List[str] = []
    if applied_filters.get("regulation_scopes"):
        filter_notes.append(
            f"scopes={','.join(applied_filters.get('regulation_scopes', []))}"
        )
    if applied_filters.get("source_names"):
        filter_notes.append(
            f"sources={len(applied_filters.get('source_names', []))}"
        )
    if applied_filters.get("is_preloaded") is not None:
        filter_notes.append(
            f"is_preloaded={applied_filters.get('is_preloaded')}"
        )

    regulation_summary = (
        f"Retrieved {len(retrieved_chunks)} regulation chunk(s) "
        f"for intent '{query_context.get('intent', 'general_query')}'"
        + (f" with filters ({'; '.join(filter_notes)})." if filter_notes else ".")
    )

    return {
        **state,
        "retrieved_context": {
            **state.get("retrieved_context", {}),
            "regulation_chunks": retrieved_chunks,
            "regulation_summary": regulation_summary,
            "retrieval_evidence": retrieval_evidence,
            "regulation_applied_filters": applied_filters,
            "regulation_retrieval_warning": retrieval_warning,
        },
        "retrieved_regulation_chunks": retrieved_chunks,
        "retrieved_regulation_context": retrieved_context_text,
        "reasoning": {
            **state.get("reasoning", {}),
            "regulation_retrieval_completed": True,
            "retrieved_regulation_chunk_count": len(retrieved_chunks),
            "retrieved_regulation_filters": applied_filters,
            "retrieved_regulation_warning": retrieval_warning,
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
    latest_turn_context = load_session_artifact(
        session_id=session_id,
        artifact_type="conversation_state",
        artifact_key="latest_turn_context",
    )
    conversation_continuity = _build_conversation_continuity(recent_chat_history)
    conversation_reference_text = _build_conversation_reference_text(
        recent_chat_history
    )

    message_count = len(full_history)
    needs_memory_summarization = len(full_history) >= 12
    memory_context = {
        "recent_chat_history": recent_chat_history,
        "session_summary": session_summary,
        "latest_turn_context": latest_turn_context,
        "conversation_continuity": conversation_continuity,
        "conversation_reference_text": conversation_reference_text,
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
            "session_summary_loaded": bool(session_summary),
            "latest_turn_context_loaded": bool(latest_turn_context),
            "conversation_continuity_turns": len(conversation_continuity),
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
        role="planner",
        json_mode=True,
    )

    parsed_summary = extract_json(llm_output)

    if not parsed_summary:
        parsed_summary = existing_summary

    print("\n" + "=" * 80)
    print(f"[MEMORY SUMMARY DEBUG] session_id={session_id}")
    print(f"[MEMORY SUMMARY DEBUG] older_chat_turns={len(older_chat_history)}")
    print("[MEMORY SUMMARY DEBUG] raw_llm_output:")
    print(llm_output)
    print("[MEMORY SUMMARY DEBUG] parsed_summary:")
    print(json.dumps(parsed_summary, indent=2, ensure_ascii=False))
    print("=" * 80 + "\n")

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
