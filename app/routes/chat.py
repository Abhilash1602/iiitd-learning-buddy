"""Chat API.

POST   /chat/query                 one-shot answer (JSON)
POST   /chat/stream                Server-Sent Events: node progress, then the verified answer
GET    /chat/session/{id}/history  previous turns, so a UI can reload a conversation
DELETE /chat/session/{id}          delete everything stored for a session ("delete my data")
"""

from __future__ import annotations

import io
import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import Headers

from app.core.config import DEFAULT_PROGRAM_SCOPE
from app.graph.builder import build_graph
from app.graph.schemas.pathway_graph import PathwayGraphPayload
from app.memory.session_store import (
    append_session_turn,
    delete_session_data,
    load_session_history,
    save_session_artifact,
)
from app.prompts.tool_facts import compact_tool_results

logger = logging.getLogger(__name__)
router = APIRouter()

advisor_graph = build_graph()

# Student-facing labels for progress events.
NODE_LABELS = {
    "ingest_user_request": "Reading your question",
    "load_session_memory": "Loading conversation memory",
    "summarize_session_memory": "Summarizing earlier conversation",
    "process_optional_uploads": "Reading uploaded documents",
    "store_or_update_uploaded_data": "Saving documents to this session",
    "query_planner": "Planning how to answer",
    "load_relevant_context_based_on_intent": "Loading IIITD course and placement data",
    "normalize_and_prepare_context": "Preparing evidence",
    "run_advisor_tools": "Running degree audit and matching",
    "retrieve_regulation_context": "Searching the regulations",
    "academic_analyzer": "Academic analysis",
    "profile_career_analyzer": "Career analysis",
    "pathway_planner": "Building your pathway",
    "final_advisor_synthesizer": "Writing the answer",
    "verify_answer": "Checking the answer against the course directory",
}
INTERNAL_NODES = {"analysis_fanout", "analysis_join"}


class ChatResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    program_scope: Optional[str] = None
    pathway_graph: Optional[PathwayGraphPayload] = None
    advisor_facts: Dict[str, Any] = {}
    citations: List[Dict[str, Any]] = []
    verification: Dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _initial_state(message: str, session_id: str, career_preference: Optional[str],
                   specialization: Optional[str], resume_file: Optional[UploadFile],
                   transcript_files: List[UploadFile], regulation_files: List[UploadFile],
                   profile_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "profile_id": (profile_id or "").strip() or None,
        "message": message,
        "session_id": session_id,
        "student_roll_number": None,  # personal data comes only from uploads, never from IIITD records
        "career_preference": career_preference or "Placement",
        "specialization": specialization or DEFAULT_PROGRAM_SCOPE,
        "resume_file": resume_file,
        "transcript_files": transcript_files,
        "regulation_files": regulation_files,
    }


async def _snapshot_upload(upload: Optional[UploadFile]) -> Optional[UploadFile]:
    """Copy an upload into memory; a streaming response outlives the request's temp files."""
    if upload is None:
        return None
    data = await upload.read()
    return UploadFile(file=io.BytesIO(data), filename=upload.filename,
                      headers=Headers({"content-type": upload.content_type or "application/octet-stream"}))


def _citations(final_state: Dict[str, Any], limit: int = 5) -> List[Dict[str, Any]]:
    citations = []
    for chunk in (final_state.get("retrieved_regulation_chunks") or [])[:limit]:
        meta = chunk.get("metadata") or {}
        citations.append({
            "source": meta.get("document_label") or meta.get("source_name") or meta.get("filename")
                      or chunk.get("source") or "IIITD regulation",
            "section": meta.get("section_heading") or chunk.get("section_heading") or "",
            "excerpt": str(chunk.get("text", ""))[:400],
        })
    return citations


def _response_payload(final_state: Dict[str, Any]) -> ChatResponse:
    query_context = final_state.get("query_context") or {}
    return ChatResponse(
        answer=final_state.get("final_answer") or "I could not generate a complete answer for this request.",
        intent=query_context.get("intent"),
        program_scope=query_context.get("program_scope"),
        pathway_graph=final_state.get("pathway_graph") or None,
        advisor_facts=compact_tool_results(final_state.get("tool_results")),
        citations=_citations(final_state),
        verification={k: v for k, v in (final_state.get("verification") or {}).items() if k != "feedback"},
    )


def _persist_turn(state: Dict[str, Any], final_state: Dict[str, Any], response: ChatResponse) -> None:
    session_id = state["session_id"]
    transcripts = state.get("transcript_files") or []
    regulations = state.get("regulation_files") or []
    resume = state.get("resume_file")
    try:
        append_session_turn(
            session_id=session_id,
            user_message=state["message"],
            assistant_message=response.answer,
            intent=response.intent or "",
            metadata={
                "career_preference": state.get("career_preference"),
                "specialization": state.get("specialization"),
                "program_scope": response.program_scope,
                "resume_uploaded": resume is not None,
                "transcript_file_count": len(transcripts),
                "regulation_file_count": len(regulations),
                "advisor_facts": response.advisor_facts,
                "citations": response.citations,
                "pathway_graph": response.pathway_graph.model_dump(mode="json") if response.pathway_graph else None,
                "verification": response.verification,
            },
        )
    except Exception as exc:
        logger.error("Session store: failed to append turn: %s", exc)

    try:
        save_session_artifact(
            session_id=session_id,
            artifact_type="conversation_state",
            artifact_key="latest_turn_context",
            artifact_data={
                "user_query": state["message"],
                "assistant_message": response.answer,
                "intent": response.intent or "",
                "query_context": final_state.get("query_context") or {},
                "academic_analysis": final_state.get("academic_analysis") or {},
                "profile_career_analysis": final_state.get("profile_career_analysis") or {},
                "pathway_graph": final_state.get("pathway_graph") or {},
                "final_response_context": final_state.get("final_response_context") or {},
            },
        )
    except Exception as exc:
        logger.error("Session store: failed to save latest_turn_context: %s", exc)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@router.post("/chat/query", response_model=ChatResponse)
async def chat_query(
    message: str = Form(...),
    session_id: str = Form(...),
    career_preference: Optional[str] = Form("Placement"),
    specialization: Optional[str] = Form(None),
    profile_id: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
    transcript_files: Optional[List[UploadFile]] = File(None),
    regulation_files: Optional[List[UploadFile]] = File(None),
):
    state = _initial_state(message, session_id, career_preference, specialization, resume_file,
                           transcript_files or [], regulation_files or [], profile_id)
    final_state = await advisor_graph.ainvoke(state)
    response = _response_payload(final_state)
    _persist_turn(state, final_state, response)
    return response


@router.post("/chat/stream")
async def chat_stream(
    message: str = Form(...),
    session_id: str = Form(...),
    career_preference: Optional[str] = Form("Placement"),
    specialization: Optional[str] = Form(None),
    profile_id: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
    transcript_files: Optional[List[UploadFile]] = File(None),
    regulation_files: Optional[List[UploadFile]] = File(None),
):
    """Stream `progress` events as graph nodes finish, then one `answer` event.

    The answer is sent whole because it is verified after generation; streaming
    raw tokens would show students text that may still be rejected.
    """
    state = _initial_state(
        message, session_id, career_preference, specialization,
        await _snapshot_upload(resume_file),
        [await _snapshot_upload(f) for f in transcript_files or []],
        [await _snapshot_upload(f) for f in regulation_files or []],
        profile_id,
    )

    async def events() -> AsyncIterator[str]:
        started = time.perf_counter()
        final_state: Dict[str, Any] = {}
        try:
            async for mode, chunk in advisor_graph.astream(state, stream_mode=["updates", "values"]):
                if mode == "values":
                    final_state = chunk
                    continue
                for node in chunk or {}:
                    if node in INTERNAL_NODES:
                        continue
                    yield _sse("progress", {"node": node, "label": NODE_LABELS.get(node, node),
                                            "elapsed_s": round(time.perf_counter() - started, 2)})
            response = _response_payload(final_state)
            _persist_turn(state, final_state, response)
            yield _sse("answer", {**response.model_dump(mode="json"),
                                  "elapsed_s": round(time.perf_counter() - started, 2)})
        except Exception as exc:  # surface failures to the UI instead of a dropped connection
            logger.exception("Streaming chat failed")
            yield _sse("error", {"message": f"The advisor failed: {type(exc).__name__}: {exc}"})
        yield _sse("done", {})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/chat/session/{session_id}/history")
async def chat_history(session_id: str, limit: int = 50):
    turns = load_session_history(session_id, limit=limit)
    return {"session_id": session_id, "turns": turns}


@router.delete("/chat/session/{session_id}")
async def delete_session(session_id: str):
    result = delete_session_data(session_id)
    if not any(result["deleted"].values()):
        raise HTTPException(status_code=404, detail="No stored data for this session.")
    return result
