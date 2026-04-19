import json
import re

from app.core.config import VALID_INTENTS
from app.graph.state import AdvisorState
from app.prompts.intent_prompt import build_intent_prompt
from app.services.chromadb_store import chroma_regulation_store
from app.services.document_chunker import document_chunker
from app.services.document_extractor import extract_upload_file_data
from app.services.document_retriever import retrieve_regulation_context
from app.services.llm_service import call_llm


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {"intent": "general_query"}
    return {"intent": "general_query"}


def detect_intent_node(state: AdvisorState) -> AdvisorState:
    """
    Legacy fallback intent detector.
    The new graph primarily uses query_planner_node, but we keep this
    for compatibility and debugging.
    """
    message = state.get("message", "")
    prompt = build_intent_prompt(message)

    llm_output = call_llm(
        prompt,
        system_prompt="You are an intent classification system for an academic advisor chatbot.",
    )

    parsed = extract_json(llm_output)
    intent = parsed.get("intent", "general_query")

    if intent not in VALID_INTENTS:
        intent = "general_query"

    return {
        **state,
        "intent": intent,
        "reasoning": {
            **state.get("reasoning", {}),
            "intent_raw_output": llm_output,
        },
    }


async def extract_documents_node(state: AdvisorState) -> AdvisorState:
    resume_file = state.get("resume_file")
    transcript_file = state.get("transcript_file")
    regulation_file = state.get("regulation_file")

    resume_data = await extract_upload_file_data(
        resume_file,
        expected_document_type="resume",
    )
    transcript_data = await extract_upload_file_data(
        transcript_file,
        expected_document_type="transcript",
    )
    regulation_data = await extract_upload_file_data(
        regulation_file,
        expected_document_type="regulation",
    )

    return {
        **state,
        "resume_text": resume_data.get("raw_text", ""),
        "transcript_text": transcript_data.get("raw_text", ""),
        "regulation_text": regulation_data.get("raw_text", ""),
        "resume_structured_data": resume_data.get("structured_data", {}),
        "transcript_structured_data": transcript_data.get("structured_data", []),
        "reasoning": {
            **state.get("reasoning", {}),
            "documents_extracted": True,
            "resume_extraction_method": resume_data.get("extraction_method", "none"),
            "transcript_extraction_method": transcript_data.get("extraction_method", "none"),
            "regulation_extraction_method": regulation_data.get("extraction_method", "none"),
        },
    }


async def process_regulations_node(state: AdvisorState) -> AdvisorState:
    regulation_text = state.get("regulation_text", "").strip()
    regulation_file = state.get("regulation_file")

    if not regulation_text:
        return {
            **state,
            "regulation_chunks": [],
            "regulation_store_info": {},
        }

    source_name = "regulation.pdf"
    if regulation_file is not None and getattr(regulation_file, "filename", None):
        source_name = regulation_file.filename

    regulation_chunks = document_chunker.chunk_regulation_text(
        text=regulation_text,
        source_name=source_name,
    )

    store_info = chroma_regulation_store.store_regulation_chunks(
        chunks=regulation_chunks,
        source_name=source_name,
    )

    return {
        **state,
        "regulation_chunks": regulation_chunks,
        "regulation_store_info": store_info,
        "reasoning": {
            **state.get("reasoning", {}),
            "regulations_processed": True,
            "regulation_chunk_count": len(regulation_chunks),
        },
    }


async def retrieve_regulation_context_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "").strip()

    if not user_query:
        return {
            **state,
            "retrieved_regulation_chunks": [],
            "retrieved_regulation_context": "",
        }

    result = retrieve_regulation_context(user_query, n_results=4)

    return {
        **state,
        "retrieved_regulation_chunks": result.get("retrieved_chunks", []),
        "retrieved_regulation_context": result.get("retrieved_context", ""),
        "reasoning": {
            **state.get("reasoning", {}),
            "regulation_context_retrieved": True,
            "retrieved_regulation_chunk_count": len(result.get("retrieved_chunks", [])),
        },
    }
