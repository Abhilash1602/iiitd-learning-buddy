import json
import re
from app.graph.state import AdvisorState
from app.services.llm_service import call_ollama,call_llm
from app.prompts.intent_prompt import build_intent_prompt
from app.core.config import VALID_INTENTS
from app.services.document_extractor import extract_upload_file_data
from app.services.document_chunker import document_chunker
from app.services.chromadb_store import chroma_regulation_store
from app.services.document_retriever import retrieve_regulation_context

def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {"intent": "general_query"}
    return {"intent": "general_query"}

def detect_intent_node(state: AdvisorState) -> AdvisorState:
    message = state.get("message", "")

    prompt = build_intent_prompt(message)

    print("********************calling llm for intent classification with prompt:")

    llm_output = call_llm(prompt, system_prompt="You are an intent classification system for an academic advisor chatbot.")

    parsed = extract_json(llm_output)
    intent = parsed.get("intent", "general_query")
    

    if intent not in VALID_INTENTS:
        intent = "general_query"

    return {
        **state,
        "intent": intent,
        "reasoning": {
            **state.get("reasoning", {}),
            "intent_raw_output": llm_output
        }
    }

async def extract_documents_node(state: AdvisorState) -> AdvisorState:
    resume_file = state.get("resume_file")
    transcript_file = state.get("transcript_file")
    regulation_file = state.get("regulation_file")

    resume_data = await extract_upload_file_data(resume_file)
    transcript_data = await extract_upload_file_data(transcript_file)
    regulation_data = await extract_upload_file_data(regulation_file)

    return {
        **state,
        "resume_text": resume_data.get("raw_text", ""),
        "transcript_text": transcript_data.get("raw_text", ""),
        "regulation_text": regulation_data.get("raw_text", "")
    }


async def process_regulations_node(state: AdvisorState) -> AdvisorState:
    regulation_text = state.get("regulation_text", "").strip()
    regulation_file = state.get("regulation_file")

    print("**** processing regulation")

    if not regulation_text:
        return {
            **state,
            "regulation_chunks": [],
        }

    source_name = "regulation.pdf"
    if regulation_file is not None and getattr(regulation_file, "filename", None):
        source_name = regulation_file.filename

    regulation_chunks = document_chunker.chunk_text(
        text=regulation_text,
        source_name=source_name
    )

    store_info = chroma_regulation_store.store_regulation_chunks(
        chunks=regulation_chunks,
        source_name=source_name
    )

    return {
        **state,
        "regulation_chunks": regulation_chunks,
        "regulation_store_info": store_info,
    }

async def retrieve_regulation_context_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "").strip()

    if not user_query:
        return {
            **state,
            "retrieved_regulation_chunks": [],
            "retrieved_regulation_context": ""
        }
    print("**** retrieving regulation***")
    result = retrieve_regulation_context(user_query, n_results=4)

    return {
        **state,
        "retrieved_regulation_chunks": result.get("retrieved_chunks", []),
        "retrieved_regulation_context": result.get("retrieved_context", "")
    }