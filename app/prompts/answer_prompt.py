import json
from typing import Any, Dict


def _format_query_context(query_context: Dict[str, Any]) -> str:
    if not query_context:
        return "No planner context available."
    try:
        return json.dumps(query_context, indent=2)
    except Exception:
        return str(query_context)


def build_regulation_answer_prompt(
    user_query: str,
    retrieved_regulation_context: str,
    neo4j_context: str = "",
    query_context: Dict[str, Any] | None = None,
) -> str:
    return f"""
User question:
{user_query}

Planner context:
{_format_query_context(query_context or {})}

Retrieved regulation context:
{retrieved_regulation_context}

Knowledge Graph context:
{neo4j_context or "No Knowledge Graph context available."}

Answer the question using the retrieved regulation context first.
Use the Knowledge Graph context only if it helps personalize or clarify the answer.
If the retrieved regulation context is insufficient, clearly say that the uploaded regulations do not contain enough information for a confident answer.
Keep the answer clear, accurate, and concise.
""".strip()


def build_general_answer_prompt(
    user_query: str,
    intent: str,
    resume_text: str,
    transcript_text: str,
    neo4j_context: str,
    query_context: Dict[str, Any] | None = None,
    resume_structured_data: Dict[str, Any] | None = None,
) -> str:
    structured_resume = resume_structured_data or {}

    return f"""
User question:
{user_query}

Detected intent:
{intent}

Planner context:
{_format_query_context(query_context or {})}

Knowledge Graph student profile:
{neo4j_context or "No Knowledge Graph context available."}

Resume text:
{resume_text or "No resume uploaded."}

Structured resume data:
{json.dumps(structured_resume, indent=2) if structured_resume else "No structured resume data available."}

Transcript text:
{transcript_text or "No transcript uploaded."}

Answer the user's question clearly and helpfully.
Use the Knowledge Graph profile as the primary personalized context when available.
Use transcript and resume evidence to refine the answer.
If the available information is insufficient, say so clearly instead of guessing.
Keep the answer concise and practical.
""".strip()


REGULATION_SYSTEM_PROMPT = "You are a helpful IIIT-Delhi academic regulations advisor."
GENERAL_SYSTEM_PROMPT = "You are a helpful IIIT-Delhi academic advisor."
