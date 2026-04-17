from app.graph.state import AdvisorState
from app.prompts.answer_prompt import (
    GENERAL_SYSTEM_PROMPT,
    REGULATION_SYSTEM_PROMPT,
    build_general_answer_prompt,
    build_regulation_answer_prompt,
)
from app.services.llm_service import call_llm


def generate_answer_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "")
    intent = state.get("intent", "general_query")

    resume_text = state.get("resume_text", "")
    transcript_text = state.get("transcript_text", "")
    neo4j_context = state.get("neo4j_context", "")
    query_context = state.get("query_context", {})
    resume_structured_data = state.get("resume_structured_data", {})
    retrieved_regulation_context = state.get("retrieved_regulation_context", "")

    if intent in {"regulation_query", "mixed_query"} and retrieved_regulation_context.strip():
        prompt = build_regulation_answer_prompt(
            user_query=user_query,
            retrieved_regulation_context=retrieved_regulation_context,
            neo4j_context=neo4j_context,
            query_context=query_context,
        )
        system_prompt = REGULATION_SYSTEM_PROMPT
    else:
        prompt = build_general_answer_prompt(
            user_query=user_query,
            intent=intent,
            resume_text=resume_text,
            transcript_text=transcript_text,
            neo4j_context=neo4j_context,
            query_context=query_context,
            resume_structured_data=resume_structured_data,
        )
        system_prompt = GENERAL_SYSTEM_PROMPT

    answer = call_llm(prompt, system_prompt)

    return {
        **state,
        "answer": answer,
    }
