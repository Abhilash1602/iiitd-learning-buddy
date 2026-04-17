from app.graph.state import AdvisorState
from app.prompts.answer_prompt import (
    build_regulation_answer_prompt,
    build_general_answer_prompt,
    REGULATION_SYSTEM_PROMPT,
    GENERAL_SYSTEM_PROMPT
)
from app.services.llm_service import call_llm

def generate_answer_node(state: AdvisorState) -> dict:
    # 1. Grab all the variables from the state
    user_query = state.get("message", "")
    intent = state.get("intent", "general_query")
    resume_text = state.get("resume_text", "")
    transcript_text = state.get("transcript_text", "")
    retrieved_regulation_context = state.get("retrieved_regulation_context", "")
    
    neo4j_context = state.get("neo4j_context", "")

    # 2. Route to the correct prompt builder
    if intent in ["regulation_query", "mixed_query"] and retrieved_regulation_context:
        prompt = build_regulation_answer_prompt(user_query, retrieved_regulation_context, neo4j_context)
        system_prompt = REGULATION_SYSTEM_PROMPT
    else:
        prompt = build_general_answer_prompt(user_query, intent, resume_text, transcript_text, neo4j_context)
        system_prompt = GENERAL_SYSTEM_PROMPT

    # 3. Generate the answer using the LLM
    answer = call_llm(prompt, system_prompt)
    
    # 4. Return the new state
    return {"answer": answer}