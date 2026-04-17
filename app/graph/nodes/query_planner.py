import json
import re

from app.core.config import VALID_INTENTS
from app.graph.state import AdvisorState
from app.prompts.query_planner_prompt import build_query_planner_prompt
from app.services.llm_service import call_llm


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {}
    return {}


def query_planner_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "")
    student_id = state.get("student_id", "") or ""
    career_goal = state.get("career_goal", "Placement") or "Placement"
    specialization = state.get("specialization", "") or ""

    upload_context = {
        "resume_uploaded": bool(state.get("resume_file")),
        "transcript_uploaded": bool(state.get("transcript_file")),
        "regulation_uploaded": bool(state.get("regulation_file")),
    }

    prompt = build_query_planner_prompt(
        user_query=user_query,
        career_goal=career_goal,
        student_id=student_id,
        specialization=specialization,
        upload_context=upload_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise planning and routing agent. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    intent = parsed.get("intent", "general_query")
    if intent not in VALID_INTENTS:
        intent = "general_query"

    sub_intents = parsed.get("sub_intents", [])
    if not isinstance(sub_intents, list):
        sub_intents = []

    query_context = {
        "user_query": user_query,
        "intent": intent,
        "sub_intents": sub_intents,
        "career_goal": career_goal,
        "available_context": upload_context,
        "requires_regulation_retrieval": bool(parsed.get("requires_regulation_retrieval", False)),
        "requires_academic_analysis": bool(parsed.get("requires_academic_analysis", False)),
        "requires_career_analysis": bool(parsed.get("requires_career_analysis", False)),
        "requires_pathway_generation": bool(parsed.get("requires_pathway_generation", False)),
        "planner_notes": parsed.get("planner_notes", ""),
    }

    return {
        **state,
        "intent": intent,
        "query_context": query_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "query_planner_raw_output": llm_output,
            "query_planner_completed": True,
        },
    }
