import json
import re

from app.graph.state import AdvisorState
from app.core.config import VALID_INTENTS
from app.services.llm_service import call_llm
from app.prompts.query_planner_prompt import build_query_planner_prompt
from app.prompts.academic_analyzer_prompt import build_academic_analyzer_prompt
from app.prompts.profile_analyzer_prompt import build_profile_career_analyzer_prompt
from app.prompts.final_analyzer_prompt import build_final_advisor_prompt
from app.prompts.session_summary_prompt import build_session_summary_prompt

def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {}
    return {}

def query_planner_router_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "")
    student_roll_number = state.get("student_roll_number", "") or ""
    career_preference = state.get("career_preference", "Placement") or "Placement"
    specialization = state.get("specialization", "") or ""
    upload_processing = state.get("upload_processing", {})
    recent_chat_history = state.get("recent_chat_history", [])
    session_summary = state.get("session_summary", {})
    memory_context = state.get("memory_context", {})


    prompt = build_query_planner_prompt(
        user_query=user_query,
        career_preference=career_preference,
        student_roll_number=student_roll_number,
        specialization=specialization,
        upload_processing=upload_processing,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
        memory_context=memory_context,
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
        "career_preference": career_preference,
        "available_context": {
            "resume_uploaded": upload_processing.get("resume_uploaded", False),
            "transcript_uploaded": upload_processing.get("transcript_uploaded", False),
            "regulation_uploaded": upload_processing.get("regulation_uploaded", False),
            "recent_chat_history_loaded": bool(recent_chat_history),
            "session_summary_loaded": bool(session_summary),
        },
        "requires_regulation_retrieval": bool(parsed.get("requires_regulation_retrieval", False)),
        "requires_academic_analysis": bool(parsed.get("requires_academic_analysis", False)),
        "requires_career_analysis": bool(parsed.get("requires_career_analysis", False)),
        "requires_pathway_generation": bool(parsed.get("requires_pathway_generation", False)),
        "planner_notes": parsed.get("planner_notes", ""),
    }

    return {
        **state,
        "query_context": query_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "query_planner_raw_output": llm_output,
            "query_planner_completed": True,
        },
    }

def academic_analyzer_node(state: AdvisorState) -> AdvisorState:
    query_context = state.get("query_context", {})
    user_context = state.get("user_context", {})
    institutional_context = state.get("institutional_context", {})
    retrieved_context = state.get("retrieved_context", {})
    recent_chat_history = state.get("recent_chat_history", [])
    session_summary = state.get("session_summary", {})
    memory_context = state.get("memory_context", {})

    user_query = state.get("message", "")
    career_preference = state.get("career_preference", "Placement") or "Placement"

    enriched_retrieved_context = {
        **retrieved_context,
        "graph_course_context": retrieved_context.get("graph_course_context", []),
        "graph_profile_context": retrieved_context.get("graph_profile_context", {}),
        "graph_company_matches": retrieved_context.get("graph_company_matches", []),
        "graph_project_matches": retrieved_context.get("graph_project_matches", []),
    }

    prompt = build_academic_analyzer_prompt(
        user_query=user_query,
        career_preference=career_preference,
        query_context=query_context,
        user_context=user_context,
        institutional_context=institutional_context,
        retrieved_context=enriched_retrieved_context,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
        memory_context=memory_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise academic analysis agent. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    academic_analysis = {
        "completed_courses": parsed.get("completed_courses", []),
        "missing_or_remaining_requirements": parsed.get("missing_or_remaining_requirements", []),
        "prerequisite_status": parsed.get("prerequisite_status", []),
        "eligible_next_courses": parsed.get("eligible_next_courses", []),
        "academic_risk_flags": parsed.get("academic_risk_flags", []),
        "course_load_assessment": parsed.get("course_load_assessment", ""),
        "academic_strengths": parsed.get("academic_strengths", []),
        "academic_gaps": parsed.get("academic_gaps", []),
        "regulation_constraints_used": parsed.get("regulation_constraints_used", []),
        "academic_summary": parsed.get("academic_summary", ""),
    }

    return {
        **state,
        "academic_analysis": academic_analysis,
        "reasoning": {
            **state.get("reasoning", {}),
            "academic_analyzer_raw_output": llm_output,
            "academic_analyzer_completed": True,
        },
    }


def profile_career_analyzer_node(state: AdvisorState) -> AdvisorState:
    query_context = state.get("query_context", {})
    user_context = state.get("user_context", {})
    institutional_context = state.get("institutional_context", {})
    academic_analysis = state.get("academic_analysis", {})
    retrieved_context = state.get("retrieved_context", {})
    recent_chat_history = state.get("recent_chat_history", [])
    session_summary = state.get("session_summary", {})
    memory_context = state.get("memory_context", {})

    user_query = state.get("message", "")
    career_preference = state.get("career_preference", "Placement") or "Placement"

    enriched_institutional_context = {
        **institutional_context,
        "graph_company_matches": retrieved_context.get("graph_company_matches", []),
        "graph_project_matches": retrieved_context.get("graph_project_matches", []),
        "graph_profile_context": retrieved_context.get("graph_profile_context", {}),
    }

    prompt = build_profile_career_analyzer_prompt(
        user_query=user_query,
        career_preference=career_preference,
        query_context=query_context,
        user_context=user_context,
        institutional_context=enriched_institutional_context,
        academic_analysis=academic_analysis,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
        memory_context=memory_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise profile and career analysis agent. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    profile_career_analysis = {
        "identified_skills": parsed.get("identified_skills", []),
        "identified_interests": parsed.get("identified_interests", []),
        "work_experience_signals": parsed.get("work_experience_signals", []),
        "project_signals": parsed.get("project_signals", []),
        "career_fit_summary": parsed.get("career_fit_summary", {}),
        "eligible_roles_or_companies": parsed.get("eligible_roles_or_companies", []),
        "skill_gaps": parsed.get("skill_gaps", []),
        "project_or_research_matches": parsed.get("project_or_research_matches", []),
        "placement_alignment_notes": parsed.get("placement_alignment_notes", []),
        "research_alignment_notes": parsed.get("research_alignment_notes", []),
        "profile_summary": parsed.get("profile_summary", ""),
    }

    return {
        **state,
        "profile_career_analysis": profile_career_analysis,
        "reasoning": {
            **state.get("reasoning", {}),
            "profile_career_analyzer_raw_output": llm_output,
            "profile_career_analyzer_completed": True,
        },
    }


def final_advisor_synthesizer_node(state: AdvisorState) -> AdvisorState:
    query_context = state.get("query_context", {})
    user_context = state.get("user_context", {})
    academic_analysis = state.get("academic_analysis", {})
    profile_career_analysis = state.get("profile_career_analysis", {})
    retrieved_context = state.get("retrieved_context", {})
    recent_chat_history = state.get("recent_chat_history", [])
    session_summary = state.get("session_summary", {})
    memory_context = state.get("memory_context", {})

    user_query = state.get("message", "")
    career_preference = state.get("career_preference", "Placement") or "Placement"

    enriched_retrieved_context = {
        **retrieved_context,
        "graph_course_context": retrieved_context.get("graph_course_context", []),
        "graph_profile_context": retrieved_context.get("graph_profile_context", {}),
        "graph_company_matches": retrieved_context.get("graph_company_matches", []),
        "graph_project_matches": retrieved_context.get("graph_project_matches", []),
    }

    prompt = build_final_advisor_prompt(
        user_query=user_query,
        career_preference=career_preference,
        query_context=query_context,
        user_context=user_context,
        academic_analysis=academic_analysis,
        profile_career_analysis=profile_career_analysis,
        retrieved_context=enriched_retrieved_context,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
        memory_context=memory_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise final academic and career advising synthesizer. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    pathway_analysis = parsed.get("pathway_analysis", {})
    final_response_context = parsed.get("final_response_context", {})
    final_answer = parsed.get("final_answer", "")

    return {
        **state,
        "pathway_analysis": pathway_analysis,
        "final_response_context": final_response_context,
        "final_answer": final_answer,
        "reasoning": {
            **state.get("reasoning", {}),
            "final_advisor_raw_output": llm_output,
            "final_advisor_completed": True,
        },
    }

