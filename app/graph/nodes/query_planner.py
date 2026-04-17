import json
import re
from typing import Any, Dict, List

from pydantic import ValidationError

from app.core.config import VALID_INTENTS
from app.graph.state import AdvisorState
from app.graph.schemas.academic_planning import QueryContextModel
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


def _ensure_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _normalize_intent(value: Any) -> str:
    intent = str(value or "general_query").strip()
    if intent not in VALID_INTENTS:
        return "general_query"
    return intent


def _normalize_program_scope(value: Any) -> str:
    raw = str(value or "").strip().lower()

    mapping = {
        "cse_ai": "CSE_AI",
        "mtech_cse_ai": "CSE_AI",
        "m.tech cse ai": "CSE_AI",
        "mtech ai": "CSE_AI",
        "ai": "CSE_AI",
        "cse_gen": "CSE_GEN",
        "mtech_cse_gen": "CSE_GEN",
        "m.tech cse": "CSE_GEN",
        "cse": "CSE_GEN",
        "general": "CSE_GEN",
        "mtech_research_cse": "MTECH_RESEARCH_CSE",
        "mtech research cse": "MTECH_RESEARCH_CSE",
        "research": "MTECH_RESEARCH_CSE",
    }

    return mapping.get(raw, "UNKNOWN")


def _normalize_track_option(value: Any) -> str:
    raw = str(value or "").strip().lower()

    mapping = {
        "thesis": "thesis",
        "capstone": "capstone",
        "scholarly_paper": "scholarly_paper",
        "scholarly paper": "scholarly_paper",
        "coursework_only": "coursework_only",
        "coursework only": "coursework_only",
        "internship_credit": "internship_credit",
        "credit internship": "internship_credit",
        "internship_non_credit": "internship_non_credit",
        "non credit internship": "internship_non_credit",
        "collaborative_thesis": "collaborative_thesis",
        "collaborative thesis": "collaborative_thesis",
        "unknown": "unknown",
    }

    return mapping.get(raw, "unknown")


def _normalize_term(value: Any) -> str:
    raw = str(value or "").strip().lower()

    mapping = {
        "monsoon": "monsoon",
        "winter": "winter",
        "summer": "summer",
    }

    return mapping.get(raw, "unknown")


def _normalize_comparison_mode(value: Any) -> str:
    raw = str(value or "").strip().lower()

    allowed = {"none", "thesis_vs_capstone", "gen_vs_ai", "other"}
    return raw if raw in allowed else "none"


def _normalize_student_specificity(
    student_roll_number: str,
    upload_context: Dict[str, bool],
) -> str:
    has_student_roll_number = bool(student_roll_number.strip())
    has_docs = bool(
        upload_context.get("resume_uploaded") or upload_context.get("transcript_uploaded")
    )

    if has_student_roll_number and has_docs:
        return "rollno_and_docs"
    if has_student_roll_number:
        return "rollno_only"
    if has_docs:
        return "uploaded_docs_only"
    return "no_identity"


def _normalize_program_scope_candidates(values: Any) -> List[str]:
    normalized = []
    for item in _ensure_list(values):
        scope = _normalize_program_scope(item)
        if scope not in normalized:
            normalized.append(scope)
    return normalized


def _normalize_track_option_candidates(values: Any) -> List[str]:
    normalized = []
    for item in _ensure_list(values):
        track = _normalize_track_option(item)
        if track not in normalized:
            normalized.append(track)
    return normalized


def _normalize_regulation_scopes(values: Any) -> List[str]:
    allowed = {
        "MTECH_CSE_AI",
        "MTECH_CSE_GEN",
        "INTERNSHIP_GUIDELINES_CSE_2024",
        "TA_POLICY_PG",
        "MTECH_RESEARCH_TRAVEL_ASSISTANCE",
    }

    normalized = []
    for item in _ensure_list(values):
        item_str = str(item).strip()
        if item_str in allowed and item_str not in normalized:
            normalized.append(item_str)
    return normalized


def _normalize_academic_tasks(values: Any) -> List[str]:
    allowed = {
        "recommend_courses",
        "check_bucket_completion",
        "compare_thesis_capstone",
        "check_internship_eligibility",
        "check_ta_constraints",
        "check_general_graduation_constraints",
        "explain_program_rules",
        "estimate_next_term_load",
    }

    normalized = []
    for item in _ensure_list(values):
        item_str = str(item).strip()
        if item_str in allowed and item_str not in normalized:
            normalized.append(item_str)
    return normalized


def query_planner_node(state: AdvisorState) -> AdvisorState:
    user_query = state.get("message", "")
    student_roll_number = state.get("student_roll_number", "") or ""
    career_preference= state.get("career_preference", "Placement") or "Placement"
    specialization = state.get("specialization", "") or ""

    upload_context = {
        "resume_uploaded": bool(state.get("resume_file")),
        "transcript_uploaded": bool(state.get("transcript_file")),
        "regulation_uploaded": bool(state.get("regulation_file")),
    }

    prompt = build_query_planner_prompt(
        user_query=user_query,
        career_preference=career_preference,
        student_roll_number=student_roll_number,
        specialization=specialization,
        upload_context=upload_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise planning and routing agent. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    intent = _normalize_intent(parsed.get("intent"))

    normalized_query = str(parsed.get("normalized_query", "")).strip() or user_query.strip().lower()

    query_context_payload = {
        "user_query": user_query,
        "normalized_query": normalized_query,
        "intent": intent,
        "sub_intents": _ensure_list(parsed.get("sub_intents", [])),
        "query_mode": str(parsed.get("query_mode", "general_planning")).strip() or "general_planning",
        "program_scope": _normalize_program_scope(parsed.get("program_scope")),
        "program_scope_candidates": _normalize_program_scope_candidates(
            parsed.get("program_scope_candidates", [])
        ),
        "track_option": _normalize_track_option(parsed.get("track_option")),
        "track_option_candidates": _normalize_track_option_candidates(
            parsed.get("track_option_candidates", [])
        ),
        "requested_term": _normalize_term(parsed.get("requested_term")),
        "requested_semester_number": parsed.get("requested_semester_number"),
        "comparison_mode": _normalize_comparison_mode(parsed.get("comparison_mode")),
        "student_specificity": _normalize_student_specificity(student_roll_number, upload_context),
        "has_student_roll_number": bool(student_roll_number.strip()),
        "has_resume_context": upload_context["resume_uploaded"],
        "has_transcript_context": upload_context["transcript_uploaded"],
        "has_regulation_context": upload_context["regulation_uploaded"],
        "requires_regulation_retrieval": bool(parsed.get("requires_regulation_retrieval", False)),
        "requires_academic_analysis": bool(parsed.get("requires_academic_analysis", False)),
        "requires_career_analysis": bool(parsed.get("requires_career_analysis", False)),
        "requires_pathway_generation": bool(parsed.get("requires_pathway_generation", False)),
        "needs_course_catalog": bool(parsed.get("needs_course_catalog", False)),
        "needs_bucket_reasoning": bool(parsed.get("needs_bucket_reasoning", False)),
        "needs_student_history": bool(parsed.get("needs_student_history", False)),
        "needs_ta_policy_reasoning": bool(parsed.get("needs_ta_policy_reasoning", False)),
        "needs_internship_policy_reasoning": bool(
            parsed.get("needs_internship_policy_reasoning", False)
        ),
        "needs_research_funding_reasoning": bool(
            parsed.get("needs_research_funding_reasoning", False)
        ),
        "regulation_scopes": _normalize_regulation_scopes(
            parsed.get("regulation_scopes", [])
        ),
        "academic_tasks": _normalize_academic_tasks(parsed.get("academic_tasks", [])),
        "available_context": upload_context,
        "course_filters": parsed.get("course_filters", {}) if isinstance(parsed.get("course_filters", {}), dict) else {},
        "neo4j_retrieval_plan": (
            parsed.get("neo4j_retrieval_plan", {})
            if isinstance(parsed.get("neo4j_retrieval_plan", {}), dict)
            else {}
        ),
        "missing_information": _ensure_list(parsed.get("missing_information", [])),
        "planner_confidence": float(parsed.get("planner_confidence", 0.0) or 0.0),
        "planner_notes": str(parsed.get("planner_notes", "")).strip(),
    }

    try:
        query_context = QueryContextModel(**query_context_payload)
    except ValidationError:
        fallback_payload = {
            "user_query": user_query,
            "normalized_query": user_query.strip().lower(),
            "intent": intent,
            "sub_intents": [],
            "query_mode": "general_planning",
            "program_scope": "UNKNOWN",
            "program_scope_candidates": [],
            "track_option": "unknown",
            "track_option_candidates": [],
            "requested_term": "unknown",
            "requested_semester_number": None,
            "comparison_mode": "none",
            "student_specificity": _normalize_student_specificity(student_roll_number, upload_context),
            "has_student_roll_number": bool(student_roll_number.strip()),
            "has_resume_context": upload_context["resume_uploaded"],
            "has_transcript_context": upload_context["transcript_uploaded"],
            "has_regulation_context": upload_context["regulation_uploaded"],
            "requires_regulation_retrieval": bool(parsed.get("requires_regulation_retrieval", False)),
            "requires_academic_analysis": bool(parsed.get("requires_academic_analysis", False)),
            "requires_career_analysis": bool(parsed.get("requires_career_analysis", False)),
            "requires_pathway_generation": bool(parsed.get("requires_pathway_generation", False)),
            "needs_course_catalog": False,
            "needs_bucket_reasoning": False,
            "needs_student_history": False,
            "needs_ta_policy_reasoning": False,
            "needs_internship_policy_reasoning": False,
            "needs_research_funding_reasoning": False,
            "regulation_scopes": [],
            "academic_tasks": [],
            "available_context": upload_context,
            "course_filters": {},
            "neo4j_retrieval_plan": {},
            "missing_information": [],
            "planner_confidence": 0.0,
            "planner_notes": "Fallback query context used due to validation failure.",
        }
        query_context = QueryContextModel(**fallback_payload)

    return {
        **state,
        "intent": query_context.intent,  # keep backward compatibility with current repo
        "query_context": query_context.model_dump(),
        "reasoning": {
            **state.get("reasoning", {}),
            "query_planner_raw_output": llm_output,
            "query_planner_completed": True,
        },
    }