import json
import re
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from app.core.config import VALID_INTENTS
from app.graph.schemas.academic_planning import QueryContextModel
from app.graph.state import AdvisorState
from app.prompts.query_planner_prompt import build_query_planner_prompt
from app.services.llm_service import call_llm


INTENT_ALIASES = {
    "course_query": "academic_query",
    "profile_query": "career_query",
}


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


def _ensure_string(value: Any) -> str:
    return str(value or "").strip()


def _normalize_string_list(value: Any) -> List[str]:
    normalized: List[str] = []
    for item in _ensure_list(value):
        item_str = str(item).strip()
        if item_str and item_str not in normalized:
            normalized.append(item_str)
    return normalized


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n", ""}:
            return False
    if value is None:
        return False
    return bool(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_intent(value: Any) -> str:
    raw_intent = str(value or "").strip()
    raw_intent = INTENT_ALIASES.get(raw_intent, raw_intent)

    if raw_intent not in VALID_INTENTS:
        return "general_query"
    return raw_intent


def _normalize_query_mode(value: Any) -> str:
    raw = str(value or "").strip().lower()
    allowed = {
        "general_planning",
        "student_specific_planning",
        "eligibility_check",
        "regulation_lookup",
        "comparison",
        "pathway_selection",
    }
    return raw if raw in allowed else "general_planning"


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
    available_context: Dict[str, bool],
) -> str:
    has_student_roll_number = bool(student_roll_number.strip())
    has_docs = bool(
        available_context.get("resume_uploaded")
        or available_context.get("transcript_uploaded")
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
        "analyze_course_outcomes",
    }

    normalized = []
    for item in _ensure_list(values):
        item_str = str(item).strip()
        if item_str in allowed and item_str not in normalized:
            normalized.append(item_str)
    return normalized


def _normalize_course_filters(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        value = {}

    allowed_buckets = {
        "ai_core",
        "ai_core_elective",
        "ai_regular_elective",
        "cse_core_algorithms",
        "cse_core_ml",
        "cse_core_systems",
        "open_elective",
        "unknown",
    }
    allowed_difficulties = {"low", "medium", "high", "unknown"}

    program_bucket = str(value.get("program_bucket", "")).strip()
    max_difficulty = str(value.get("max_difficulty", "")).strip().lower()

    return {
        "term": str(value.get("term", "")).strip() or None,
        "program_bucket": (
            program_bucket if program_bucket in allowed_buckets else None
        ),
        "credit_preference": _safe_int(value.get("credit_preference")),
        "max_difficulty": (
            max_difficulty if max_difficulty in allowed_difficulties else None
        ),
        "include_prerequisite_check": _safe_bool(
            value.get("include_prerequisite_check", True)
        ),
        "prefer_professors": _normalize_string_list(
            value.get("prefer_professors", [])
        ),
        "exclude_completed_courses": _safe_bool(
            value.get("exclude_completed_courses", False)
        ),
    }


def _normalize_neo4j_retrieval_plan(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        value = {}

    return {
        "fetch_student_subgraph": _safe_bool(
            value.get("fetch_student_subgraph", False)
        ),
        "fetch_term_courses": _safe_bool(value.get("fetch_term_courses", False)),
        "fetch_course_difficulty": _safe_bool(
            value.get("fetch_course_difficulty", False)
        ),
        "fetch_professor_links": _safe_bool(
            value.get("fetch_professor_links", False)
        ),
        "fetch_project_course_links": _safe_bool(
            value.get("fetch_project_course_links", False)
        ),
        "fetch_completed_courses": _safe_bool(
            value.get("fetch_completed_courses", False)
        ),
        "fetch_ta_history": _safe_bool(value.get("fetch_ta_history", False)),
    }


def _merge_unique_strings(values: List[str], extras: List[str]) -> List[str]:
    merged: List[str] = []
    for item in [*(values or []), *(extras or [])]:
        item_str = str(item or "").strip()
        if item_str and item_str not in merged:
            merged.append(item_str)
    return merged


def _extract_requested_term_from_query(user_query: str) -> str:
    query = (user_query or "").strip().lower()

    if re.search(r"\bmonsoon\b", query):
        return "monsoon"
    if re.search(r"\bwinter\b", query):
        return "winter"
    if re.search(r"\bsummer\b", query):
        return "summer"

    return "unknown"


def _extract_requested_semester_number_from_query(user_query: str) -> Optional[int]:
    query = re.sub(r"\s+", " ", (user_query or "").strip().lower())

    digit_patterns = [
        r"\bsemester\s+([1-4])\b",
        r"\b([1-4])(st|nd|rd|th)\s+semester\b",
    ]
    for pattern in digit_patterns:
        match = re.search(pattern, query)
        if match:
            return _safe_int(match.group(1))

    word_to_number = {
        "first": 1,
        "second": 2,
        "third": 3,
        "fourth": 4,
    }
    for word, number in word_to_number.items():
        if re.search(rf"\b{word}\s+semester\b", query):
            return number

    return None


def _query_flags(user_query: str) -> Dict[str, bool]:
    query = re.sub(r"\s+", " ", (user_query or "").strip().lower())

    cohort_analytics_patterns = [
        r"\bhow many students\b",
        r"\bnumber of students\b",
        r"\bcount of students\b",
        r"\bgot\s+\d+(\.\d+)?\s*(cgpa|cpi|grade points?)\b",
        r"\bwith\s+\d+(\.\d+)?\s*(cgpa|cpi|grade points?)\s+or\s+more\b",
        r"\bgrade distribution\b",
        r"\baverage grade\b",
    ]

    return {
        "pathway_request": any(
            phrase in query
            for phrase in [
                "pathway",
                "roadmap",
                "map my journey",
                "map out",
                "visual pathway",
                "visual roadmap",
                "branching roadmap",
                "branching path",
                "visualize",
                "journey from",
            ]
        ),
        "visualization_request": any(
            phrase in query
            for phrase in [
                "visual pathway",
                "visual roadmap",
                "show graph",
                "show me a graph",
                "node visualisation",
                "node visualization",
                "interactive graph",
                "render a graph",
                "render the graph",
            ]
        ),
        "course_planning": any(
            phrase in query
            for phrase in [
                "what courses should i take",
                "which courses should i take",
                "what course should i take",
                "which course should i take",
                "what subjects should i take",
                "which subjects should i take",
                "next semester",
                "next term",
                "course selection",
                "monsoon term",
                "winter term",
                "summer term",
                "should i take",
            ]
        ),
        "fuzzy_course_discovery": any(
            phrase in query
            for phrase in [
                "suggest ai/ml heavy courses",
                "suggest ai heavy courses",
                "suggest ml heavy courses",
                "advanced learning courses",
                "thesis prep",
                "related to ai",
                "related to machine learning",
                "relevant courses",
                "good courses for",
                "subjects for",
            ]
        ),
        "course_recall_followup": any(
            phrase in query
            for phrase in [
                "list the above",
                "list the above courses",
                "list the above recommended",
                "list the courses again",
                "list the course again",
                "list the previous courses",
                "list the previous course",
                "list the courses mentioned",
                "list the above courses mentioned",
                "courses mentioned above",
                "above recommended course",
                "above recommended courses",
                "recommended course again",
                "recommended courses again",
                "without building the graph",
                "without the graph",
                "do not build the graph",
                "dont build the graph",
            ]
        ),
        "company_fit": any(
            phrase in query
            for phrase in [
                "what companies fit my profile",
                "which companies fit my profile",
                "fit my profile",
                "company fit",
                "placement guidance",
                "placements",
            ]
        ),
        "thesis_capstone": ("thesis" in query and "capstone" in query),
        "bucket_or_requirements": any(
            phrase in query
            for phrase in [
                "bucket",
                "requirement",
                "requirements",
                "remaining",
                "what remains",
                "specialization requirement",
                "complete specialization",
                "mandatory",
                "compulsory",
                "must take",
                "must complete",
                "required courses",
                "core courses",
                "regulation",
            ]
        ),
        "cohort_grade_analytics": any(
            re.search(pattern, query) for pattern in cohort_analytics_patterns
        ),
        "internship": "internship" in query,
        "ta_policy": (
            (
                "ta" in query
                and any(
                    word in query
                    for word in ["policy", "attendance", "stipend", "warning"]
                )
            )
            or "assistantship" in query
        ),
        "research_funding": any(
            phrase in query
            for phrase in [
                "travel assistance",
                "travel support",
                "financial assistance",
                "funding support",
                "travel grant",
                "research funding",
                "reimbursement",
            ]
        ),
        "research_direction": any(
            phrase in query
            for phrase in [
                "research pathway",
                "research direction",
                "want research",
                "do research",
                "research in",
            ]
        ),
        "explicit_research_program": any(
            phrase in query
            for phrase in [
                "mtech research",
                "m.tech research",
                "research cse",
                "mtech research cse",
            ]
        ),
        "explicit_academic_context": any(
            phrase in query
            for phrase in [
                "course",
                "courses",
                "semester",
                "term",
                "transcript",
                "cgpa",
                "cpi",
                "grade",
                "thesis",
                "capstone",
                "bucket",
                "eligibility",
            ]
        ),
    }


def _infer_program_scope_from_state_or_query(
    current_scope: str,
    specialization: str,
    user_query: str,
    explicit_research_program: bool,
) -> str:
    query_lower = (user_query or "").strip().lower()

    if explicit_research_program:
        return "MTECH_RESEARCH_CSE"

    mentions_general = any(
        phrase in query_lower
        for phrase in [
            "cse general",
            "mtech cse general",
            "m.tech cse general",
            "general regulation",
            "general track",
        ]
    )
    mentions_ai = any(
        phrase in query_lower
        for phrase in [
            "ai specialization",
            "cse ai",
            "mtech cse ai",
            "m.tech cse ai",
            "ai track",
        ]
    )

    if mentions_general and not mentions_ai:
        return "CSE_GEN"
    if mentions_ai and not mentions_general:
        return "CSE_AI"

    specialization_lower = (specialization or "").strip().lower()
    if "ai" in specialization_lower:
        return "CSE_AI"
    if "general" in specialization_lower:
        return "CSE_GEN"
    if "cse" in specialization_lower and current_scope == "UNKNOWN":
        return "CSE_GEN"

    if current_scope == "MTECH_RESEARCH_CSE":
        if not any(
            phrase in query_lower
            for phrase in [
                "mtech research",
                "m.tech research",
                "research cse",
                "travel assistance",
                "financial assistance",
                "research funding",
            ]
        ):
            return "UNKNOWN"

    return current_scope


def _augment_sub_intents(existing: Any, flags: Dict[str, bool]) -> List[str]:
    sub_intents = _normalize_string_list(existing)

    if flags.get("pathway_request", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["pathway_planning", "graph_request"],
        )

    if flags.get("course_planning", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["semester_planning", "course_selection"],
        )

    if flags.get("course_recall_followup", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["course_selection", "followup_recall"],
        )

    if flags.get("company_fit", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["placement_guidance", "company_fit"],
        )

    if flags.get("research_direction", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["research_direction"],
        )

    if flags.get("thesis_capstone", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["path_choice"],
        )

    if flags.get("internship", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["internship_eligibility"],
        )

    if flags.get("ta_policy", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["ta_policy"],
        )

    if flags.get("cohort_grade_analytics", False):
        sub_intents = _merge_unique_strings(
            sub_intents,
            ["course_outcome_analytics"],
        )

    return sub_intents


def _blank_course_filters() -> Dict[str, Any]:
    return {
        "term": None,
        "program_bucket": None,
        "credit_preference": None,
        "max_difficulty": None,
        "include_prerequisite_check": False,
        "prefer_professors": [],
        "exclude_completed_courses": False,
    }


def _blank_neo4j_retrieval_plan() -> Dict[str, Any]:
    return {
        "fetch_student_subgraph": False,
        "fetch_term_courses": False,
        "fetch_course_difficulty": False,
        "fetch_professor_links": False,
        "fetch_project_course_links": False,
        "fetch_completed_courses": False,
        "fetch_ta_history": False,
    }


def _apply_deterministic_reconciliation(
    payload: Dict[str, Any],
    state: AdvisorState,
) -> Dict[str, Any]:
    payload = dict(payload)

    user_query = _ensure_string(payload.get("user_query", ""))
    specialization = _ensure_string(state.get("specialization", ""))
    flags = _query_flags(user_query)
    explicit_term = _extract_requested_term_from_query(user_query)
    explicit_semester_number = _extract_requested_semester_number_from_query(
        user_query
    )
    course_filters = _normalize_course_filters(payload.get("course_filters", {}))
    neo4j_retrieval_plan = _normalize_neo4j_retrieval_plan(
        payload.get("neo4j_retrieval_plan", {})
    )
    academic_tasks = _normalize_academic_tasks(payload.get("academic_tasks", []))
    regulation_scopes = _normalize_regulation_scopes(
        payload.get("regulation_scopes", [])
    )
    missing_information = _normalize_string_list(
        payload.get("missing_information", [])
    )

    payload["requested_term"] = explicit_term
    payload["requested_semester_number"] = explicit_semester_number
    course_filters["term"] = explicit_term if explicit_term != "unknown" else None

    payload["program_scope"] = _infer_program_scope_from_state_or_query(
        current_scope=str(payload.get("program_scope", "UNKNOWN")),
        specialization=specialization,
        user_query=user_query,
        explicit_research_program=(
            flags["explicit_research_program"] or flags["research_funding"]
        ),
    )

    program_scope_candidates = _normalize_program_scope_candidates(
        payload.get("program_scope_candidates", [])
    )
    if payload["program_scope"] != "UNKNOWN":
        program_scope_candidates = _merge_unique_strings(
            program_scope_candidates,
            [payload["program_scope"]],
        )
    payload["program_scope_candidates"] = program_scope_candidates

    if payload.get("has_student_roll_number", False):
        missing_information = [
            item for item in missing_information if item != "student_roll_number"
        ]

    if specialization:
        missing_information = [
            item for item in missing_information if item != "specialization"
        ]

    if payload.get("needs_student_history", False) and not (
        payload.get("has_student_roll_number", False)
        or payload.get("has_transcript_context", False)
    ):
        missing_information = _merge_unique_strings(
            missing_information,
            ["student_roll_number_or_transcript"],
        )

    if (
        payload.get("program_scope") == "UNKNOWN"
        and payload.get("requires_academic_analysis", False)
        and not specialization
    ):
        missing_information = _merge_unique_strings(
            missing_information,
            ["specialization"],
        )

    if flags["pathway_request"]:
        query_lower = user_query.lower()
        payload["intent"] = "pathway_query"
        payload["query_mode"] = "pathway_selection"
        payload["requires_pathway_generation"] = True
        payload["requires_career_analysis"] = bool(
            payload.get("has_resume_context", False)
            or flags["company_fit"]
            or "placement" in query_lower
            or "research" in query_lower
        )

        if (
            flags["course_planning"]
            or flags["explicit_academic_context"]
            or explicit_term != "unknown"
        ):
            payload["requires_academic_analysis"] = True
            payload["needs_course_catalog"] = True
            academic_tasks = _merge_unique_strings(
                academic_tasks,
                ["recommend_courses"],
            )
            neo4j_retrieval_plan["fetch_term_courses"] = True
            neo4j_retrieval_plan["fetch_professor_links"] = True
            if not flags["bucket_or_requirements"]:
                academic_tasks = [
                    task
                    for task in academic_tasks
                    if task not in {"check_bucket_completion", "explain_program_rules"}
                ]

        if payload.get("has_student_roll_number") or payload.get(
            "has_transcript_context"
        ):
            payload["needs_student_history"] = bool(
                payload.get("requires_academic_analysis", False)
            )
            neo4j_retrieval_plan["fetch_student_subgraph"] = bool(
                payload.get("requires_academic_analysis", False)
            )
            neo4j_retrieval_plan["fetch_completed_courses"] = bool(
                payload.get("requires_academic_analysis", False)
            )

        if (
            "general" in query_lower
            and ("ai specialization" in query_lower or "ai" in query_lower)
        ) or " vs " in query_lower:
            payload["comparison_mode"] = "gen_vs_ai"

    if (
        flags["company_fit"]
        and not flags["explicit_academic_context"]
        and not flags["pathway_request"]
    ):
        payload["intent"] = "career_query"
        payload["requires_career_analysis"] = True
        payload["requires_academic_analysis"] = False
        payload["requires_pathway_generation"] = False
        payload["requested_semester_number"] = None
        payload["needs_course_catalog"] = False
        payload["needs_bucket_reasoning"] = False
        payload["needs_student_history"] = False
        payload["needs_ta_policy_reasoning"] = False
        payload["needs_internship_policy_reasoning"] = False
        payload["needs_research_funding_reasoning"] = False
        academic_tasks = []
        regulation_scopes = []
        course_filters = _blank_course_filters()
        neo4j_retrieval_plan = _blank_neo4j_retrieval_plan()

    if flags["course_planning"]:
        payload["requires_academic_analysis"] = True
        payload["requires_pathway_generation"] = bool(
            payload.get("requires_pathway_generation", False)
        )
        payload["use_faiss_course_retrieval"] = bool(
            payload.get("use_faiss_course_retrieval", False)
            or flags["fuzzy_course_discovery"]
        )
        payload["needs_course_catalog"] = True

        if payload.get("has_student_roll_number") or payload.get(
            "has_transcript_context"
        ):
            payload["needs_student_history"] = True

        academic_tasks = _merge_unique_strings(
            academic_tasks,
            ["recommend_courses"],
        )

        course_filters["include_prerequisite_check"] = True
        course_filters["exclude_completed_courses"] = bool(
            payload.get("needs_student_history", False)
        )

        neo4j_retrieval_plan["fetch_term_courses"] = True
        neo4j_retrieval_plan["fetch_professor_links"] = True
        neo4j_retrieval_plan["fetch_completed_courses"] = bool(
            payload.get("needs_student_history", False)
        )
        neo4j_retrieval_plan["fetch_student_subgraph"] = bool(
            payload.get("needs_student_history", False)
        )

        if not flags["bucket_or_requirements"]:
            academic_tasks = [
                task
                for task in academic_tasks
                if task not in {"check_bucket_completion", "explain_program_rules"}
            ]

    if flags["bucket_or_requirements"]:
        payload["intent"] = "academic_query"
        payload["query_mode"] = "regulation_lookup"
        payload["requires_academic_analysis"] = True
        payload["requires_regulation_retrieval"] = True
        payload["requires_pathway_generation"] = False
        payload["use_faiss_course_retrieval"] = False
        payload["needs_course_catalog"] = True
        payload["needs_bucket_reasoning"] = True
        academic_tasks = _merge_unique_strings(
            academic_tasks,
            ["check_bucket_completion", "explain_program_rules"],
        )
        neo4j_retrieval_plan["fetch_term_courses"] = True
        if payload["program_scope"] == "CSE_AI":
            regulation_scopes = _merge_unique_strings(
                regulation_scopes,
                ["MTECH_CSE_AI"],
            )
        elif payload["program_scope"] == "CSE_GEN":
            regulation_scopes = _merge_unique_strings(
                regulation_scopes,
                ["MTECH_CSE_GEN"],
            )

    if flags["cohort_grade_analytics"]:
        payload["intent"] = "academic_query"
        payload["query_mode"] = "general_planning"
        payload["requires_academic_analysis"] = True
        payload["requires_career_analysis"] = False
        payload["requires_pathway_generation"] = False
        payload["requires_regulation_retrieval"] = False
        payload["use_faiss_course_retrieval"] = False
        payload["needs_course_catalog"] = True
        payload["needs_bucket_reasoning"] = False
        academic_tasks = ["analyze_course_outcomes"]
        regulation_scopes = []
        course_filters = _blank_course_filters()

    if flags["thesis_capstone"]:
        payload["intent"] = "academic_query"
        payload["query_mode"] = "comparison"
        payload["comparison_mode"] = "thesis_vs_capstone"
        payload["requires_regulation_retrieval"] = True
        payload["requires_academic_analysis"] = True
        payload["requires_pathway_generation"] = False
        payload["use_faiss_course_retrieval"] = False
        payload["needs_course_catalog"] = False
        payload["needs_bucket_reasoning"] = True
        academic_tasks = _merge_unique_strings(
            academic_tasks,
            ["compare_thesis_capstone", "explain_program_rules"],
        )
        if payload["program_scope"] == "CSE_AI":
            regulation_scopes = _merge_unique_strings(
                regulation_scopes,
                ["MTECH_CSE_AI"],
            )
        elif payload["program_scope"] == "CSE_GEN":
            regulation_scopes = _merge_unique_strings(
                regulation_scopes,
                ["MTECH_CSE_GEN"],
            )

    if flags["internship"]:
        payload["requires_regulation_retrieval"] = True
        payload["requires_academic_analysis"] = True
        payload["needs_internship_policy_reasoning"] = True
        academic_tasks = _merge_unique_strings(
            academic_tasks,
            ["check_internship_eligibility"],
        )
        regulation_scopes = _merge_unique_strings(
            regulation_scopes,
            ["INTERNSHIP_GUIDELINES_CSE_2024"],
        )

    if flags["ta_policy"]:
        payload["requires_regulation_retrieval"] = True
        payload["needs_ta_policy_reasoning"] = True
        regulation_scopes = _merge_unique_strings(
            regulation_scopes,
            ["TA_POLICY_PG"],
        )

    if flags["research_funding"]:
        payload["requires_regulation_retrieval"] = True
        payload["needs_research_funding_reasoning"] = True
        payload["program_scope"] = "MTECH_RESEARCH_CSE"
        payload["program_scope_candidates"] = _merge_unique_strings(
            payload.get("program_scope_candidates", []),
            ["MTECH_RESEARCH_CSE"],
        )
        regulation_scopes = _merge_unique_strings(
            regulation_scopes,
            ["MTECH_RESEARCH_TRAVEL_ASSISTANCE"],
        )
    elif flags["research_direction"]:
        payload["needs_research_funding_reasoning"] = False
        if payload["program_scope"] == "MTECH_RESEARCH_CSE":
            payload["program_scope"] = _infer_program_scope_from_state_or_query(
                current_scope="UNKNOWN",
                specialization=specialization,
                user_query=user_query,
                explicit_research_program=False,
            )

    if flags["research_direction"] and payload.get("intent") == "general_query":
        payload["intent"] = "pathway_query"

    if not payload.get("requires_regulation_retrieval", False):
        regulation_scopes = []
        payload["needs_ta_policy_reasoning"] = False
        payload["needs_internship_policy_reasoning"] = False
        if not flags["research_funding"]:
            payload["needs_research_funding_reasoning"] = False

    if not payload.get("requires_academic_analysis", False):
        academic_tasks = []
        payload["use_faiss_course_retrieval"] = False

    if not payload.get("use_faiss_course_retrieval", False):
        payload["use_faiss_course_retrieval"] = bool(
            flags["fuzzy_course_discovery"]
            or (
                flags["course_planning"]
                and not flags["bucket_or_requirements"]
                and not flags["cohort_grade_analytics"]
            )
        )

    payload["sub_intents"] = _augment_sub_intents(
        payload.get("sub_intents", []),
        flags,
    )
    payload["course_filters"] = course_filters
    payload["neo4j_retrieval_plan"] = neo4j_retrieval_plan
    payload["academic_tasks"] = academic_tasks
    payload["regulation_scopes"] = regulation_scopes
    payload["missing_information"] = missing_information
    payload["planner_confidence"] = max(
        0.0,
        min(1.0, _safe_float(payload.get("planner_confidence", 0.0), default=0.0)),
    )

    if (
        payload.get("intent") == "career_query"
        and not payload.get("requires_academic_analysis", False)
        and not flags["course_planning"]
    ):
        payload["requested_semester_number"] = None
        payload["requested_term"] = "unknown"
        payload["course_filters"]["term"] = None

    return payload


def _build_available_context(
    state: AdvisorState,
    recent_chat_history: List[Dict[str, Any]],
    session_summary: Dict[str, Any],
) -> Dict[str, bool]:
    upload_processing = state.get("upload_processing", {}) or {}

    transcript_files = state.get("transcript_files", []) or []
    regulation_files = state.get("regulation_files", []) or []

    resume_uploaded = (
        _safe_bool(upload_processing.get("resume_uploaded"))
        or state.get("resume_file") is not None
        or bool(state.get("resume_structured_data"))
    )
    transcript_uploaded = (
        _safe_bool(upload_processing.get("transcript_uploaded"))
        or bool(transcript_files)
        or state.get("transcript_file") is not None
        or bool(state.get("transcript_structured_data"))
    )
    regulation_uploaded = (
        _safe_bool(upload_processing.get("regulation_uploaded"))
        or bool(regulation_files)
        or state.get("regulation_file") is not None
        or bool((state.get("regulation_text") or "").strip())
    )

    return {
        "resume_uploaded": resume_uploaded,
        "transcript_uploaded": transcript_uploaded,
        "regulation_uploaded": regulation_uploaded,
        "recent_chat_history_loaded": bool(recent_chat_history),
        "session_summary_loaded": bool(session_summary),
    }


def query_planner_node(state: AdvisorState) -> AdvisorState:
    user_query = (state.get("message") or "").strip()
    student_roll_number = (state.get("student_roll_number") or "").strip()
    career_preference = state.get("career_preference", "Placement") or "Placement"
    specialization = state.get("specialization", "") or ""

    recent_chat_history = state.get("recent_chat_history", []) or []
    session_summary = state.get("session_summary", {}) or {}
    memory_context = state.get("memory_context", {}) or {}

    available_context = _build_available_context(
        state=state,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
    )

    prompt = build_query_planner_prompt(
        user_query=user_query,
        career_preference=career_preference,
        student_roll_number=student_roll_number,
        specialization=specialization,
        upload_processing=available_context,
        recent_chat_history=recent_chat_history,
        session_summary=session_summary,
        memory_context=memory_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt="You are a precise planning and routing agent. Return only valid JSON.",
    )

    parsed = extract_json(llm_output)

    intent = _normalize_intent(parsed.get("intent"))
    normalized_query = (
        str(parsed.get("normalized_query", "")).strip()
        or user_query.strip().lower()
    )

    query_context_payload = {
        "user_query": user_query,
        "normalized_query": normalized_query,
        "intent": intent,
        "sub_intents": _normalize_string_list(parsed.get("sub_intents", [])),
        "query_mode": _normalize_query_mode(parsed.get("query_mode")),
        "program_scope": _normalize_program_scope(parsed.get("program_scope")),
        "program_scope_candidates": _normalize_program_scope_candidates(
            parsed.get("program_scope_candidates", [])
        ),
        "track_option": _normalize_track_option(parsed.get("track_option")),
        "track_option_candidates": _normalize_track_option_candidates(
            parsed.get("track_option_candidates", [])
        ),
        "requested_term": _normalize_term(parsed.get("requested_term")),
        "requested_semester_number": _safe_int(
            parsed.get("requested_semester_number")
        ),
        "comparison_mode": _normalize_comparison_mode(
            parsed.get("comparison_mode")
        ),
        "student_specificity": _normalize_student_specificity(
            student_roll_number,
            available_context,
        ),
        "has_student_roll_number": bool(student_roll_number),
        "has_resume_context": available_context["resume_uploaded"],
        "has_transcript_context": available_context["transcript_uploaded"],
        "has_regulation_context": available_context["regulation_uploaded"],
        "requires_regulation_retrieval": _safe_bool(
            parsed.get("requires_regulation_retrieval", False)
        ),
        "requires_academic_analysis": _safe_bool(
            parsed.get("requires_academic_analysis", False)
        ),
        "requires_career_analysis": _safe_bool(
            parsed.get("requires_career_analysis", False)
        ),
        "requires_pathway_generation": _safe_bool(
            parsed.get("requires_pathway_generation", False)
        ),
        "use_faiss_course_retrieval": _safe_bool(
            parsed.get("use_faiss_course_retrieval", False)
        ),
        "needs_course_catalog": _safe_bool(
            parsed.get("needs_course_catalog", False)
        ),
        "needs_bucket_reasoning": _safe_bool(
            parsed.get("needs_bucket_reasoning", False)
        ),
        "needs_student_history": _safe_bool(
            parsed.get("needs_student_history", False)
        ),
        "needs_ta_policy_reasoning": _safe_bool(
            parsed.get("needs_ta_policy_reasoning", False)
        ),
        "needs_internship_policy_reasoning": _safe_bool(
            parsed.get("needs_internship_policy_reasoning", False)
        ),
        "needs_research_funding_reasoning": _safe_bool(
            parsed.get("needs_research_funding_reasoning", False)
        ),
        "regulation_scopes": _normalize_regulation_scopes(
            parsed.get("regulation_scopes", [])
        ),
        "academic_tasks": _normalize_academic_tasks(
            parsed.get("academic_tasks", [])
        ),
        "available_context": available_context,
        "course_filters": _normalize_course_filters(
            parsed.get("course_filters", {})
        ),
        "neo4j_retrieval_plan": _normalize_neo4j_retrieval_plan(
            parsed.get("neo4j_retrieval_plan", {})
        ),
        "missing_information": _normalize_string_list(
            parsed.get("missing_information", [])
        ),
        "planner_confidence": _safe_float(
            parsed.get("planner_confidence", 0.0),
            default=0.0,
        ),
        "planner_notes": str(parsed.get("planner_notes", "")).strip(),
    }

    query_context_payload = _apply_deterministic_reconciliation(
        payload=query_context_payload,
        state=state,
    )

    try:
        query_context = QueryContextModel(**query_context_payload)
    except ValidationError:
        fallback_payload = {
            "user_query": user_query,
            "normalized_query": user_query.strip().lower(),
            "intent": "general_query",
            "sub_intents": [],
            "query_mode": "general_planning",
            "program_scope": "UNKNOWN",
            "program_scope_candidates": [],
            "track_option": "unknown",
            "track_option_candidates": [],
            "requested_term": "unknown",
            "requested_semester_number": None,
            "comparison_mode": "none",
            "student_specificity": _normalize_student_specificity(
                student_roll_number,
                available_context,
            ),
            "has_student_roll_number": bool(student_roll_number),
            "has_resume_context": available_context["resume_uploaded"],
            "has_transcript_context": available_context["transcript_uploaded"],
            "has_regulation_context": available_context["regulation_uploaded"],
            "requires_regulation_retrieval": _safe_bool(
                parsed.get("requires_regulation_retrieval", False)
            ),
            "requires_academic_analysis": _safe_bool(
                parsed.get("requires_academic_analysis", False)
            ),
            "requires_career_analysis": _safe_bool(
                parsed.get("requires_career_analysis", False)
            ),
            "requires_pathway_generation": _safe_bool(
                parsed.get("requires_pathway_generation", False)
            ),
            "use_faiss_course_retrieval": _safe_bool(
                parsed.get("use_faiss_course_retrieval", False)
            ),
            "needs_course_catalog": False,
            "needs_bucket_reasoning": False,
            "needs_student_history": False,
            "needs_ta_policy_reasoning": False,
            "needs_internship_policy_reasoning": False,
            "needs_research_funding_reasoning": False,
            "regulation_scopes": [],
            "academic_tasks": [],
            "available_context": available_context,
            "course_filters": {},
            "neo4j_retrieval_plan": {},
            "missing_information": [],
            "planner_confidence": 0.0,
            "planner_notes": "Fallback query context used due to validation failure.",
        }

        fallback_payload = _apply_deterministic_reconciliation(
            payload=fallback_payload,
            state=state,
        )
        query_context = QueryContextModel(**fallback_payload)

    return {
        **state,
        "intent": query_context.intent,
        "query_context": query_context.model_dump(),
        "reasoning": {
            **state.get("reasoning", {}),
            "query_planner_raw_output": llm_output,
            "query_planner_completed": True,
            "query_planner_used_recent_chat_history": bool(recent_chat_history),
            "query_planner_used_session_summary": bool(session_summary),
            "query_planner_available_context": available_context,
        },
    }
