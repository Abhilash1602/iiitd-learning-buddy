import json
import re
from typing import Any, Dict, List

from app.graph.nodes.query_planner import query_planner_node
from app.graph.state import AdvisorState
from app.prompts.academic_analyzer_prompt import build_academic_analyzer_prompt
from app.prompts.final_analyzer_prompt import build_final_advisor_prompt
from app.prompts.profile_analyzer_prompt import build_profile_career_analyzer_prompt
from app.services.llm_service import call_llm


META_RESPONSE_PATTERNS = [
    r"\bthis is (a|an) json\b",
    r"\bjson response\b",
    r"\bjson object\b",
    r"\bapi response\b",
    r"\bpayload\b",
    r"\bhere'?s a breakdown\b",
    r"\bthe response contains\b",
    r"\bthe response also includes\b",
    r"\bto parse this data\b",
    r"\bexample python code\b",
    r"\bload the json\b",
    r"\bfield names?\b",
    r"\bendpoint\b",
]


def extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {}
    return {}


def _ensure_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _ensure_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _ensure_string(value: Any) -> str:
    return str(value or "").strip()


def _normalize_string_list(value: Any) -> List[str]:
    normalized: List[str] = []
    for item in _ensure_list(value):
        item_str = str(item or "").strip()
        if item_str and item_str not in normalized:
            normalized.append(item_str)
    return normalized


def _safe_dump(value: Any) -> str:
    try:
        return json.dumps(value, indent=2)
    except Exception:
        return str(value)


def _clean_text_response(text: str) -> str:
    cleaned = str(text or "").strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    return cleaned.strip()


def _join_phrases(values: List[str]) -> str:
    values = [value for value in values if value]
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def _join_sentences(values: List[str]) -> str:
    cleaned_values = [_ensure_string(value) for value in values if _ensure_string(value)]
    return " ".join(cleaned_values).strip()


def _strip_terminal_punctuation(value: str) -> str:
    return _ensure_string(value).rstrip(" .;:,")


def _to_action_clause(value: str) -> str:
    clause = _strip_terminal_punctuation(value)
    if not clause:
        return ""
    return clause[0].lower() + clause[1:] if len(clause) > 1 else clause.lower()


def _looks_like_meta_response(text: str) -> bool:
    cleaned = _clean_text_response(text).lower()

    if not cleaned:
        return False

    if "```python" in cleaned or "with open(" in cleaned:
        return True

    if "json" in cleaned and any(
        keyword in cleaned
        for keyword in ["response", "object", "payload", "api", "parse"]
    ):
        return True

    return any(re.search(pattern, cleaned) for pattern in META_RESPONSE_PATTERNS)


def _is_useful_student_facing_answer(text: str) -> bool:
    cleaned = _clean_text_response(text)
    return bool(cleaned) and not _looks_like_meta_response(cleaned)


def _merge_unique_strings(values: List[str], extras: List[str]) -> List[str]:
    merged: List[str] = []
    for item in [*(values or []), *(extras or [])]:
        item_str = _ensure_string(item)
        if item_str and item_str not in merged:
            merged.append(item_str)
    return merged


def _build_fallback_final_answer_prompt(
    user_query: str,
    career_preference: str,
    query_context: dict,
    user_context: dict,
    academic_analysis: dict,
    profile_career_analysis: dict,
    retrieved_context: dict,
) -> str:
    return f"""
You are a helpful IIIT-Delhi academic advisor.

The structured final synthesis step failed to produce a usable student-facing answer.
Answer the student's question directly in plain text.

Critical rules:
1. Do not return JSON.
2. Do not describe the payload, schema, response, or data structure.
3. Never say phrases like:
   - "this JSON response"
   - "this JSON object"
   - "the response contains"
   - "here's a breakdown"
   - "API response"
4. Do not mention LinkedIn API, payloads, or parsing code.
5. Answer the student directly and practically.
6. If evidence is weak, say so briefly and then still give best-effort guidance.
7. If the question is about placements or path selection, give concrete roles, project directions, and next steps.

User question:
{user_query}

Career preference:
{career_preference}

Query context:
{_safe_dump(query_context)}

User context:
{_safe_dump(user_context)}

Academic analysis:
{_safe_dump(academic_analysis)}

Profile and career analysis:
{_safe_dump(profile_career_analysis)}

Retrieved context:
{_safe_dump(retrieved_context)}
""".strip()


def _infer_query_interests(query_context: Dict[str, Any], user_query: str) -> List[str]:
    query = _ensure_string(user_query).lower()
    interests: List[str] = []

    if "ai" in query or "artificial intelligence" in query:
        interests.append("Artificial Intelligence")
    if "ml" in query or "machine learning" in query:
        interests.append("Machine Learning")
    if "nlp" in query:
        interests.append("Natural Language Processing")
    if "placement" in query or "company" in query or "role" in query:
        interests.append("Placements")
    if "research" in query:
        interests.append("Research")

    if query_context.get("program_scope") == "CSE_AI":
        interests = _merge_unique_strings(interests, ["Artificial Intelligence"])

    return interests


def _infer_primary_direction(
    query_context: Dict[str, Any],
    user_query: str,
    career_preference: str,
) -> str:
    query = _ensure_string(user_query).lower()
    intent = _ensure_string(query_context.get("intent", ""))

    if "placement" in query or "company" in query or intent == "career_query":
        if "ai" in query or query_context.get("program_scope") == "CSE_AI":
            return "AI placements"
        return "Placement track"

    if intent == "pathway_query":
        if "research" in query and ("ai" in query or "nlp" in query):
            return "AI research-oriented path"
        return "Academic and career pathway planning"

    if career_preference.lower() == "placement":
        return "Placement track"

    return "Academic and career planning"


def _has_material_profile_evidence(
    user_context: Dict[str, Any],
    institutional_context: Dict[str, Any],
) -> bool:
    return any(
        [
            bool(_ensure_dict(user_context.get("resume_structured", {}))),
            bool(_ensure_dict(institutional_context.get("student_resume_record", {}))),
            bool(_ensure_list(institutional_context.get("graph_company_matches", []))),
            bool(_ensure_list(institutional_context.get("graph_project_matches", []))),
            bool(_ensure_dict(institutional_context.get("graph_profile_context", {}))),
        ]
    )


def _extract_graph_profile_skills(institutional_context: Dict[str, Any]) -> List[str]:
    graph_profile_context = _ensure_dict(
        institutional_context.get("graph_profile_context", {})
    )
    return _normalize_string_list(graph_profile_context.get("skills", []))


def _build_role_targets_from_graph_matches(
    institutional_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    graph_company_matches = _ensure_list(
        institutional_context.get("graph_company_matches", [])
    )

    role_targets: List[Dict[str, Any]] = []
    for row in graph_company_matches[:5]:
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(row_dict.get("company_name"))
        role = _ensure_string(row_dict.get("role"))
        matched_skills = _normalize_string_list(row_dict.get("matched_skills", []))

        target = {
            "role": role,
            "company_name": company_name,
            "supporting_skills": matched_skills,
            "match_score": row_dict.get("match_score", 0),
        }

        if role or company_name:
            role_targets.append(target)

    return role_targets


def _build_project_directions_from_graph_matches(
    institutional_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    graph_project_matches = _ensure_list(
        institutional_context.get("graph_project_matches", [])
    )

    directions: List[Dict[str, Any]] = []
    for row in graph_project_matches[:4]:
        row_dict = _ensure_dict(row)

        project_title = _ensure_string(row_dict.get("project_title"))
        project_type = _ensure_string(row_dict.get("project_type"))
        matched_skills = _normalize_string_list(row_dict.get("matched_skills", []))
        matched_courses = _normalize_string_list(row_dict.get("matched_courses", []))

        promising_directions = matched_skills[:]
        if not promising_directions and project_type:
            promising_directions.append(project_type)

        if not promising_directions and project_title:
            promising_directions.append(project_title)

        if project_title or promising_directions:
            directions.append(
                {
                    "project_theme": project_title or project_type,
                    "promising_directions": promising_directions,
                    "matched_courses": matched_courses,
                }
            )

    return directions


def _normalize_academic_analysis(
    parsed: Dict[str, Any],
    state: AdvisorState,
    retrieved_context: Dict[str, Any],
) -> Dict[str, Any]:
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    regulation_evidence = _ensure_list(retrieved_context.get("retrieval_evidence", []))

    analysis = dict(parsed) if isinstance(parsed, dict) else {}

    analysis["completed_courses"] = _ensure_list(
        parsed.get("completed_courses", analysis.get("completed_courses", []))
    )
    analysis["missing_or_remaining_requirements"] = _ensure_list(
        parsed.get(
            "missing_or_remaining_requirements",
            analysis.get("missing_or_remaining_requirements", []),
        )
    )
    analysis["prerequisite_status"] = _ensure_list(
        parsed.get("prerequisite_status", analysis.get("prerequisite_status", []))
    )
    analysis["eligible_next_courses"] = _ensure_list(
        parsed.get("eligible_next_courses", analysis.get("eligible_next_courses", []))
    )
    analysis["academic_risk_flags"] = _ensure_list(
        parsed.get("academic_risk_flags", analysis.get("academic_risk_flags", []))
    )
    analysis["course_load_assessment"] = _ensure_string(
        parsed.get("course_load_assessment", analysis.get("course_load_assessment", ""))
    )
    analysis["academic_strengths"] = _ensure_list(
        parsed.get("academic_strengths", analysis.get("academic_strengths", []))
    )
    analysis["academic_gaps"] = _ensure_list(
        parsed.get("academic_gaps", analysis.get("academic_gaps", []))
    )
    analysis["regulation_constraints_used"] = _ensure_list(
        parsed.get(
            "regulation_constraints_used",
            analysis.get("regulation_constraints_used", []),
        )
    )

    if not analysis["regulation_constraints_used"] and regulation_evidence:
        inferred_constraints = []
        for item in regulation_evidence[:3]:
            if not isinstance(item, dict):
                continue
            metadata = _ensure_dict(item.get("metadata", {}))
            source = _ensure_string(metadata.get("source"))
            regulation_scope = _ensure_string(metadata.get("regulation_scope"))
            if source or regulation_scope:
                inferred_constraints.append(
                    " | ".join(part for part in [source, regulation_scope] if part)
                )
        analysis["regulation_constraints_used"] = inferred_constraints

    summary = _ensure_string(
        parsed.get("academic_summary", analysis.get("academic_summary", ""))
    )
    if not summary:
        if analysis["eligible_next_courses"]:
            summary = (
                "Academic analysis generated with next-course recommendations from "
                "the available transcript, graph, and regulation context."
            )
        elif analysis["missing_or_remaining_requirements"]:
            summary = (
                "Academic analysis generated with requirement-gap observations "
                "from the available context."
            )
        elif query_context.get("requires_academic_analysis", False):
            summary = (
                "Academic analysis generated, but the available academic evidence "
                "is limited."
            )
        else:
            summary = "No academic analysis was strongly required for this query."
    analysis["academic_summary"] = summary

    analysis["analysis_scope"] = _ensure_dict(
        parsed.get("analysis_scope", analysis.get("analysis_scope", {}))
    )
    analysis["input_context_summary"] = _ensure_dict(
        parsed.get("input_context_summary", analysis.get("input_context_summary", {}))
    )
    analysis["supporting_evidence"] = _ensure_dict(
        parsed.get("supporting_evidence", analysis.get("supporting_evidence", {}))
    )
    analysis["warnings"] = _ensure_list(
        parsed.get("warnings", analysis.get("warnings", []))
    )
    analysis["assumptions"] = _ensure_list(
        parsed.get("assumptions", analysis.get("assumptions", []))
    )
    analysis["missing_data_effects"] = _ensure_list(
        parsed.get("missing_data_effects", analysis.get("missing_data_effects", []))
    )
    analysis["analysis_confidence"] = parsed.get(
        "analysis_confidence",
        analysis.get("analysis_confidence", 0.0),
    )

    input_context_summary = dict(analysis["input_context_summary"])
    input_context_summary.setdefault(
        "student_roll_number",
        _ensure_string(user_context.get("student_roll_number")),
    )
    input_context_summary.setdefault(
        "used_uploaded_transcript",
        bool(user_context.get("transcript_structured")),
    )
    input_context_summary.setdefault(
        "used_uploaded_resume",
        bool(user_context.get("resume_structured")),
    )
    input_context_summary.setdefault(
        "used_neo4j_student_history",
        bool(state.get("institutional_context", {}).get("student_grade_records", [])),
    )
    input_context_summary.setdefault(
        "used_neo4j_course_catalog",
        bool(state.get("institutional_context", {}).get("course_catalog_subset", [])),
    )
    input_context_summary.setdefault(
        "used_regulation_chunks",
        bool(regulation_evidence),
    )
    analysis["input_context_summary"] = input_context_summary

    return analysis


def _normalize_profile_career_analysis(
    parsed: Dict[str, Any],
    state: AdvisorState,
    institutional_context: Dict[str, Any],
) -> Dict[str, Any]:
    analysis = dict(parsed) if isinstance(parsed, dict) else {}
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    user_query = _ensure_string(state.get("message", ""))
    career_preference = (
        _ensure_string(state.get("career_preference", "Placement")) or "Placement"
    )

    analysis["identified_skills"] = _normalize_string_list(
        parsed.get("identified_skills", analysis.get("identified_skills", []))
    )
    analysis["identified_interests"] = _normalize_string_list(
        parsed.get("identified_interests", analysis.get("identified_interests", []))
    )
    analysis["work_experience_signals"] = _normalize_string_list(
        parsed.get("work_experience_signals", analysis.get("work_experience_signals", []))
    )
    analysis["project_signals"] = _normalize_string_list(
        parsed.get("project_signals", analysis.get("project_signals", []))
    )

    career_fit_summary = _ensure_dict(
        parsed.get("career_fit_summary", analysis.get("career_fit_summary", {}))
    )
    analysis["career_fit_summary"] = {
        "primary_direction": _ensure_string(career_fit_summary.get("primary_direction")),
        "placement_readiness": _ensure_string(
            career_fit_summary.get("placement_readiness")
        ),
        "evidence_strength": _ensure_string(career_fit_summary.get("evidence_strength")),
        "fit_rationale": _normalize_string_list(career_fit_summary.get("fit_rationale", [])),
    }

    analysis["eligible_roles_or_companies"] = _ensure_list(
        parsed.get(
            "eligible_roles_or_companies",
            analysis.get("eligible_roles_or_companies", []),
        )
    )
    analysis["skill_gaps"] = _normalize_string_list(
        parsed.get("skill_gaps", analysis.get("skill_gaps", []))
    )
    analysis["project_or_research_matches"] = _ensure_list(
        parsed.get(
            "project_or_research_matches",
            analysis.get("project_or_research_matches", []),
        )
    )
    analysis["placement_alignment_notes"] = _normalize_string_list(
        parsed.get(
            "placement_alignment_notes",
            analysis.get("placement_alignment_notes", []),
        )
    )
    analysis["research_alignment_notes"] = _normalize_string_list(
        parsed.get(
            "research_alignment_notes",
            analysis.get("research_alignment_notes", []),
        )
    )
    analysis["profile_summary"] = _ensure_string(
        parsed.get("profile_summary", analysis.get("profile_summary", ""))
    )

    has_profile_evidence = _has_material_profile_evidence(
        user_context=user_context,
        institutional_context=institutional_context,
    )

    graph_profile_skills = _extract_graph_profile_skills(institutional_context)
    graph_role_targets = _build_role_targets_from_graph_matches(institutional_context)
    graph_project_directions = _build_project_directions_from_graph_matches(
        institutional_context
    )
    inferred_interests = _infer_query_interests(query_context, user_query)
    primary_direction = _infer_primary_direction(
        query_context=query_context,
        user_query=user_query,
        career_preference=career_preference,
    )

    if not analysis["identified_skills"] and graph_profile_skills:
        analysis["identified_skills"] = graph_profile_skills[:8]

    if not analysis["identified_interests"]:
        analysis["identified_interests"] = inferred_interests

    if not analysis["eligible_roles_or_companies"] and graph_role_targets:
        analysis["eligible_roles_or_companies"] = graph_role_targets[:3]

    if not analysis["project_or_research_matches"] and graph_project_directions:
        analysis["project_or_research_matches"] = graph_project_directions[:3]

    if not analysis["career_fit_summary"]["primary_direction"]:
        analysis["career_fit_summary"]["primary_direction"] = primary_direction

    if not analysis["career_fit_summary"]["placement_readiness"]:
        analysis["career_fit_summary"]["placement_readiness"] = (
            "developing" if has_profile_evidence else "unclear"
        )

    if not analysis["career_fit_summary"]["evidence_strength"]:
        analysis["career_fit_summary"]["evidence_strength"] = (
            "moderate" if has_profile_evidence else "weak"
        )

    if not analysis["career_fit_summary"]["fit_rationale"]:
        fit_rationale: List[str] = []
        if graph_profile_skills:
            fit_rationale.append(
                f"Graph profile shows relevant skills such as {_join_phrases(graph_profile_skills[:3])}."
            )
        if graph_role_targets:
            fit_rationale.append(
                "Graph company matches suggest some alignment with career-oriented targets."
            )
        if graph_project_directions:
            fit_rationale.append(
                "Project-match context provides useful directions for building a stronger profile."
            )
        if not fit_rationale and inferred_interests:
            fit_rationale.append(
                "Current guidance is based mainly on the interests signaled in the query."
            )
        analysis["career_fit_summary"]["fit_rationale"] = fit_rationale

    if not analysis["placement_alignment_notes"]:
        notes: List[str] = []
        if analysis["eligible_roles_or_companies"]:
            first_target = _format_role_or_company_target(
                analysis["eligible_roles_or_companies"][0]
            )
            if first_target:
                notes.append(
                    f"Prioritize applications and preparation for roles close to {first_target}."
                )
        if graph_project_directions:
            first_direction = _format_project_direction(graph_project_directions[0])
            if first_direction:
                notes.append(
                    f"Build one strong project that demonstrates capability in {first_direction}."
                )
        analysis["placement_alignment_notes"] = notes

    if not has_profile_evidence:
        analysis["identified_skills"] = []
        analysis["work_experience_signals"] = []
        analysis["project_signals"] = []
        if not analysis["profile_summary"]:
            analysis["profile_summary"] = (
                "Structured resume/profile evidence is limited in this run, so the "
                "career guidance should be treated as directional rather than highly personalized."
            )
    else:
        if not analysis["profile_summary"]:
            resolved_direction = (
                analysis["career_fit_summary"].get("primary_direction")
                or primary_direction
            )
            analysis["profile_summary"] = (
                f"Profile and career analysis suggests the strongest direction is "
                f"{resolved_direction.lower()} based on the available structured evidence."
            )

    return analysis


def _normalize_pathway_analysis(parsed: Dict[str, Any]) -> Dict[str, Any]:
    pathway_analysis = _ensure_dict(parsed.get("pathway_analysis", {}))
    candidate_pathways = _ensure_list(pathway_analysis.get("candidate_pathways", []))

    normalized_candidates = []
    for candidate in candidate_pathways:
        candidate_dict = _ensure_dict(candidate)
        normalized_candidates.append(
            {
                "pathway_name": _ensure_string(candidate_dict.get("pathway_name")),
                "pathway_type": _ensure_string(candidate_dict.get("pathway_type")),
                "suitability_score": candidate_dict.get("suitability_score", 0.0),
                "confidence_band": _ensure_string(candidate_dict.get("confidence_band")),
                "supporting_evidence": _ensure_list(
                    candidate_dict.get("supporting_evidence", [])
                ),
                "recommended_actions": _ensure_list(
                    candidate_dict.get("recommended_actions", [])
                ),
                "pros": _ensure_list(candidate_dict.get("pros", [])),
                "risks": _ensure_list(candidate_dict.get("risks", [])),
                "why_this_matches_user": _ensure_string(
                    candidate_dict.get("why_this_matches_user")
                ),
            }
        )

    return {
        **pathway_analysis,
        "candidate_pathways": normalized_candidates,
    }


def _normalize_final_response_context(parsed: Dict[str, Any]) -> Dict[str, Any]:
    final_response_context = _ensure_dict(parsed.get("final_response_context", {}))

    return {
        **final_response_context,
        "direct_answer": _ensure_string(final_response_context.get("direct_answer")),
        "recommended_pathways": _ensure_list(
            final_response_context.get("recommended_pathways", [])
        ),
        "top_recommendation": _ensure_dict(
            final_response_context.get("top_recommendation", {})
        ),
        "warnings": _ensure_list(final_response_context.get("warnings", [])),
        "assumptions": _ensure_list(final_response_context.get("assumptions", [])),
        "explanation_points": _ensure_list(
            final_response_context.get("explanation_points", [])
        ),
    }


def _format_role_or_company_target(item: Any) -> str:
    if isinstance(item, str):
        return _ensure_string(item)

    item_dict = _ensure_dict(item)
    role = _ensure_string(item_dict.get("role") or item_dict.get("title"))
    company = _ensure_string(
        item_dict.get("company")
        or item_dict.get("company_name")
        or item_dict.get("company_category")
    )

    if role and company:
        return f"{role} in {company}"
    if role:
        return role
    if company:
        return company

    return ""


def _format_project_direction(item: Any) -> str:
    if isinstance(item, str):
        return _ensure_string(item)

    item_dict = _ensure_dict(item)
    theme = _ensure_string(
        item_dict.get("project_theme")
        or item_dict.get("research_direction")
        or item_dict.get("research direction")
        or item_dict.get("theme")
    )
    if theme:
        return theme

    promising_directions = _ensure_list(item_dict.get("promising_directions", []))
    for direction in promising_directions:
        direction_str = _ensure_string(direction)
        if direction_str:
            return direction_str

    return ""


def _format_course_label(item: Any) -> str:
    item_dict = _ensure_dict(item)
    course_code = _ensure_string(item_dict.get("course_code"))
    course_name = _ensure_string(item_dict.get("course_name"))

    if course_code and course_name:
        return f"{course_code} ({course_name})"
    if course_code:
        return course_code
    if course_name:
        return course_name
    return ""


def _extract_role_targets(
    profile_career_analysis: Dict[str, Any],
    user_query: str,
) -> List[str]:
    targets: List[str] = []

    for item in _ensure_list(profile_career_analysis.get("eligible_roles_or_companies", [])):
        formatted = _format_role_or_company_target(item)
        if formatted and formatted not in targets:
            targets.append(formatted)

    if targets:
        return targets[:3]

    query = _ensure_string(user_query).lower()
    if "ai" in query or "artificial intelligence" in query:
        return [
            "AI engineer roles",
            "machine learning engineer roles",
            "data science or applied AI roles",
        ]

    if "placement" in query or "company" in query:
        return [
            "product engineering roles",
            "software roles",
            "analytics-oriented roles",
        ]

    return []


def _extract_project_directions(profile_career_analysis: Dict[str, Any]) -> List[str]:
    directions: List[str] = []

    for item in _ensure_list(profile_career_analysis.get("project_or_research_matches", [])):
        formatted = _format_project_direction(item)
        if formatted and formatted not in directions:
            directions.append(formatted)

    return directions[:3]


def _extract_action_items(
    profile_career_analysis: Dict[str, Any],
    user_query: str,
) -> List[str]:
    actions: List[str] = []

    actions = _merge_unique_strings(
        actions,
        _normalize_string_list(
            profile_career_analysis.get("placement_alignment_notes", [])
        ),
    )

    for gap in _ensure_list(profile_career_analysis.get("skill_gaps", [])):
        gap_str = _ensure_string(gap)
        if gap_str:
            actions = _merge_unique_strings(actions, [f"Close the gap in {gap_str}."])

    for direction in _extract_project_directions(profile_career_analysis):
        actions = _merge_unique_strings(
            actions,
            [f"Build at least one strong project in {direction}."],
        )

    if actions:
        return actions[:3]

    query = _ensure_string(user_query).lower()
    if "ai" in query or "artificial intelligence" in query:
        return [
            "Build 1 to 2 strong AI projects with measurable results and clear writeups.",
            "Prepare for coding interviews along with ML fundamentals and model-evaluation basics.",
            "Target internships or placements in AI, ML, analytics, or backend-plus-ML roles.",
        ]

    if "placement" in query:
        return [
            "Prioritize a portfolio, interview prep, and role-focused resume positioning.",
            "Target roles that match your strongest demonstrated skills first.",
        ]

    return []


def _build_candidate_pathway(
    pathway_name: str,
    pathway_type: str,
    supporting_evidence: List[str],
    recommended_actions: List[str],
    pros: List[str],
    risks: List[str],
    why_this_matches_user: str,
    confidence_band: str,
    suitability_score: float,
) -> Dict[str, Any]:
    return {
        "pathway_name": pathway_name,
        "pathway_type": pathway_type,
        "suitability_score": suitability_score,
        "confidence_band": confidence_band,
        "supporting_evidence": supporting_evidence,
        "recommended_actions": recommended_actions,
        "pros": pros,
        "risks": risks,
        "why_this_matches_user": why_this_matches_user,
    }


def _build_deterministic_career_synthesis(
    user_query: str,
    career_preference: str,
    query_context: Dict[str, Any],
    user_context: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    has_profile_evidence = any(
        [
            bool(_ensure_dict(user_context.get("resume_structured", {}))),
            bool(_normalize_string_list(profile_career_analysis.get("identified_skills", []))),
            bool(_normalize_string_list(profile_career_analysis.get("work_experience_signals", []))),
            bool(_normalize_string_list(profile_career_analysis.get("project_signals", []))),
            bool(_ensure_list(profile_career_analysis.get("eligible_roles_or_companies", []))),
            bool(_ensure_list(profile_career_analysis.get("project_or_research_matches", []))),
        ]
    )

    primary_direction = (
        _ensure_dict(profile_career_analysis.get("career_fit_summary", {})).get(
            "primary_direction"
        )
        or _infer_primary_direction(query_context, user_query, career_preference)
    )
    role_targets = _extract_role_targets(profile_career_analysis, user_query)
    action_items = _extract_action_items(profile_career_analysis, user_query)
    project_directions = _extract_project_directions(profile_career_analysis)
    interests = _normalize_string_list(
        profile_career_analysis.get("identified_interests", [])
    )
    if not interests:
        interests = _infer_query_interests(query_context, user_query)

    warnings: List[str] = []
    assumptions: List[str] = []
    explanation_points: List[str] = []

    if not has_profile_evidence:
        warnings.append(
            "This guidance is based mostly on your stated goal because structured profile evidence is limited in this run."
        )
        assumptions.append(
            "You are aiming for AI-oriented placements rather than a purely research-first path."
        )

    if role_targets:
        explanation_points.append(f"Best-fit targets: {_join_phrases(role_targets[:3])}.")

    if project_directions:
        explanation_points.append(
            f"Helpful project themes: {_join_phrases(project_directions[:2])}."
        )

    if action_items:
        explanation_points.append(
            "Next steps: " + "; ".join(_strip_terminal_punctuation(item) for item in action_items[:3])
        )

    fit_rationale = _normalize_string_list(
        _ensure_dict(profile_career_analysis.get("career_fit_summary", {})).get(
            "fit_rationale", []
        )
    )
    if fit_rationale:
        explanation_points.append(
            f"Why this path fits: {_join_phrases(fit_rationale[:2])}."
        )

    roles_sentence = _join_phrases(role_targets[:3]) or (
        "AI engineer roles, machine learning engineer roles, and applied AI or data science roles"
    )

    direct_parts = [
        (
            f"A good path for placements in AI is to focus on {roles_sentence} "
            f"instead of trying to target every possible AI role at once."
        )
    ]

    if project_directions:
        direct_parts.append(
            f"You should build depth through projects in areas like {_join_phrases(project_directions[:2])} so your profile looks concrete to recruiters."
        )
    elif action_items:
        action_clauses = [
            _to_action_clause(item) for item in action_items[:2] if _to_action_clause(item)
        ]
        if action_clauses:
            direct_parts.append(
                f"The most practical next move is to {_join_phrases(action_clauses)}."
            )

    if not has_profile_evidence:
        direct_parts.append(
            "Because I do not have strong resume or profile evidence in this run, treat this as directional advice rather than a personalized fit ranking."
        )

    direct_answer = _join_sentences(direct_parts)

    final_answer_parts = [direct_answer]

    if action_items:
        final_answer_parts.append(
            "Priority next steps: "
            + "; ".join(_strip_terminal_punctuation(item) for item in action_items[:3])
            + "."
        )

    if interests:
        final_answer_parts.append(
            "This path is most aligned with your interest in "
            + _join_phrases(interests[:3]).lower()
            + "."
        )

    final_answer = "\n\n".join(
        part for part in final_answer_parts if _ensure_string(part)
    ).strip()

    candidate_pathway = _build_candidate_pathway(
        pathway_name=primary_direction,
        pathway_type="career",
        supporting_evidence=fit_rationale[:3] or interests[:3],
        recommended_actions=action_items[:3],
        pros=[
            "Directly aligned with AI-oriented placements.",
            "Lets you build a focused portfolio instead of spreading effort too thin.",
        ],
        risks=warnings[:1]
        or [
            "Without stronger profile evidence, this should be treated as directional guidance."
        ],
        why_this_matches_user=(
            profile_career_analysis.get("profile_summary")
            or f"This matches your stated goal of building toward {primary_direction.lower()}."
        ),
        confidence_band="moderate" if has_profile_evidence else "low_to_moderate",
        suitability_score=0.72 if has_profile_evidence else 0.58,
    )

    return {
        "pathway_analysis": {
            "candidate_pathways": [candidate_pathway],
        },
        "final_response_context": {
            "direct_answer": direct_answer,
            "recommended_pathways": [primary_direction],
            "top_recommendation": {
                "pathway_name": primary_direction,
                "why": candidate_pathway["why_this_matches_user"],
                "recommended_actions": action_items[:3],
            },
            "warnings": warnings,
            "assumptions": assumptions,
            "explanation_points": explanation_points,
        },
        "final_answer": final_answer,
    }


def _build_deterministic_academic_synthesis(
    query_context: Dict[str, Any],
    academic_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    academic_summary = _ensure_string(academic_analysis.get("academic_summary"))
    course_labels = [
        label
        for label in [
            _format_course_label(item)
            for item in _ensure_list(academic_analysis.get("eligible_next_courses", []))
        ]
        if label
    ]
    warnings = _normalize_string_list(academic_analysis.get("academic_risk_flags", []))
    constraints = _normalize_string_list(
        academic_analysis.get("regulation_constraints_used", [])
    )

    direct_parts = [
        academic_summary
        or "Based on the available academic context, I can only give partial guidance right now."
    ]

    if course_labels:
        direct_parts.append(
            f"The clearest next options from the current analysis are {_join_phrases(course_labels[:3])}."
        )

    if constraints:
        direct_parts.append(
            f"Relevant rule context used here: {_join_phrases(constraints[:2])}."
        )

    direct_answer = _join_sentences(direct_parts)

    final_answer_parts = [direct_answer]
    if warnings:
        final_answer_parts.append(
            "Main watchouts: " + _join_phrases(warnings[:3]) + "."
        )

    final_answer = "\n\n".join(part for part in final_answer_parts if part).strip()

    return {
        "pathway_analysis": {"candidate_pathways": []},
        "final_response_context": {
            "direct_answer": direct_answer,
            "recommended_pathways": [],
            "top_recommendation": {},
            "warnings": warnings[:3],
            "assumptions": _normalize_string_list(
                academic_analysis.get("assumptions", [])
            )[:3],
            "explanation_points": [],
        },
        "final_answer": final_answer,
    }


def _build_deterministic_generic_synthesis(
    user_query: str,
) -> Dict[str, Any]:
    direct_answer = (
        "Based on the available context, I can give only partial guidance right now. "
        "If you share a transcript, resume, or more specific constraints, I can make the advice much more personalized."
    )

    return {
        "pathway_analysis": {"candidate_pathways": []},
        "final_response_context": {
            "direct_answer": direct_answer,
            "recommended_pathways": [],
            "top_recommendation": {},
            "warnings": [
                "Structured profile and academic evidence is limited for this answer."
            ],
            "assumptions": [f"The guidance is responding to: {user_query}"],
            "explanation_points": [],
        },
        "final_answer": direct_answer,
    }


def _build_deterministic_final_synthesis(
    user_query: str,
    career_preference: str,
    query_context: Dict[str, Any],
    user_context: Dict[str, Any],
    academic_analysis: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    query_lower = _ensure_string(user_query).lower()
    intent = _ensure_string(query_context.get("intent", "general_query"))

    if (
        intent == "career_query"
        or "placement" in query_lower
        or "company" in query_lower
        or "profile" in query_lower
    ):
        return _build_deterministic_career_synthesis(
            user_query=user_query,
            career_preference=career_preference,
            query_context=query_context,
            user_context=user_context,
            profile_career_analysis=profile_career_analysis,
        )

    if academic_analysis.get("academic_summary") or academic_analysis.get(
        "eligible_next_courses"
    ):
        return _build_deterministic_academic_synthesis(
            query_context=query_context,
            academic_analysis=academic_analysis,
        )

    return _build_deterministic_generic_synthesis(user_query=user_query)


def query_planner_router_node(state: AdvisorState) -> AdvisorState:
    return query_planner_node(state)


def academic_analyzer_node(state: AdvisorState) -> AdvisorState:
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    institutional_context = _ensure_dict(state.get("institutional_context", {}))
    retrieved_context = _ensure_dict(state.get("retrieved_context", {}))
    recent_chat_history = _ensure_list(state.get("recent_chat_history", []))
    session_summary = _ensure_dict(state.get("session_summary", {}))
    memory_context = _ensure_dict(state.get("memory_context", {}))

    user_query = _ensure_string(state.get("message", ""))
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
    academic_analysis = _normalize_academic_analysis(
        parsed=parsed,
        state=state,
        retrieved_context=enriched_retrieved_context,
    )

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
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    institutional_context = _ensure_dict(state.get("institutional_context", {}))
    academic_analysis = _ensure_dict(state.get("academic_analysis", {}))
    retrieved_context = _ensure_dict(state.get("retrieved_context", {}))
    recent_chat_history = _ensure_list(state.get("recent_chat_history", []))
    session_summary = _ensure_dict(state.get("session_summary", {}))
    memory_context = _ensure_dict(state.get("memory_context", {}))

    user_query = _ensure_string(state.get("message", ""))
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
    profile_career_analysis = _normalize_profile_career_analysis(
        parsed=parsed,
        state=state,
        institutional_context=enriched_institutional_context,
    )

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
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    academic_analysis = _ensure_dict(state.get("academic_analysis", {}))
    profile_career_analysis = _ensure_dict(state.get("profile_career_analysis", {}))
    retrieved_context = _ensure_dict(state.get("retrieved_context", {}))
    recent_chat_history = _ensure_list(state.get("recent_chat_history", []))
    session_summary = _ensure_dict(state.get("session_summary", {}))
    memory_context = _ensure_dict(state.get("memory_context", {}))

    user_query = _ensure_string(state.get("message", ""))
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

    pathway_analysis = _normalize_pathway_analysis(parsed)
    final_response_context = _normalize_final_response_context(parsed)

    raw_direct_answer = _clean_text_response(
        final_response_context.get("direct_answer", "")
    )
    raw_final_answer = _clean_text_response(parsed.get("final_answer", ""))

    meta_output_rejected = False
    fallback_raw_output = ""
    fallback_used = False
    deterministic_used = False
    final_answer_source = "llm_json"

    direct_answer = (
        raw_direct_answer if _is_useful_student_facing_answer(raw_direct_answer) else ""
    )
    final_answer = (
        raw_final_answer if _is_useful_student_facing_answer(raw_final_answer) else ""
    )

    if (raw_direct_answer and not direct_answer) or (raw_final_answer and not final_answer):
        meta_output_rejected = True

    if not final_answer and direct_answer:
        final_answer = direct_answer
        final_answer_source = "llm_direct_answer"

    if not direct_answer or not final_answer:
        fallback_used = True
        fallback_prompt = _build_fallback_final_answer_prompt(
            user_query=user_query,
            career_preference=career_preference,
            query_context=query_context,
            user_context=user_context,
            academic_analysis=academic_analysis,
            profile_career_analysis=profile_career_analysis,
            retrieved_context=enriched_retrieved_context,
        )
        fallback_raw_output = call_llm(
            fallback_prompt,
            system_prompt=(
                "You are a helpful IIIT-Delhi academic advisor. "
                "Return only a plain-text answer."
            ),
        )
        fallback_text = _clean_text_response(fallback_raw_output)

        if _is_useful_student_facing_answer(fallback_text):
            if not direct_answer:
                direct_answer = fallback_text
            if not final_answer:
                final_answer = fallback_text
            final_answer_source = "llm_fallback"
        elif fallback_text:
            meta_output_rejected = True

    if not direct_answer or not final_answer:
        deterministic_used = True
        deterministic_payload = _build_deterministic_final_synthesis(
            user_query=user_query,
            career_preference=career_preference,
            query_context=query_context,
            user_context=user_context,
            academic_analysis=academic_analysis,
            profile_career_analysis=profile_career_analysis,
        )

        pathway_analysis = deterministic_payload["pathway_analysis"]
        final_response_context = deterministic_payload["final_response_context"]
        direct_answer = _ensure_string(final_response_context.get("direct_answer"))
        final_answer = _ensure_string(deterministic_payload.get("final_answer"))
        final_answer_source = "deterministic"

    if not direct_answer:
        direct_answer = final_answer

    if final_response_context.get("direct_answer") != direct_answer:
        final_response_context = {
            **final_response_context,
            "direct_answer": direct_answer,
        }

    if not final_answer:
        final_answer = (
            "I could not generate a complete final answer from the current analysis. "
            "Please try again or upload more context such as your transcript or regulations."
        )
        final_answer_source = "hard_fallback"

    return {
        **state,
        "pathway_analysis": pathway_analysis,
        "final_response_context": final_response_context,
        "final_answer": final_answer,
        "reasoning": {
            **state.get("reasoning", {}),
            "final_advisor_raw_output": llm_output,
            "final_advisor_completed": True,
            "final_advisor_fallback_used": fallback_used,
            "final_advisor_fallback_raw_output": fallback_raw_output,
            "final_advisor_meta_output_rejected": meta_output_rejected,
            "final_advisor_deterministic_synthesis_used": deterministic_used,
            "final_advisor_final_answer_source": final_answer_source,
        },
    }
