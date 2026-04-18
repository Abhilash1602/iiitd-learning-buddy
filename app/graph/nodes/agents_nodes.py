import ast
import json
import re
from typing import Any, Dict, List

from app.graph.nodes.query_planner import query_planner_node
from app.graph.schemas.pathway_graph import PathwayGraphPayload
from app.graph.state import AdvisorState
from app.prompts.academic_analyzer_prompt import build_academic_analyzer_prompt
from app.prompts.final_analyzer_prompt import build_final_advisor_prompt
from app.prompts.pathway_planner_prompt import build_pathway_planner_prompt
from app.prompts.profile_analyzer_prompt import build_profile_career_analyzer_prompt
from app.services.llm_service import call_llm
from app.services.neo4j_service import neo4j_service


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


def _validate_pathway_graph_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    validated = PathwayGraphPayload.model_validate(payload)
    serialized = validated.model_dump(by_alias=True)

    nodes = _ensure_list(serialized.get("nodes", []))
    edges = _ensure_list(serialized.get("edges", []))

    if not nodes:
        raise ValueError("Pathway graph must include at least one node.")

    if not edges:
        raise ValueError("Pathway graph must include at least one edge.")

    node_ids = set()
    for node in nodes:
        node_dict = _ensure_dict(node)
        node_id = _ensure_string(node_dict.get("id"))
        node_label = _ensure_string(node_dict.get("label")).lower()

        if not node_id:
            raise ValueError("Every pathway graph node must have a non-empty id.")
        if node_id in node_ids:
            raise ValueError(f"Duplicate pathway graph node id: {node_id}")
        if any(
            phrase in node_label
            for phrase in ["example course", "cse6xx", "sample course"]
        ):
            raise ValueError("Pathway graph contains placeholder course labels.")

        node_ids.add(node_id)

    for edge in edges:
        edge_dict = _ensure_dict(edge)
        source = _ensure_string(edge_dict.get("from"))
        target = _ensure_string(edge_dict.get("to"))
        if source not in node_ids or target not in node_ids:
            raise ValueError(
                "Every pathway graph edge must reference existing node ids."
            )

    return serialized


def _build_pathway_graph_repair_prompt(
    user_query: str,
    query_context: Dict[str, Any],
    pathway_context: Dict[str, Any],
    raw_output: str,
    validation_error: str,
) -> str:
    return f"""
You are repairing a malformed pathway graph JSON for an IIIT-Delhi M.Tech advisor.

Return only valid JSON matching this schema:
{{
  "kind": "pathway_graph",
  "title": "...",
  "summary": "...",
  "root_node_id": "Start",
  "nodes": [
    {{"id": "Start", "label": "M.Tech CSE Start", "group": "milestone"}}
  ],
  "edges": [
    {{"from": "Start", "to": "TRACK_AI", "label": "Choose Track", "kind": "branch"}}
  ]
}}

Allowed groups:
milestone, program_track, core_course, elective, project, capstone, thesis, career_goal, research_goal

Allowed edge kinds:
branch, term_flow, prerequisite, requires_course, next_step

Rules:
1. Return JSON only. No markdown.
2. Keep only evidence-backed courses/projects from the provided pathway context.
3. Keep milestone nodes concise and generic.
4. Use `from` and `to` for edges.
5. Fix the validation issue and preserve as much valid structure as possible.

User query:
{user_query}

Query context:
{_safe_dump(query_context)}

Pathway context:
{_safe_dump(pathway_context)}

Malformed output:
{raw_output}

Validation error:
{validation_error}
""".strip()


def _infer_pathway_target_mode(
    query_context: Dict[str, Any],
    career_preference: str,
) -> str:
    preference = _ensure_string(career_preference).lower()
    if preference in {"placement", "research", "balanced"}:
        return preference

    sub_intents = [str(item).strip().lower() for item in _ensure_list(query_context.get("sub_intents", []))]
    if "research_guidance" in sub_intents:
        return "research"
    if "placement_guidance" in sub_intents or "company_fit" in sub_intents:
        return "placement"
    return "balanced"


def _build_fallback_pathway_graph(
    query_context: Dict[str, Any],
    career_preference: str,
) -> Dict[str, Any]:
    target_mode = _infer_pathway_target_mode(query_context, career_preference)
    title_suffix = "Placements" if target_mode == "placement" else "Research"

    return {
        "kind": "pathway_graph",
        "title": f"M.Tech CSE Pathway for {title_suffix}",
        "summary": (
            "A deterministic fallback pathway view showing the main program and "
            "career-direction branches for a fresh student."
        ),
        "root_node_id": "Start",
        "nodes": [
            {
                "id": "Start",
                "label": "M.Tech CSE Start",
                "group": "milestone",
            },
            {
                "id": "TRACK_CSE_GEN",
                "label": "CSE General",
                "group": "program_track",
            },
            {
                "id": "TRACK_AI",
                "label": "AI Specialization",
                "group": "program_track",
            },
            {
                "id": "GOAL_PLACEMENT",
                "label": "Placement Goal",
                "group": "career_goal",
            },
            {
                "id": "GOAL_RESEARCH",
                "label": "Research Goal",
                "group": "research_goal",
            },
        ],
        "edges": [
            {
                "from": "Start",
                "to": "TRACK_CSE_GEN",
                "label": "Choose Track",
                "kind": "branch",
            },
            {
                "from": "Start",
                "to": "TRACK_AI",
                "label": "Choose Track",
                "kind": "branch",
            },
            {
                "from": "TRACK_CSE_GEN",
                "to": "GOAL_PLACEMENT",
                "label": "Placement Path",
                "kind": "next_step",
            },
            {
                "from": "TRACK_CSE_GEN",
                "to": "GOAL_RESEARCH",
                "label": "Research Path",
                "kind": "next_step",
            },
            {
                "from": "TRACK_AI",
                "to": "GOAL_PLACEMENT",
                "label": "Placement Path",
                "kind": "next_step",
            },
            {
                "from": "TRACK_AI",
                "to": "GOAL_RESEARCH",
                "label": "Research Path",
                "kind": "next_step",
            },
        ],
    }


PATHWAY_AI_KEYWORDS = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "natural language processing",
    "nlp",
    "computer vision",
    "vision",
    "data mining",
    "intelligent systems",
]

PATHWAY_FOUNDATION_KEYWORDS = [
    "programming",
    "algorithm",
    "database",
    "operating systems",
    "operating system",
    "computer networks",
    "network",
    "security",
    "systems",
]

PATHWAY_PLACEMENT_KEYWORDS = PATHWAY_AI_KEYWORDS + PATHWAY_FOUNDATION_KEYWORDS
PATHWAY_RESEARCH_KEYWORDS = [
    "advanced",
    "special topics",
    "theory",
    "research",
    "machine learning",
    "artificial intelligence",
    "vision",
    "nlp",
]


def _normalize_term_token(value: Any) -> str:
    normalized = _ensure_string(value).lower()
    if "monsoon" in normalized:
        return "monsoon"
    if "winter" in normalized:
        return "winter"
    return ""


def _sanitize_graph_id(value: Any) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", _ensure_string(value)).strip("_")
    return sanitized or "NODE"


def _collect_pathway_signal_text(
    user_query: str,
    user_context: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
) -> str:
    text_parts: List[str] = [_ensure_string(user_query)]
    resume_structured = _ensure_dict(user_context.get("resume_structured", {}))

    for item in _ensure_list(resume_structured.get("projects", [])):
        item_dict = _ensure_dict(item)
        text_parts.append(_ensure_string(item_dict.get("name")))
        text_parts.append(_ensure_string(item_dict.get("description")))

    for item in _ensure_list(resume_structured.get("work_experience", [])):
        item_dict = _ensure_dict(item)
        text_parts.append(_ensure_string(item_dict.get("company")))
        text_parts.append(_ensure_string(item_dict.get("role")))
        text_parts.append(_ensure_string(item_dict.get("description")))

    for field_name in ["identified_skills", "identified_interests", "project_signals"]:
        for item in _ensure_list(profile_career_analysis.get(field_name, [])):
            text_parts.append(_ensure_string(item))

    return " ".join(part for part in text_parts if part).lower()


def _keyword_match_score(text: str, keywords: List[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def _score_pathway_course(
    course: Dict[str, Any],
    branch: str,
    target_mode: str,
    requested_term: str,
    signal_text: str,
    has_academic_history: bool,
) -> int:
    course_code = _ensure_string(course.get("course_code")).upper()
    course_name = _ensure_string(course.get("name")).lower()
    category_hint = _ensure_string(course.get("category_hint")).lower()
    course_term = _normalize_term_token(course.get("term"))
    prerequisite_count = len(_ensure_list(course.get("prerequisite_course_codes", [])))
    combined_text = " ".join([course_code.lower(), course_name, category_hint]).strip()

    score = 0
    if course_code.startswith("CSE"):
        score += 12
    elif any(keyword in combined_text for keyword in PATHWAY_AI_KEYWORDS):
        score += 3
    else:
        score -= 8

    if requested_term:
        if course_term == requested_term:
            score += 8
        elif course_term:
            score -= 4

    if branch == "ai":
        score += _keyword_match_score(combined_text, PATHWAY_AI_KEYWORDS) * 7
        if any(token in combined_text for token in ["intelligent", "learning"]):
            score += 2
    else:
        score += _keyword_match_score(combined_text, PATHWAY_FOUNDATION_KEYWORDS) * 6
        if any(keyword in combined_text for keyword in PATHWAY_AI_KEYWORDS):
            score -= 1

    if target_mode == "placement":
        score += _keyword_match_score(combined_text, PATHWAY_PLACEMENT_KEYWORDS) * 3
    elif target_mode == "research":
        score += _keyword_match_score(combined_text, PATHWAY_RESEARCH_KEYWORDS) * 3

    for keyword in PATHWAY_PLACEMENT_KEYWORDS:
        if keyword in signal_text and keyword in combined_text:
            score += 3

    if not has_academic_history and prerequisite_count == 0:
        score += 2

    if course_code.startswith(("CSE5", "CSE6")):
        score += 2

    return score


def _select_relevant_pathway_courses(
    courses: List[Dict[str, Any]],
    branch: str,
    target_mode: str,
    requested_term: str,
    signal_text: str,
    has_academic_history: bool,
    max_count: int = 4,
) -> List[Dict[str, Any]]:
    scored_courses: List[tuple[int, Dict[str, Any]]] = []
    seen_course_codes = set()

    for course in courses:
        course_dict = _ensure_dict(course)
        course_code = _ensure_string(course_dict.get("course_code")).upper()
        if not course_code or course_code in seen_course_codes:
            continue

        score = _score_pathway_course(
            course=course_dict,
            branch=branch,
            target_mode=target_mode,
            requested_term=requested_term,
            signal_text=signal_text,
            has_academic_history=has_academic_history,
        )
        scored_courses.append((score, course_dict))
        seen_course_codes.add(course_code)

    scored_courses.sort(
        key=lambda item: (
            item[0],
            _normalize_term_token(item[1].get("term")) == requested_term,
            _ensure_string(item[1].get("course_code")),
        ),
        reverse=True,
    )

    selected = [course for score, course in scored_courses if score > 0][:max_count]
    if selected:
        return selected

    fallback = []
    for _, course in scored_courses:
        course_code = _ensure_string(course.get("course_code")).upper()
        if course_code.startswith("CSE"):
            fallback.append(course)
        if len(fallback) >= max_count:
            break
    return fallback


def _select_relevant_pathway_project(
    projects: List[Dict[str, Any]],
    selected_courses: List[Dict[str, Any]],
    target_mode: str,
    signal_text: str,
) -> Dict[str, Any]:
    selected_course_codes = {
        _ensure_string(course.get("course_code")).upper() for course in selected_courses
    }
    best_project: Dict[str, Any] = {}
    best_score = 0

    for project in projects:
        project_dict = _ensure_dict(project)
        title = _ensure_string(project_dict.get("title")).lower()
        project_type = _ensure_string(project_dict.get("type")).lower()
        required_course_codes = {
            _ensure_string(code).upper()
            for code in _ensure_list(project_dict.get("required_course_codes", []))
        }

        score = 0
        score += _keyword_match_score(title, PATHWAY_AI_KEYWORDS) * 5
        if target_mode == "placement":
            score += _keyword_match_score(title, PATHWAY_PLACEMENT_KEYWORDS) * 2
        elif target_mode == "research":
            score += _keyword_match_score(title, PATHWAY_RESEARCH_KEYWORDS) * 2
        if "capstone" in project_type or "ip" in project_type:
            score += 3
        score += len(selected_course_codes.intersection(required_course_codes)) * 4

        for keyword in PATHWAY_AI_KEYWORDS + PATHWAY_FOUNDATION_KEYWORDS:
            if keyword in signal_text and keyword in title:
                score += 2

        if score > best_score:
            best_score = score
            best_project = project_dict

    return best_project if best_score > 0 else {}


def _build_course_graph_node(course: Dict[str, Any]) -> Dict[str, Any]:
    course_code = _ensure_string(course.get("course_code")).upper()
    course_name = _ensure_string(course.get("name"))
    course_term = _normalize_term_token(course.get("term")) or None
    credits = course.get("credits")
    subtitle_parts = []
    if course_term:
        subtitle_parts.append(course_term.title())
    if credits not in (None, "", "N/A"):
        subtitle_parts.append(f"{credits} credits")

    group_hint = _ensure_string(course.get("group_hint")).lower()
    group = "elective" if group_hint == "elective" else "core_course"

    return {
        "id": f"COURSE_{_sanitize_graph_id(course_code or course_name)}",
        "label": f"{course_code}: {course_name}" if course_code else course_name,
        "group": group,
        "subtitle": " | ".join(subtitle_parts) if subtitle_parts else None,
        "term": course_term,
        "meta": {
            "course_code": course_code,
            "course_name": course_name,
            "credits": credits,
            "prerequisite_course_codes": _ensure_list(
                course.get("prerequisite_course_codes", [])
            ),
        },
    }


def _query_requests_track_comparison(
    user_query: str,
    query_context: Dict[str, Any],
) -> bool:
    query_lower = _ensure_string(user_query).lower()
    if _ensure_string(query_context.get("comparison_mode")) == "gen_vs_ai":
        return True
    return (
        ("general" in query_lower and ("ai specialization" in query_lower or "ai" in query_lower))
        or " vs " in query_lower
    )


def _query_mentions_research_goal(
    user_query: str,
    query_context: Dict[str, Any],
) -> bool:
    query_lower = _ensure_string(user_query).lower()
    if "research" in query_lower:
        return True
    return "research_direction" in _ensure_list(query_context.get("sub_intents", []))


def _build_deterministic_pathway_graph(
    user_query: str,
    career_preference: str,
    query_context: Dict[str, Any],
    user_context: Dict[str, Any],
    academic_analysis: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
    pathway_context: Dict[str, Any],
) -> Dict[str, Any]:
    target_mode = _infer_pathway_target_mode(query_context, career_preference)
    requested_term = _normalize_term_token(query_context.get("requested_term"))
    program_scope = _ensure_string(query_context.get("program_scope", "UNKNOWN")) or "UNKNOWN"
    compare_tracks = _query_requests_track_comparison(user_query, query_context)
    include_research_goal = _query_mentions_research_goal(user_query, query_context) or compare_tracks
    signal_text = _collect_pathway_signal_text(
        user_query=user_query,
        user_context=user_context,
        profile_career_analysis=profile_career_analysis,
    )
    has_academic_history = bool(
        _ensure_list(user_context.get("transcript_structured", []))
        or _ensure_list(academic_analysis.get("eligible_next_courses", []))
    )

    all_courses = _ensure_list(pathway_context.get("courses", []))
    all_projects = _ensure_list(pathway_context.get("projects", []))

    general_courses = _select_relevant_pathway_courses(
        courses=all_courses,
        branch="general",
        target_mode=target_mode,
        requested_term=requested_term,
        signal_text=signal_text,
        has_academic_history=has_academic_history,
        max_count=3,
    )
    ai_courses = _select_relevant_pathway_courses(
        courses=all_courses,
        branch="ai",
        target_mode=target_mode,
        requested_term=requested_term,
        signal_text=signal_text,
        has_academic_history=has_academic_history,
        max_count=4,
    )

    nodes: List[Dict[str, Any]] = [
        {
            "id": "Start",
            "label": "M.Tech CSE Start",
            "group": "milestone",
            "subtitle": None,
            "term": None,
            "meta": {"program_scope": program_scope},
        }
    ]
    edges: List[Dict[str, Any]] = []

    def ensure_node(node: Dict[str, Any]) -> None:
        if not any(_ensure_string(existing.get("id")) == _ensure_string(node.get("id")) for existing in nodes):
            nodes.append(node)

    def add_track_branch(
        track_id: str,
        track_label: str,
        selected_courses: List[Dict[str, Any]],
    ) -> None:
        ensure_node(
            {
                "id": track_id,
                "label": track_label,
                "group": "program_track",
                "subtitle": None,
                "term": None,
                "meta": {"target_mode": target_mode},
            }
        )
        edges.append(
            {
                "from": "Start",
                "to": track_id,
                "label": "Choose Track",
                "kind": "branch",
            }
        )

        selected_course_nodes = [_build_course_graph_node(course) for course in selected_courses]
        selected_course_ids = {
            _ensure_string(node.get("id")): _ensure_list(
                _ensure_dict(node.get("meta", {})).get("prerequisite_course_codes", [])
            )
            for node in selected_course_nodes
        }
        selected_code_to_node_id = {
            _ensure_string(_ensure_dict(node.get("meta", {})).get("course_code")).upper(): _ensure_string(node.get("id"))
            for node in selected_course_nodes
        }

        if not selected_course_nodes:
            return

        for node in selected_course_nodes:
            ensure_node(node)
            edges.append(
                {
                    "from": track_id,
                    "to": _ensure_string(node.get("id")),
                    "label": f"{requested_term.title()} Term" if requested_term else "Recommended Course",
                    "kind": "term_flow",
                }
            )

        for node in selected_course_nodes:
            node_id = _ensure_string(node.get("id"))
            prerequisite_codes = selected_course_ids.get(node_id, [])
            for prerequisite_code in prerequisite_codes:
                prerequisite_node_id = selected_code_to_node_id.get(
                    _ensure_string(prerequisite_code).upper()
                )
                if prerequisite_node_id:
                    edges.append(
                        {
                            "from": prerequisite_node_id,
                            "to": node_id,
                            "label": "Prerequisite",
                            "kind": "prerequisite",
                        }
                    )

        selected_project = _select_relevant_pathway_project(
            projects=all_projects,
            selected_courses=selected_courses,
            target_mode=target_mode,
            signal_text=signal_text,
        )
        if selected_project:
            project_title = _ensure_string(selected_project.get("title"))
            project_group = _ensure_string(selected_project.get("group_hint")).lower()
            if project_group not in {"project", "capstone", "thesis"}:
                project_group = "project"
            project_id = f"PROJECT_{_sanitize_graph_id(project_title)}"
            ensure_node(
                {
                    "id": project_id,
                    "label": project_title,
                    "group": project_group,
                    "subtitle": _ensure_string(selected_project.get("type")) or None,
                    "term": None,
                    "meta": {
                        "required_course_codes": _ensure_list(
                            selected_project.get("required_course_codes", [])
                        )
                    },
                }
            )
            edges.append(
                {
                    "from": track_id,
                    "to": project_id,
                    "label": "Project / Capstone",
                    "kind": "next_step",
                }
            )

    if compare_tracks:
        add_track_branch("TRACK_CSE_GEN", "CSE General", general_courses)
        add_track_branch("TRACK_AI", "AI Specialization", ai_courses)
    else:
        if program_scope == "CSE_GEN":
            add_track_branch("TRACK_CSE_GEN", "CSE General", general_courses)
        else:
            add_track_branch("TRACK_AI", "AI Specialization", ai_courses or general_courses)

    if target_mode in {"placement", "balanced"} or not include_research_goal:
        ensure_node(
            {
                "id": "GOAL_PLACEMENT",
                "label": "Placement Goal",
                "group": "career_goal",
                "subtitle": "Interview prep + portfolio alignment",
                "term": None,
                "meta": {},
            }
        )

    if include_research_goal:
        ensure_node(
            {
                "id": "GOAL_RESEARCH",
                "label": "Research Goal",
                "group": "research_goal",
                "subtitle": "Project depth + thesis readiness",
                "term": None,
                "meta": {},
            }
        )

    for track_id in ["TRACK_CSE_GEN", "TRACK_AI"]:
        if any(_ensure_string(node.get("id")) == track_id for node in nodes):
            if any(_ensure_string(node.get("id")) == "GOAL_PLACEMENT" for node in nodes):
                edges.append(
                    {
                        "from": track_id,
                        "to": "GOAL_PLACEMENT",
                        "label": "Placement Path",
                        "kind": "next_step",
                    }
                )
            if any(_ensure_string(node.get("id")) == "GOAL_RESEARCH" for node in nodes):
                edges.append(
                    {
                        "from": track_id,
                        "to": "GOAL_RESEARCH",
                        "label": "Research Path",
                        "kind": "next_step",
                    }
                )

    title = "Career & Academic Pathway"
    if compare_tracks:
        title = "CSE General vs AI Specialization Pathway"
    elif program_scope == "CSE_AI":
        title = "AI Specialization Pathway"
    elif program_scope == "CSE_GEN":
        title = "CSE General Pathway"

    summary_parts = [
        "Grounded in Neo4j course and project data."
    ]
    if requested_term:
        summary_parts.append(f"Prioritizing {requested_term.title()} offerings.")
    if _ensure_dict(user_context.get("resume_structured", {})):
        summary_parts.append("Resume signals were used to bias course and project relevance.")

    return {
        "kind": "pathway_graph",
        "title": title,
        "summary": " ".join(summary_parts),
        "nodes": nodes,
        "edges": edges,
        "root_node_id": "Start",
    }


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


def _normalize_company_name_token(value: Any) -> str:
    return re.sub(r"\s+", " ", _ensure_string(value)).strip().lower()


def _text_mentions_phrase(text: str, phrase: str) -> bool:
    normalized_text = _normalize_company_name_token(text)
    normalized_phrase = _normalize_company_name_token(phrase)

    if not normalized_text or not normalized_phrase:
        return False

    return re.search(
        rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)",
        normalized_text,
    ) is not None


def _contains_company_recommendation_trigger(text: str) -> bool:
    normalized_text = _normalize_company_name_token(text)

    trigger_patterns = [
        r"\bcompanies like\b",
        r"\bcompanies such as\b",
        r"\bapply to companies like\b",
        r"\bconsider applying for roles at companies like\b",
        r"\btarget companies like\b",
        r"\broles at companies like\b",
        r"\bthe following companies\b",
        r"\bcompanies to explore\b",
        r"\bconsider exploring the following companies\b",
        r"\bcompany recommendations\b",
        r"\bcompany fit\b",
        r"\bplacement roles to explore\b",
        r"\broles to explore\b",
    ]

    return any(re.search(pattern, normalized_text) for pattern in trigger_patterns)


def _contains_academic_recommendation_trigger(text: str) -> bool:
    normalized_text = _clean_text_response(text).lower()
    if not normalized_text:
        return False

    trigger_patterns = [
        r"\bfirst year\b",
        r"\bsecond year\b",
        r"\bthird year\b",
        r"\bfourth year\b",
        r"\bsemester\s+[1-4]\b",
        r"\b[1-4](st|nd|rd|th)\s+semester\b",
        r"\bfirst semester\b",
        r"\bsecond semester\b",
        r"\bthird semester\b",
        r"\bfourth semester\b",
        r"\bfocus on taking courses\b",
        r"\byou should take courses\b",
        r"\btake courses like\b",
        r"\bcourses such as\b",
        r"\bcourses like\b",
        r"\blinear algebra\b",
        r"\bprobability theory\b",
        r"\bprobability\b",
        r"\balgorithms\b",
        r"\bprerequisite\b",
        r"\bcredit(s)?\b",
    ]

    return any(re.search(pattern, normalized_text) for pattern in trigger_patterns)


def _contains_unsupported_academic_advice(
    text: str,
    query_context: Dict[str, Any],
    academic_analysis: Dict[str, Any],
) -> bool:
    if not _clean_text_response(text):
        return False

    if _ensure_string(query_context.get("intent")) != "career_query":
        return False

    if query_context.get("requires_academic_analysis", False):
        return False

    if any(
        [
            _ensure_string(academic_analysis.get("academic_summary")),
            bool(_ensure_list(academic_analysis.get("eligible_next_courses", []))),
            bool(_ensure_list(academic_analysis.get("academic_strengths", []))),
            bool(_ensure_list(academic_analysis.get("academic_gaps", []))),
        ]
    ):
        return False

    return _contains_academic_recommendation_trigger(text)


def _extract_known_company_names(
    institutional_context: Dict[str, Any],
) -> List[str]:
    names: List[str] = []

    for row in _ensure_list(institutional_context.get("superset_company_subset", [])):
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(
            row_dict.get("company_name") or row_dict.get("company")
        )
        if company_name and company_name not in names:
            names.append(company_name)

    for row in _ensure_list(institutional_context.get("placement_records_subset", [])):
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(
            row_dict.get("company_name") or row_dict.get("company")
        )
        if company_name and company_name not in names:
            names.append(company_name)

    return names


def _extract_supported_company_names(
    profile_career_analysis: Dict[str, Any],
    retrieved_context: Dict[str, Any],
    institutional_context: Dict[str, Any],
) -> List[str]:
    del profile_career_analysis
    del institutional_context

    names: List[str] = []

    for row in _ensure_list(retrieved_context.get("graph_company_matches", [])):
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(row_dict.get("company_name"))
        if company_name and company_name not in names:
            names.append(company_name)

    return names


def _mentions_unsupported_company_names(
    text: str,
    supported_company_names: List[str],
    known_company_names: List[str],
) -> bool:
    cleaned_text = _clean_text_response(text)
    if not cleaned_text:
        return False

    if _looks_like_placeholder_entity(cleaned_text):
        return True

    supported_normalized = {
        _normalize_company_name_token(name) for name in supported_company_names if name
    }

    mentioned_known_names = [
        company_name
        for company_name in known_company_names
        if _text_mentions_phrase(cleaned_text, company_name)
    ]

    for company_name in mentioned_known_names:
        if _normalize_company_name_token(company_name) not in supported_normalized:
            return True

    if not supported_normalized and _contains_company_recommendation_trigger(cleaned_text):
        return True

    return False



def _should_force_deterministic_career_answer(
    query_context: Dict[str, Any],
    supported_company_names: List[str],
) -> bool:
    intent = _ensure_string(query_context.get("intent", "general_query"))
    return intent == "career_query" and not supported_company_names


EVIDENCE_STRENGTH_RANK = {
    "weak": 0,
    "moderate": 1,
    "strong": 2,
}

ROLE_TARGET_KEYWORDS = [
    "engineer",
    "scientist",
    "researcher",
    "developer",
    "analyst",
    "architect",
    "consultant",
    "specialist",
]


def _extract_evidence_backed_company_names(
    institutional_context: Dict[str, Any],
) -> List[str]:
    names: List[str] = []

    for row in _ensure_list(institutional_context.get("graph_company_matches", [])):
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(row_dict.get("company_name"))
        if company_name and company_name not in names:
            names.append(company_name)

    for row in _ensure_list(institutional_context.get("placement_records_subset", [])):
        row_dict = _ensure_dict(row)
        company_name = _ensure_string(row_dict.get("company_name"))
        if company_name and company_name not in names:
            names.append(company_name)

    return names


def _looks_like_placeholder_entity(value: Any) -> bool:
    text = _ensure_string(value).lower()
    if not text:
        return False

    placeholder_patterns = [
        r"\btech company\s+[a-z]\b",
        r"\bresearch institute\s+[a-z]\b",
        r"\bcompany\s+[a-z]\b",
        r"\binstitute\s+[a-z]\b",
        r"\borganization\s+[a-z]\b",
        r"\bstartup\s+[a-z]\b",
        r"\blab\s+[a-z]\b",
        r"\buniversity\s+[a-z]\b",
        r"\bexample\b",
        r"\bplaceholder\b",
    ]

    return any(re.search(pattern, text) for pattern in placeholder_patterns)


def _is_generic_role_target_label(value: Any) -> bool:
    text = _ensure_string(value)
    lower = text.lower()

    if not text:
        return False

    if re.search(r"\s+(at|in)\s+", lower):
        return False

    return any(keyword in lower for keyword in ROLE_TARGET_KEYWORDS)


def _sanitize_role_targets_for_evidence(
    items: Any,
    supported_company_names: List[str],
) -> List[str]:
    sanitized: List[str] = []
    supported_company_name_tokens = {
        _normalize_company_name_token(name) for name in supported_company_names if name
    }

    for item in _ensure_list(items):
        label = _ensure_string(_format_role_or_company_target(item))
        if not label:
            continue

        role_part = label
        company_part = ""
        if re.search(r"\s+(?:at|in)\s+", label, flags=re.IGNORECASE):
            split_parts = re.split(
                r"\s+(?:at|in)\s+",
                label,
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            role_part = _ensure_string(split_parts[0])
            company_part = _ensure_string(split_parts[1]) if len(split_parts) > 1 else ""

        if _looks_like_placeholder_entity(label) or (
            company_part
            and _normalize_company_name_token(company_part)
            not in supported_company_name_tokens
        ):
            if _is_generic_role_target_label(role_part) and role_part not in sanitized:
                sanitized.append(role_part)
            continue

        if not supported_company_name_tokens:
            if _is_generic_role_target_label(role_part) and role_part not in sanitized:
                sanitized.append(role_part)
            continue

        if label not in sanitized:
            sanitized.append(label)

    return sanitized


def _sanitize_fit_rationale(
    values: Any,
    has_resume_like_evidence: bool,
) -> List[str]:
    sanitized: List[str] = []

    for item in _normalize_string_list(values):
        lower = item.lower()

        if _looks_like_placeholder_entity(item):
            continue

        if not has_resume_like_evidence and any(
            token in lower
            for token in [
                "internship",
                "hackathon",
                "work experience",
                "industry experience",
            ]
        ):
            continue

        if item not in sanitized:
            sanitized.append(item)

    return sanitized


def _parse_structured_signal(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value

    text = _ensure_string(value)
    if not text or not text.startswith("{") or not text.endswith("}"):
        return {}

    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return {}

    return parsed if isinstance(parsed, dict) else {}


def _coerce_signal_text(value: Any) -> str:
    parsed = _parse_structured_signal(value)
    if parsed:
        company = _ensure_string(parsed.get("company"))
        role = _ensure_string(parsed.get("role"))
        experience = _ensure_string(parsed.get("experience"))
        context = _ensure_string(parsed.get("context"))

        parts: List[str] = []
        if role and company:
            parts.append(f"{role} at {company}")
        elif role:
            parts.append(role)
        elif company:
            parts.append(company)

        if experience:
            parts.append(f"for {experience}")

        summary = " ".join(parts).strip()
        if context and summary:
            return f"{summary}: {context}"
        if context:
            return context
        return summary

    return _ensure_string(value)


def _normalize_signal_text_list(values: Any) -> List[str]:
    normalized: List[str] = []

    for item in _ensure_list(values):
        text = _coerce_signal_text(item)
        if not text or _looks_like_placeholder_entity(text):
            continue
        if text not in normalized:
            normalized.append(text)

    return normalized


def _normalize_action_note_list(values: Any) -> List[str]:
    normalized: List[str] = []

    for item in _ensure_list(values):
        parsed = _parse_structured_signal(item)
        if parsed:
            context = _ensure_string(parsed.get("context"))
            role = _ensure_string(parsed.get("role"))
            company = _ensure_string(parsed.get("company"))

            if context:
                note = f"Highlight {context.lower()} in your resume and interviews."
            elif role and company:
                note = f"Highlight your {role.lower()} experience at {company} in your resume and interviews."
            elif role:
                note = f"Highlight your {role.lower()} experience in your resume and interviews."
            else:
                note = ""
        else:
            note = _ensure_string(item)

        if not note or _looks_like_placeholder_entity(note):
            continue
        if note not in normalized:
            normalized.append(note)

    return normalized


def _filter_placeholder_strings(values: Any) -> List[str]:
    filtered: List[str] = []

    for item in _normalize_string_list(values):
        if _parse_structured_signal(item):
            continue
        if _looks_like_placeholder_entity(item):
            continue
        if item not in filtered:
            filtered.append(item)

    return filtered


def _filter_placeholder_project_matches(values: Any) -> List[Any]:
    filtered: List[Any] = []

    for item in _ensure_list(values):
        formatted = _format_project_direction(item)
        if _looks_like_placeholder_entity(formatted):
            continue
        filtered.append(item)

    return filtered


def _cap_evidence_strength(
    requested_strength: str,
    max_supported_strength: str,
) -> str:
    requested = _ensure_string(requested_strength).lower()
    max_supported = _ensure_string(max_supported_strength).lower()

    if max_supported not in EVIDENCE_STRENGTH_RANK:
        return requested or "weak"

    if requested not in EVIDENCE_STRENGTH_RANK:
        return max_supported

    if EVIDENCE_STRENGTH_RANK[requested] > EVIDENCE_STRENGTH_RANK[max_supported]:
        return max_supported

    return requested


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


def _is_query_only_career_run(
    query_context: Dict[str, Any],
    user_context: Dict[str, Any],
    institutional_context: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
) -> bool:
    if _ensure_string(query_context.get("intent")) != "career_query":
        return False

    has_resume_like_evidence = any(
        [
            bool(_ensure_dict(user_context.get("resume_structured", {}))),
            bool(_ensure_dict(institutional_context.get("student_resume_record", {}))),
        ]
    )
    if has_resume_like_evidence:
        return False

    graph_profile_context = _ensure_dict(
        institutional_context.get("graph_profile_context", {})
    )
    has_graph_profile_evidence = bool(
        _normalize_string_list(graph_profile_context.get("skills", []))
        or _ensure_list(graph_profile_context.get("courses", []))
        or _ensure_list(graph_profile_context.get("placed_companies", []))
    )

    has_graph_match_evidence = any(
        [
            bool(_ensure_list(institutional_context.get("graph_company_matches", []))),
            bool(_ensure_list(institutional_context.get("graph_project_matches", []))),
        ]
    )

    has_profile_specific_outputs = any(
        [
            bool(
                _normalize_string_list(
                    profile_career_analysis.get("identified_skills", [])
                )
            ),
            bool(
                _normalize_string_list(
                    profile_career_analysis.get("work_experience_signals", [])
                )
            ),
            bool(
                _normalize_string_list(
                    profile_career_analysis.get("project_signals", [])
                )
            ),
            bool(
                _ensure_list(
                    profile_career_analysis.get("eligible_roles_or_companies", [])
                )
            ),
            bool(
                _ensure_list(
                    profile_career_analysis.get("project_or_research_matches", [])
                )
            ),
        ]
    )

    return not has_graph_profile_evidence and not has_graph_match_evidence and not has_profile_specific_outputs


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
    analysis["work_experience_signals"] = _normalize_signal_text_list(
        parsed.get("work_experience_signals", analysis.get("work_experience_signals", []))
    )
    analysis["project_signals"] = _normalize_signal_text_list(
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
    analysis["placement_alignment_notes"] = _normalize_action_note_list(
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
    has_resume_like_evidence = any(
        [
            bool(_ensure_dict(user_context.get("resume_structured", {}))),
            bool(_ensure_dict(institutional_context.get("student_resume_record", {}))),
        ]
    )
    is_query_only_career_run = _is_query_only_career_run(
        query_context=query_context,
        user_context=user_context,
        institutional_context=institutional_context,
        profile_career_analysis=analysis,
    )

    graph_profile_skills = _extract_graph_profile_skills(institutional_context)
    graph_role_targets = _build_role_targets_from_graph_matches(institutional_context)
    graph_project_directions = _build_project_directions_from_graph_matches(
        institutional_context
    )
    supported_company_names = _extract_evidence_backed_company_names(
        institutional_context
    )
    inferred_interests = _infer_query_interests(query_context, user_query)
    primary_direction = _infer_primary_direction(
        query_context=query_context,
        user_query=user_query,
        career_preference=career_preference,
    )

    analysis["placement_alignment_notes"] = _filter_placeholder_strings(
        analysis.get("placement_alignment_notes", [])
    )
    analysis["research_alignment_notes"] = _filter_placeholder_strings(
        analysis.get("research_alignment_notes", [])
    )
    analysis["project_or_research_matches"] = _filter_placeholder_project_matches(
        analysis.get("project_or_research_matches", [])
    )

    if not analysis["identified_skills"] and graph_profile_skills:
        analysis["identified_skills"] = graph_profile_skills[:8]

    if not analysis["identified_interests"]:
        analysis["identified_interests"] = inferred_interests

    if not has_resume_like_evidence:
        analysis["work_experience_signals"] = []
        analysis["project_signals"] = []

    if not analysis["eligible_roles_or_companies"] and graph_role_targets:
        analysis["eligible_roles_or_companies"] = graph_role_targets[:3]

    analysis["eligible_roles_or_companies"] = _sanitize_role_targets_for_evidence(
        analysis.get("eligible_roles_or_companies", []),
        supported_company_names=supported_company_names,
    )

    if not analysis["project_or_research_matches"] and graph_project_directions:
        analysis["project_or_research_matches"] = graph_project_directions[:3]

    if not analysis["career_fit_summary"]["primary_direction"]:
        analysis["career_fit_summary"]["primary_direction"] = primary_direction

    if not analysis["career_fit_summary"]["placement_readiness"]:
        analysis["career_fit_summary"]["placement_readiness"] = (
            "developing" if has_profile_evidence else "unclear"
        )

    analysis["career_fit_summary"]["fit_rationale"] = _sanitize_fit_rationale(
        analysis["career_fit_summary"].get("fit_rationale", []),
        has_resume_like_evidence=has_resume_like_evidence,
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

    max_supported_evidence_strength = "weak"
    if is_query_only_career_run:
        max_supported_evidence_strength = "weak"
    elif has_resume_like_evidence and (
        analysis["identified_skills"]
        or analysis["work_experience_signals"]
        or analysis["project_signals"]
    ):
        max_supported_evidence_strength = "strong"
    elif (
        graph_profile_skills
        or graph_role_targets
        or graph_project_directions
    ):
        max_supported_evidence_strength = "moderate"

    analysis["career_fit_summary"]["evidence_strength"] = _cap_evidence_strength(
        analysis["career_fit_summary"].get("evidence_strength", ""),
        max_supported_evidence_strength,
    )

    if not analysis["career_fit_summary"]["evidence_strength"]:
        analysis["career_fit_summary"]["evidence_strength"] = (
            max_supported_evidence_strength
        )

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
        analysis["eligible_roles_or_companies"] = []
        if not analysis["profile_summary"]:
            analysis["profile_summary"] = (
                "Structured resume/profile evidence is limited in this run, so the "
                "career guidance should be treated as directional rather than highly personalized."
            )
    else:
        if (
            not analysis["profile_summary"]
            or _looks_like_placeholder_entity(analysis["profile_summary"])
        ):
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


def _align_pathway_analysis_with_profile_evidence(
    pathway_analysis: Dict[str, Any],
    profile_career_analysis: Dict[str, Any],
    query_context: Dict[str, Any],
) -> Dict[str, Any]:
    analysis = _ensure_dict(pathway_analysis)
    candidate_pathways = _ensure_list(analysis.get("candidate_pathways", []))
    if not candidate_pathways:
        return analysis

    if _ensure_string(query_context.get("intent")) != "career_query":
        return analysis

    evidence_strength = _ensure_string(
        _ensure_dict(profile_career_analysis.get("career_fit_summary", {})).get(
            "evidence_strength"
        )
    ).lower()
    if evidence_strength not in {"weak", "moderate", "strong"}:
        return analysis

    normalized_candidates: List[Dict[str, Any]] = []
    for candidate in candidate_pathways:
        candidate_dict = _ensure_dict(candidate)
        updated_candidate = dict(candidate_dict)

        if evidence_strength == "weak":
            updated_candidate["confidence_band"] = "low_to_moderate"
            updated_candidate["suitability_score"] = min(
                float(candidate_dict.get("suitability_score", 0.58) or 0.58),
                0.58,
            )
        elif evidence_strength == "moderate":
            updated_candidate["confidence_band"] = "moderate"
            updated_candidate["suitability_score"] = min(
                max(float(candidate_dict.get("suitability_score", 0.72) or 0.72), 0.59),
                0.72,
            )
        elif evidence_strength == "strong":
            updated_candidate["confidence_band"] = "strong"
            updated_candidate["suitability_score"] = max(
                float(candidate_dict.get("suitability_score", 0.8) or 0.8),
                0.73,
            )

        normalized_candidates.append(updated_candidate)

    return {
        **analysis,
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
    evidence_strength = _ensure_string(
        _ensure_dict(profile_career_analysis.get("career_fit_summary", {})).get(
            "evidence_strength"
        )
    ).lower()
    if evidence_strength not in {"weak", "moderate", "strong"}:
        evidence_strength = "moderate" if has_profile_evidence else "weak"

    if evidence_strength == "weak":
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

    if evidence_strength == "weak":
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

    confidence_band_by_evidence = {
        "weak": "low_to_moderate",
        "moderate": "moderate",
        "strong": "strong",
    }
    suitability_by_evidence = {
        "weak": 0.58,
        "moderate": 0.68,
        "strong": 0.78,
    }
    risk_by_evidence = {
        "weak": "Without stronger profile evidence, this should be treated as directional guidance.",
        "moderate": "You still need stronger project evidence and interview preparation to convert alignment into offers.",
        "strong": "Sustain project depth and interview preparation so profile strength translates into offer conversion.",
    }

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
        or [risk_by_evidence[evidence_strength]],
        why_this_matches_user=(
            profile_career_analysis.get("profile_summary")
            or f"This matches your stated goal of building toward {primary_direction.lower()}."
        ),
        confidence_band=confidence_band_by_evidence[evidence_strength],
        suitability_score=suitability_by_evidence[evidence_strength],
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


def pathway_planner_node(state: AdvisorState) -> AdvisorState:
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    academic_analysis = _ensure_dict(state.get("academic_analysis", {}))
    profile_career_analysis = _ensure_dict(state.get("profile_career_analysis", {}))
    user_query = _ensure_string(state.get("message", ""))
    career_preference = _ensure_string(
        state.get("career_preference", "Placement")
    ) or "Placement"

    program_scope = _ensure_string(query_context.get("program_scope", "UNKNOWN")) or "UNKNOWN"
    target_mode = _infer_pathway_target_mode(query_context, career_preference)

    pathway_context = neo4j_service.get_pathway_planner_context(
        program_scope=program_scope,
        target_mode=target_mode,
    )

    llm_output = ""
    repair_output = ""
    validation_error = ""
    fallback_used = False
    planner_strategy = "deterministic"

    deterministic_graph = _build_deterministic_pathway_graph(
        user_query=user_query,
        career_preference=career_preference,
        query_context=query_context,
        user_context=user_context,
        academic_analysis=academic_analysis,
        profile_career_analysis=profile_career_analysis,
        pathway_context=pathway_context,
    )

    try:
        pathway_graph = _validate_pathway_graph_payload(deterministic_graph)
    except Exception as exc:
        planner_strategy = "llm"
        validation_error = f"deterministic_graph_invalid: {exc}"
        pathway_graph = {}

    if pathway_graph:
        retrieved_context = {
            **state.get("retrieved_context", {}),
            "pathway_planner_context": pathway_context,
        }
        return {
            **state,
            "pathway_graph": pathway_graph,
            "retrieved_context": retrieved_context,
            "reasoning": {
                **state.get("reasoning", {}),
                "pathway_planner_completed": True,
                "pathway_planner_strategy": planner_strategy,
                "pathway_planner_validation_error": validation_error,
                "pathway_planner_fallback_used": fallback_used,
            },
        }

    prompt = build_pathway_planner_prompt(
        user_query=user_query,
        query_context=query_context,
        pathway_context=pathway_context,
    )

    llm_output = call_llm(
        prompt,
        system_prompt=(
            "You are a precise IIIT-Delhi pathway planner. Return only valid JSON."
        ),
    )

    parsed = extract_json(llm_output)
    pathway_graph = {}

    try:
        pathway_graph = _validate_pathway_graph_payload(parsed)
    except Exception as exc:
        validation_error = (
            f"{validation_error} | llm_invalid: {exc}".strip(" |")
        )
        repair_prompt = _build_pathway_graph_repair_prompt(
            user_query=user_query,
            query_context=query_context,
            pathway_context=pathway_context,
            raw_output=llm_output,
            validation_error=validation_error,
        )
        repair_output = call_llm(
            repair_prompt,
            system_prompt=(
                "You repair malformed JSON for IIIT-Delhi pathway graphs. "
                "Return only valid JSON."
            ),
        )
        repaired_payload = extract_json(repair_output)

        try:
            pathway_graph = _validate_pathway_graph_payload(repaired_payload)
        except Exception as repair_exc:
            validation_error = f"{validation_error} | repair_failed: {repair_exc}"
            fallback_used = True
            pathway_graph = _validate_pathway_graph_payload(
                _build_fallback_pathway_graph(
                    query_context=query_context,
                    career_preference=career_preference,
                )
            )

    retrieved_context = {
        **state.get("retrieved_context", {}),
        "pathway_planner_context": pathway_context,
    }

    return {
        **state,
        "pathway_graph": pathway_graph,
        "retrieved_context": retrieved_context,
        "reasoning": {
            **state.get("reasoning", {}),
            "pathway_planner_completed": True,
            "pathway_planner_strategy": planner_strategy,
            "pathway_planner_raw_output": llm_output,
            "pathway_planner_repair_output": repair_output,
            "pathway_planner_validation_error": validation_error,
            "pathway_planner_fallback_used": fallback_used,
        },
    }


def final_advisor_synthesizer_node(state: AdvisorState) -> AdvisorState:
    query_context = _ensure_dict(state.get("query_context", {}))
    user_context = _ensure_dict(state.get("user_context", {}))
    institutional_context = _ensure_dict(state.get("institutional_context", {}))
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

    supported_company_names = _extract_supported_company_names(
        profile_career_analysis=profile_career_analysis,
        retrieved_context=enriched_retrieved_context,
        institutional_context=institutional_context,
    )
    known_company_names = _extract_known_company_names(institutional_context)
    force_deterministic_career_answer = _should_force_deterministic_career_answer(
        query_context=query_context,
        supported_company_names=supported_company_names,
    )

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
    pathway_analysis = _align_pathway_analysis_with_profile_evidence(
        pathway_analysis=pathway_analysis,
        profile_career_analysis=profile_career_analysis,
        query_context=query_context,
    )
    final_response_context = _normalize_final_response_context(parsed)

    raw_direct_answer = _clean_text_response(
        final_response_context.get("direct_answer", "")
    )
    raw_final_answer = _clean_text_response(parsed.get("final_answer", ""))

    meta_output_rejected = False
    unsupported_company_output_rejected = False
    unsupported_academic_output_rejected = False
    fallback_raw_output = ""
    fallback_used = False
    deterministic_used = False
    forced_deterministic_due_to_missing_company_support = False
    final_answer_source = "llm_json"

    direct_answer = ""
    final_answer = ""

    if force_deterministic_career_answer:
        forced_deterministic_due_to_missing_company_support = True
    else:
        if raw_direct_answer and _is_useful_student_facing_answer(raw_direct_answer):
            if _mentions_unsupported_company_names(
                raw_direct_answer,
                supported_company_names=supported_company_names,
                known_company_names=known_company_names,
            ):
                unsupported_company_output_rejected = True
            elif _contains_unsupported_academic_advice(
                raw_direct_answer,
                query_context=query_context,
                academic_analysis=academic_analysis,
            ):
                unsupported_academic_output_rejected = True
            else:
                direct_answer = raw_direct_answer
        elif raw_direct_answer:
            meta_output_rejected = True

        if raw_final_answer and _is_useful_student_facing_answer(raw_final_answer):
            if _mentions_unsupported_company_names(
                raw_final_answer,
                supported_company_names=supported_company_names,
                known_company_names=known_company_names,
            ):
                unsupported_company_output_rejected = True
            elif _contains_unsupported_academic_advice(
                raw_final_answer,
                query_context=query_context,
                academic_analysis=academic_analysis,
            ):
                unsupported_academic_output_rejected = True
            else:
                final_answer = raw_final_answer
        elif raw_final_answer:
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
                if _mentions_unsupported_company_names(
                    fallback_text,
                    supported_company_names=supported_company_names,
                    known_company_names=known_company_names,
                ):
                    unsupported_company_output_rejected = True
                elif _contains_unsupported_academic_advice(
                    fallback_text,
                    query_context=query_context,
                    academic_analysis=academic_analysis,
                ):
                    unsupported_academic_output_rejected = True
                else:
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
        pathway_analysis = _align_pathway_analysis_with_profile_evidence(
            pathway_analysis=pathway_analysis,
            profile_career_analysis=profile_career_analysis,
            query_context=query_context,
        )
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
            "final_advisor_unsupported_company_output_rejected": unsupported_company_output_rejected,
            "final_advisor_unsupported_academic_output_rejected": unsupported_academic_output_rejected,
            "final_advisor_forced_deterministic_due_to_missing_company_support": forced_deterministic_due_to_missing_company_support,
            "final_advisor_deterministic_synthesis_used": deterministic_used,
            "final_advisor_final_answer_source": final_answer_source,
        },
    }
