"""Graph nodes for the deterministic advisor tools and answer verification."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.core.config import DEFAULT_PROGRAM_SCOPE, SPECIALIZATIONS
from app.graph.state import AdvisorState
from app.services import advisor_tools
from app.services.data_normalizer import has_word
from app.services.skill_normalizer import extract_skills

logger = logging.getLogger(__name__)

AREA_TERMS = [
    "nlp", "natural language", "vision", "computer vision", "security", "privacy", "systems", "distributed",
    "networks", "machine learning", "deep learning", "reinforcement", "robotics", "data science", "data mining",
    "databases", "theory", "algorithms", "optimization", "hci", "graphics", "blockchain", "cloud", "compilers",
    "information retrieval", "speech", "biometrics", "llm", "generative", "agents", "federated", "quantum",
]
_SPECIALIZATION_ALIASES = {
    "CSE_AI": ["cse_ai", "ai specialization", "ai specialisation", "artificial intelligence", "cse (ai)", "ai"],
    "CSE_GEN": ["cse_gen", "general", "cse general", "cse (gen)", "gen"],
    "MTECH_RESEARCH_CSE": ["research", "mtech_research_cse", "m.tech research"],
}


def scope_from_specialization(specialization: str | None) -> str | None:
    """Map a UI/API specialization value ("CSE_AI", "AI Specialization", "General", ...) to a scope."""
    value = str(specialization or "").strip()
    if value.upper() in SPECIALIZATIONS:
        return value.upper()
    lowered = value.lower().replace("_", " ")
    for scope, aliases in _SPECIALIZATION_ALIASES.items():
        if any(lowered == alias.replace("_", " ") or has_word(lowered, alias.replace("_", " ")) for alias in aliases):
            return scope
    return None


_QUERY_TRACK_PHRASES = {
    "CSE_GEN": ("cse general", "m.tech cse general", "mtech cse general", "general track", "general regulation",
                "general specialization", "general specialisation"),
    "CSE_AI": ("ai specialization", "ai specialisation", "cse ai", "m.tech cse ai", "mtech cse ai", "ai track",
               "cs & ai", "cse (ai)"),
}


def scope_mentioned_in_query(text: str | None) -> str | None:
    """A track the question itself is about ("what are the AI specialization rules?")."""
    lowered = str(text or "").lower()
    found = [scope for scope, phrases in _QUERY_TRACK_PHRASES.items() if any(p in lowered for p in phrases)]
    return found[0] if len(found) == 1 else None


def resolve_program_scope(state: AdvisorState) -> str:
    """Track to advise for: track named in the question > UI choice > planner > transcript > default."""
    mentioned = scope_mentioned_in_query(state.get("message"))
    if mentioned:
        return mentioned
    explicit = scope_from_specialization(state.get("specialization"))
    if explicit:
        return explicit
    planner_scope = str((state.get("query_context") or {}).get("program_scope") or "")
    if planner_scope in SPECIALIZATIONS:
        return planner_scope
    transcript_scope = str((state.get("transcript_meta") or {}).get("program_scope") or "")
    if transcript_scope in SPECIALIZATIONS:
        return transcript_scope
    return DEFAULT_PROGRAM_SCOPE


def _interests(state: AdvisorState, query_text: str) -> list[str]:
    resume = (state.get("user_context") or {}).get("resume_structured") or state.get("resume_structured_data") or {}
    interests = [str(i) for i in resume.get("interests", []) if str(i).strip()] if isinstance(resume, dict) else []
    interests += [str(i) for i in (state.get("student_profile") or {}).get("interests") or []]
    lowered = query_text.lower()
    interests += [term for term in AREA_TERMS if has_word(lowered, term)]
    interests += extract_skills(query_text)
    return list(dict.fromkeys(interests))


def _profile_skills(state: AdvisorState) -> list[str]:
    user_context = state.get("user_context") or {}
    resume = user_context.get("resume_structured") or state.get("resume_structured_data") or {}
    skills: list[str] = []
    if isinstance(resume, dict):
        skills += [str(s) for s in resume.get("skills", []) or []]
        skills += [str(s) for s in resume.get("canonical_skills", []) or []]
        for project in resume.get("projects", []) or []:
            if isinstance(project, dict):
                skills += [str(t) for t in project.get("technologies", []) or []]
                skills.append(str(project.get("description", "")))
    institutional = state.get("institutional_context") or {}
    skills += [str(s) for s in institutional.get("profile_evidence_skills", []) or []]
    return extract_skills(skills)


def _wants(query_context: dict[str, Any], query_text: str, *flags: str, words: tuple[str, ...] = ()) -> bool:
    return any(query_context.get(flag) for flag in flags) or any(has_word(query_text, w) for w in words)


def run_advisor_tools_node(state: AdvisorState) -> dict[str, Any]:
    query_context = dict(state.get("query_context") or {})
    user_context = state.get("user_context") or {}
    query_text = str(query_context.get("normalized_query") or query_context.get("user_query")
                     or state.get("message") or "")
    scope = resolve_program_scope(state)
    query_context["program_scope"] = scope
    completed = user_context.get("transcript_structured") or state.get("transcript_structured_data") or []
    meta = state.get("transcript_meta") or {}
    interests = _interests(state, query_text)
    results: dict[str, Any] = {"program_scope": scope, "program_name": SPECIALIZATIONS.get(scope, scope),
                               "interests_used": interests, "transcript_courses": len(completed)}

    academic = _wants(query_context, query_text, "requires_academic_analysis", "requires_pathway_generation",
                      words=("course", "courses", "semester", "credits", "elective", "electives", "thesis",
                             "capstone", "graduate", "requirement", "requirements"))
    career = _wants(query_context, query_text, "requires_career_analysis",
                    words=("company", "companies", "placement", "placements", "job", "jobs", "role", "roles",
                           "internship", "career"))
    projects = _wants(query_context, query_text, "requires_pathway_generation",
                      words=("project", "projects", "research", "thesis", "capstone", "ip", "professor"))
    comparison = (str(query_context.get("comparison_mode", "")) == "gen_vs_ai"
                  or (has_word(query_text, "general") and has_word(query_text, "ai"))
                  or "switch" in query_text.lower() and "specialization" in query_text.lower())

    try:
        if academic or comparison:
            results["degree_audit"] = advisor_tools.degree_audit(scope, completed)
            profile = state.get("student_profile") or {}
            answers = profile.get("answers") or {}
            results["course_recommendations"] = advisor_tools.recommend_courses(
                scope, completed, term=str(query_context.get("requested_term") or ""), interests=interests,
                offered=profile.get("offered_courses") or None,
                prefer_grade_safe=answers.get("grade_safe_electives") == "yes")
            mentioned = re.findall(r"\b[A-Z]{2,4}\s?\d{3}[A-Z]?\b", query_text.upper())
            if mentioned:
                results["eligibility_checks"] = [advisor_tools.check_eligibility(c, completed) for c in mentioned[:5]]
        if comparison:
            results["track_comparison"] = advisor_tools.compare_tracks(completed)["summary"]
        wants_trajectory = any(has_word(query_text, w) for w in ("trajectory", "trajectories", "career path",
                                                                    "placement chances", "chances"))
        if wants_trajectory or (career and completed):
            from app.services.trajectory import build_trajectory_tree

            profile = state.get("student_profile") or {}
            context = {**profile} if profile else {}
            context.setdefault("track", scope)
            context["track"] = context.get("track") or scope
            context["completed_courses"] = context.get("completed_courses") or completed
            context["cgpa"] = context.get("cgpa") if context.get("cgpa") is not None else meta.get("cgpa")
            context["skills"] = context.get("skills") or _profile_skills(state)
            context["interests"] = list(dict.fromkeys([*(context.get("interests") or []), *interests]))
            results["trajectory"] = build_trajectory_tree(context).model_dump(mode="json")
        wants_plan = has_word(query_text, "plan") and any(
            has_word(query_text, w) for w in ("semester", "semesters", "remaining", "4th", "fourth", "overload"))
        if wants_plan and completed:
            from app.services.semester_planner import plan_to_completion

            profile = state.get("student_profile") or {}
            answers = profile.get("answers") or {}
            results["semester_plan"] = plan_to_completion(
                scope, completed, cgpa=meta.get("cgpa") or profile.get("cgpa"),
                ta_semesters=answers.get("will_ta") == "yes" or has_word(query_text, "ta"),
                interests=interests, prefer_grade_safe=answers.get("grade_safe_electives") == "yes",
                offered={profile["offered_term"]: profile["offered_courses"]} if profile.get("offered_term") else None,
                custom_rules=profile.get("rules"))
        if career:
            resume = user_context.get("resume_structured") or {}
            results["company_matches"] = advisor_tools.match_companies(
                _profile_skills(state), mtech_cgpa=meta.get("cgpa"),
                tenth_marks=(resume.get("10th") or {}).get("marks") if isinstance(resume, dict) else None,
                twelfth_marks=(resume.get("12th") or {}).get("marks") if isinstance(resume, dict) else None,
                interests=interests)
        if projects or career:
            results["project_matches"] = advisor_tools.match_projects(_profile_skills(state), completed,
                                                                      interests=interests)
            results["faculty_matches"] = advisor_tools.match_faculty(_profile_skills(state), interests)
    except Exception as error:  # tools must never take the advisor down
        logger.exception("Advisor tools failed")
        results["error"] = str(error)

    institutional = dict(state.get("institutional_context") or {})
    institutional["advisor_tools"] = results
    institutional["course_catalog_subset"] = _trim_catalog(institutional.get("course_catalog_subset", []), results,
                                                           completed)
    return {"tool_results": results, "query_context": query_context, "institutional_context": institutional}


def _trim_catalog(catalog: list[dict[str, Any]], results: dict[str, Any], completed: list[dict[str, Any]],
                  limit: int = 30) -> list[dict[str, Any]]:
    """Keep only catalogue rows the tools point at, so prompts stay small."""
    wanted: set[str] = {str(r.get("course_code", "")).upper() for r in completed if isinstance(r, dict)}
    for rec in (results.get("course_recommendations") or {}).get("recommendations", []):
        wanted.add(rec["course_code"])
    for bucket in (results.get("degree_audit") or {}).get("buckets", []):
        wanted.update(bucket.get("eligible_course_codes", [])[:4])
    trimmed = [row for row in catalog if str(row.get("course_code", "")).upper() in wanted]
    return (trimmed or catalog)[:limit]


# --------------------------------------------------------------------------- #
# Grounding verification
# --------------------------------------------------------------------------- #
_COURSE_IN_TEXT_RE = re.compile(r"\b([A-Z]{2,4})\s?-?(\d{3}[A-Z]?)\b")


MAX_SYNTHESIS_ATTEMPTS = 2


def verify_answer_node(state: AdvisorState) -> dict[str, Any]:
    """Check that course codes in the answer exist; flag invented ones and ask for one rewrite.

    After the last attempt an unverifiable answer is returned with an explicit
    caution instead of silently presenting invented course codes.
    """
    answer = str(state.get("final_answer") or "")
    previous = state.get("verification") or {}
    attempts = int(previous.get("attempts", 0)) + 1

    known_codes = set(advisor_tools.course_catalog())
    transcript = (state.get("user_context") or {}).get("transcript_structured") or []
    known_codes |= {str(r.get("course_code", "")).upper() for r in transcript if isinstance(r, dict)}
    # A code the student typed is not invented by the model (e.g. "is CSE999 real?").
    asked_about = {f"{p}{n}" for p, n in _COURSE_IN_TEXT_RE.findall(str(state.get("message") or "").upper())}
    mentioned = {f"{p}{n}" for p, n in _COURSE_IN_TEXT_RE.findall(answer)}
    unknown_codes = sorted(code for code in mentioned if code not in known_codes and code not in asked_about)

    issues = []
    if unknown_codes:
        issues.append(f"Course codes not in the IIITD course directory: {', '.join(unknown_codes)}.")
    if not answer.strip():
        issues.append("The answer is empty.")

    verification = {
        "attempts": attempts,
        "checked_course_codes": sorted(mentioned),
        "unknown_course_codes": unknown_codes,
        "issues": issues,
        "passed": not issues,
        "feedback": " ".join(issues) + (" Remove or correct them; only use codes from the evidence."
                                        if unknown_codes else ""),
    }
    update: dict[str, Any] = {"verification": verification}
    if unknown_codes and attempts >= MAX_SYNTHESIS_ATTEMPTS:
        update["final_answer"] = (
            f"{answer}\n\n_Note: I could not verify {', '.join(unknown_codes)} in the IIITD course directory. "
            "Please confirm these with the academic office before registering._"
        )
    return update


def should_retry_synthesis(state: AdvisorState) -> str:
    verification = state.get("verification") or {}
    if not verification.get("passed", True) and int(verification.get("attempts", 0)) < MAX_SYNTHESIS_ATTEMPTS:
        return "final_advisor_synthesizer"
    return "end"
