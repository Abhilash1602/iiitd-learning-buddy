"""Build the career-trajectory decision tree for one student.

    You (CGPA x)
    ├── Sem-2 CGPA >= 7.5    historical placement rate, interval, sample band
    │   ├── AI/ML placement  role share x placement rate (when the data supports it) + personal fit
    │   │   ├── Winter courses  ranked for AI interests
    │   │   ├── Skill gaps      from AI-role postings
    │   │   └── Labs/projects   matching faculty projects
    │   ├── SDE placement    ...
    │   └── Research/thesis  labs and projects (no placement statistic)
    └── Sem-2 CGPA < 7.5     ... with grade-friendly courses to lift the CGPA

Statistics come only from the k-anonymous knowledge pack (trajectory_stats.json). The student's
own fit (skills, courses, answers) is shown beside them in `personal_fit` and is never folded
into the historical rate.
"""

from __future__ import annotations

import re
from typing import Any

from app.graph.schemas.trajectory import TrajectoryNode, TrajectoryTree
from app.services import advisor_tools, knowledge_pack

SPLIT_CGPA = 7.5
GOAL_INTERESTS = {
    "ai": ["machine learning", "deep learning", "artificial intelligence", "natural language", "vision", "data"],
    "sde": ["systems", "distributed", "database", "network", "software", "cloud", "security", "algorithms"],
}
AI_ROLE_RE = re.compile(r"\b(ai|ml|machine learning|data scien\w*|deep learning|nlp|vision|analytics?)\b", re.I)
SDE_ROLE_RE = re.compile(r"\b(sde|software|developer|full ?stack|backend|engineer)\b", re.I)


def load_stats() -> dict[str, Any]:
    try:
        return knowledge_pack.read_json("trajectory_stats.json")
    except (FileNotFoundError, ValueError):
        return {}


def _band_for(cgpa: float, bands: list[dict[str, Any]]) -> dict[str, Any] | None:
    for band in bands:
        if band["min_cgpa"] <= cgpa < band["max_cgpa"] or (cgpa >= 10 and band["max_cgpa"] >= 10):
            return band
    return None


def _quality(band: dict[str, Any] | None) -> str:
    if not band or band.get("rate") is None:
        return "insufficient"
    return "ok" if band.get("n_band") in ("10-24", "25+") else "low"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value * 100)}%"


def _course_leaf(node_id: str, title: str, recs: dict[str, Any]) -> TrajectoryNode:
    items = recs.get("recommendations", [])[:5]
    return TrajectoryNode(
        id=node_id, label=title, kind="courses",
        evidence=[f"{r['course_code']} {r['course_name']}" + (
            f" ({int(r['past_share_a_range'] * 100)}% A-range)" if r.get("past_share_a_range") else "")
            for r in items],
        personal_fit={"courses": [{k: r.get(k) for k in ("course_code", "course_name", "credits", "reasons",
                                                         "eligibility", "past_share_a_range")} for r in items],
                      "term": recs.get("term_filter")},
    )


def _role_matches(company_matches: dict[str, Any], role_re: re.Pattern) -> list[dict[str, Any]]:
    return [m for m in company_matches.get("matches", []) if role_re.search(str(m.get("role") or ""))][:4]


def _goal_node(node_id: str, goal: str, scenario_band: dict[str, Any] | None, context: dict[str, Any],
               company_matches: dict[str, Any], project_matches: dict[str, Any], low_cgpa: bool) -> TrajectoryNode:
    completed = context["completed_courses"]
    scope = context["track"] or "CSE_GEN"
    interests = list(dict.fromkeys([*(context.get("interests") or []), *GOAL_INTERESTS.get(goal, [])]))
    offered = context.get("offered_courses") if context.get("offered_term") == "Winter" else None
    recs = advisor_tools.recommend_courses(scope, completed, term="Winter", interests=interests, limit=5,
                                           offered=offered or None, prefer_grade_safe=low_cgpa,
                                           custom_rules=context.get("rules"))
    children = [_course_leaf(f"{node_id}-courses",
                             "Winter courses" + (" (grade-friendly)" if low_cgpa else ""), recs)]

    if goal in ("ai", "sde"):
        role_label = "AI/ML" if goal == "ai" else "SDE"
        role_mix = (scenario_band or {}).get("role_mix") or {}
        share = (role_mix.get("shares") or {}).get(role_label)
        rate = None
        quality = "insufficient"
        evidence = []
        if scenario_band and isinstance(share, (int, float)) and scenario_band.get("rate") is not None:
            rate = round(scenario_band["rate"] * share, 2)
            quality = "low" if role_mix.get("confidence") == "low" else "ok"
            evidence.append(f"{_pct(share)} of placed students in this CGPA band took {role_label} roles "
                            f"(role known for {_pct(role_mix.get('coverage'))} of them).")
        else:
            evidence.append(f"Too few {role_label} placements with a known role in this CGPA band to estimate a rate.")
        matches = _role_matches(company_matches, AI_ROLE_RE if goal == "ai" else SDE_ROLE_RE)
        gaps: dict[str, int] = {}
        for m in matches:
            for skill in m.get("missing_skills") or []:
                gaps[skill] = gaps.get(skill, 0) + 1
        top_gaps = sorted(gaps, key=lambda s: -gaps[s])[:5]
        children.append(TrajectoryNode(
            id=f"{node_id}-skills", label="Skill gaps", kind="skills",
            evidence=[f"Missing for {len(matches)} matching {role_label} postings: " + (", ".join(top_gaps) or "none")],
            personal_fit={"companies": [{k: m.get(k) for k in ("company_name", "role", "match_score", "matched_skills",
                                                                 "missing_skills", "past_offers_band")} for m in matches],
                          "gaps": top_gaps}))
        lean = (context.get("skill_lean") or {}).get("lean")
        fit = {"skill_lean": lean, "matching_postings": len(matches),
               "best_match": matches[0]["company_name"] if matches else None}
        return TrajectoryNode(id=node_id, label=f"{role_label} placement", kind="goal", rate=rate,
                              interval=None, n_band=(role_mix.get("known_role_band") or ""), data_quality=quality,
                              evidence=evidence, personal_fit=fit, children=children)

    # Research / thesis: no placement statistic; labs and projects instead.
    projects = project_matches.get("matches", [])[:5]
    faculty = project_matches.get("faculty", [])[:5]
    children.append(TrajectoryNode(
        id=f"{node_id}-labs", label="Labs and projects", kind="labs",
        evidence=[f"{p['professor']}: {p['project_title'][:70]}" for p in projects]
        + [f"{f['professor']} works on {', '.join(f['matched_areas'][:2])}" for f in faculty[:3]],
        personal_fit={"projects": [{k: p.get(k) for k in ("project_title", "project_type", "professor", "match_score",
                                                          "matched_skills", "missing_skills", "how_to_apply")}
                                   for p in projects],
                      "faculty": faculty}))
    return TrajectoryNode(
        id=node_id, label="Research / thesis", kind="goal", data_quality="n/a",
        evidence=["Placement statistics do not describe research outcomes; matched by skills and interests.",
                  "The thesis option replaces 16 credits of coursework with a thesis (semesters 3-4)."],
        personal_fit={"matching_projects": len(projects)}, children=children)


def _apply_answers(goals: list[TrajectoryNode], answers: dict[str, str], lean: str | None) -> None:
    by_goal = {g.id.rsplit("-", 1)[-1]: g for g in goals}
    if answers.get("career_goal") == "research" or answers.get("open_to_thesis") == "yes":
        by_goal["research"].highlighted = True
    if answers.get("career_goal") == "placement":
        by_goal["research"].pruned = answers.get("open_to_thesis") != "yes"
    if answers.get("open_to_thesis") == "no" and answers.get("career_goal") != "research":
        by_goal["research"].pruned = True
    prefer_ai = answers.get("prefer_ai_over_sde")
    if prefer_ai == "yes" or (prefer_ai is None and lean == "AI/ML"):
        by_goal["ai"].highlighted = True
    elif prefer_ai == "no" or (prefer_ai is None and lean == "SDE"):
        by_goal["sde"].highlighted = True
    if answers.get("career_goal") == "research" and answers.get("open_to_thesis") != "no":
        by_goal["ai"].highlighted = by_goal["sde"].highlighted = False


def build_trajectory_tree(context: dict[str, Any]) -> TrajectoryTree:
    """context: profile_service.profile_context(profile) (or the same keys from a chat session)."""
    stats = load_stats()
    bands = stats.get("cgpa_bands") or []
    cgpa = context.get("cgpa")
    answers = context.get("answers") or {}
    skills = context.get("skills") or []
    company_matches = advisor_tools.match_companies(skills, mtech_cgpa=cgpa, interests=context.get("interests") or [],
                                                    limit=20) if skills else {"matches": []}
    project_matches = advisor_tools.match_projects(skills, context.get("completed_courses"),
                                                   interests=context.get("interests") or [], limit=6)
    faculty_matches = advisor_tools.match_faculty(skills, context.get("interests") or [], limit=5)
    project_matches["faculty"] = faculty_matches.get("matches", [])

    scenarios = []
    for key, label, low in (("high", f"Sem-2 CGPA >= {SPLIT_CGPA}", False), ("low", f"Sem-2 CGPA < {SPLIT_CGPA}", True)):
        side = [b for b in bands if (b["min_cgpa"] >= SPLIT_CGPA) != low]
        # Pooled statistics for this side of the split (computed at pack-build time).
        band = (stats.get("split_7_5") or {}).get("<7.5" if low else ">=7.5")
        if not band or band.get("rate") is None:
            anchor = SPLIT_CGPA if not low else SPLIT_CGPA - 0.01
            band = _band_for(anchor, side)
        evidence = [f"CGPA {b['label']}: {_pct(b.get('rate'))} placed (80% interval "
                    f"{_pct((b.get('interval') or [None])[0])}-{_pct((b.get('interval') or [None, None])[1])}, "
                    f"{b['n_band']} students)" for b in side]
        own = _band_for(cgpa, side) if cgpa is not None else None
        if own and own.get("rate") is not None and own.get("max_cgpa", 0) >= 8.5 and not low:
            evidence.append("The top CGPA band places fewer students because many choose research or higher "
                            "studies, which this data counts as 'not placed'.")
        if low:
            evidence.append("Recommended courses on this branch favour high past A-grade shares to lift your CGPA.")
        goals = [
            _goal_node(f"{key}-ai", "ai", band, context, company_matches, project_matches, low),
            _goal_node(f"{key}-sde", "sde", band, context, company_matches, project_matches, low),
            _goal_node(f"{key}-research", "research", band, context, company_matches, project_matches, low),
        ]
        _apply_answers(goals, answers, (context.get("skill_lean") or {}).get("lean"))
        scenarios.append(TrajectoryNode(
            id=key, label=label, kind="scenario", rate=(band or {}).get("rate"), interval=(band or {}).get("interval"),
            n_band=(band or {}).get("n_band", ""), data_quality=_quality(band), evidence=evidence,
            highlighted=cgpa is not None and ((cgpa >= SPLIT_CGPA) != low), children=goals))

    cgpa_text = f"CGPA {cgpa:g}" + (" (estimated)" if context.get("cgpa_estimated") else "") if cgpa is not None \
        else "CGPA unknown"
    root = TrajectoryNode(id="root", label=f"You: {cgpa_text}", kind="root", highlighted=True,
                          evidence=[f"Track: {context.get('track') or 'not set'}",
                                    f"Skills: {', '.join(skills[:6]) or 'none yet'}"],
                          personal_fit={"answers": answers}, children=scenarios)

    missing = []
    if cgpa is None:
        missing.append("Upload your marksheet so the tree can place you on a CGPA branch.")
    if not skills:
        missing.append("Upload a resume to see company fit and skill gaps per role.")
    if len(answers) < 3:
        missing.append("Answer a few yes/no questions to prune branches that don't fit you.")
    if not context.get("offered_courses"):
        missing.append("Upload next term's timetable so course suggestions only include offered courses.")

    likely = next((s for s in scenarios if s.highlighted), None)
    likely_goals = [g.label for g in (likely.children if likely else []) if g.highlighted and not g.pruned]
    summary = {
        "cgpa": cgpa,
        "likely_scenario": likely.label if likely else None,
        "likely_scenario_placement_rate": likely.rate if likely else None,
        "likely_goals": likely_goals,
        "pruned_goals": sorted({g.label for s in scenarios for g in s.children if g.pruned}),
        "data_note": "Rates are historical, k-anonymous aggregates for one batch; they are not predictions "
                     "for an individual.",
    }
    return TrajectoryTree(root=root, summary=summary, methodology=stats.get("methodology") or {},
                          missing_inputs=missing)
