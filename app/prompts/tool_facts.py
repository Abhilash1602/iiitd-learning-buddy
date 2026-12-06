"""Compact, prompt-ready view of the deterministic advisor tool results.

Small local models follow short, explicit evidence far better than large JSON
dumps, so every list is capped and only decision-relevant fields are kept.
"""

from __future__ import annotations

import json
from typing import Any


def compact_tool_results(tool_results: dict[str, Any] | None) -> dict[str, Any]:
    results = tool_results or {}
    compact: dict[str, Any] = {
        "program": results.get("program_name") or results.get("program_scope"),
        "transcript_courses_on_record": results.get("transcript_courses", 0),
    }

    audit = results.get("degree_audit")
    if audit:
        compact["degree_audit"] = {
            "completion_option": audit.get("completion_option_label"),
            "other_options": audit.get("available_options"),
            "coursework_credits": f"{audit.get('coursework_earned')}/{audit.get('coursework_required')}",
            "project": f"{audit.get('project_kind') or 'none'} "
                       f"{audit.get('project_credits_earned')}/{audit.get('project_credits_required')}",
            "buckets": [
                {
                    "bucket": b["bucket_name"],
                    "credits": f"{b['earned_credits']}/{b['required_credits']}",
                    "satisfied": b["satisfied"],
                    "counted": [c["course_code"] for c in b["counted_courses"]],
                    "options": b["eligible_course_codes"][:5] if not b["satisfied"] else [],
                }
                for b in audit.get("buckets", [])
            ],
            "warnings": audit.get("warnings", []),
            "rules_notes": audit.get("notes", [])[:3],
            "source": audit.get("source_regulation"),
        }

    recs = (results.get("course_recommendations") or {}).get("recommendations", [])
    if recs:
        compact["recommended_courses"] = [
            {
                "code": r["course_code"],
                "name": r["course_name"],
                "credits": r["credits"],
                "terms": r["terms_offered"],
                "eligibility": r["eligibility"],
                "why": r["reasons"][:3],
            }
            for r in recs[:6]
        ]

    if results.get("eligibility_checks"):
        compact["eligibility_checks"] = [
            {k: c.get(k) for k in ("course_code", "course_name", "status", "reason")}
            for c in results["eligibility_checks"]
        ]

    if results.get("track_comparison"):
        compact["general_vs_ai"] = results["track_comparison"]

    companies = (results.get("company_matches") or {}).get("matches", [])
    if companies or results.get("company_matches"):
        compact["company_matches"] = [
            {
                "company": m["company_name"],
                "role": m["role"][:80],
                "score": m["match_score"],
                "matched_skills": m["matched_skills"],
                "missing_skills": m["missing_skills"][:5],
                "min_mtech_cgpa": m.get("min_mtech_cgpa"),
                "blockers": m.get("eligibility_blockers", []),
                "past_iiitd_offers": m.get("past_offers_band"),
            }
            for m in companies[:6]
        ]
        compact["profile_skills"] = (results.get("company_matches") or {}).get("profile_skills", [])
        compact["common_skill_gaps"] = (results.get("company_matches") or {}).get("most_common_gaps", [])

    projects = (results.get("project_matches") or {}).get("matches", [])
    if projects:
        compact["project_matches"] = [
            {
                "title": p["project_title"][:90],
                "type": p["project_type"],
                "professor": p["professor"],
                "matched_skills": p["matched_skills"],
                "missing_courses": p["missing_prerequisite_courses"],
            }
            for p in projects[:4]
        ]
    faculty = (results.get("faculty_matches") or {}).get("matches", [])
    if faculty:
        compact["faculty_matches"] = [
            {"professor": f["professor"], "matched_research_areas": f["matched_areas"], "labs": f["labs"],
             "has_open_postings": f["has_open_postings"]}
            for f in faculty[:4]
        ]
    plan = results.get("semester_plan")
    if plan:
        compact["semester_plan"] = {
            "feasible": plan["feasible"],
            "overload_permitted": plan["overload_permitted"],
            "semesters": [
                {"semester": s["semester"], "term": s["term"],
                 "courses": [f"{c['course_code']} {c['course_name']}" for c in s["courses"]],
                 "course_credits": s["course_credits"], "project_credits": s["project_credits"],
                 "ta_credits": s["ta_credits"], "load": f"{s['load_total']}/{s['max_allowed']}"}
                for s in plan["semesters"]
            ],
            "risks": plan["risks"][:4],
            "notes": plan["notes"][:3],
        }
    trajectory = results.get("trajectory")
    if trajectory:
        compact["trajectory"] = trajectory.get("summary")
    return compact


def tool_company_rows(tool_results: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Tool company matches in the row shape the graph matcher used to return."""
    rows = []
    for m in ((tool_results or {}).get("company_matches") or {}).get("matches", []):
        if m.get("match_score", 0) < 0.25 or m.get("eligibility_blockers"):
            continue
        rows.append({
            "company_name": m["company_name"],
            "role": m["role"],
            "location": m.get("location"),
            "ctc_lpa": m.get("ctc_lpa"),
            "offer_type": m.get("offer_type"),
            "mtech_requirement_cgpa": m.get("min_mtech_cgpa"),
            "matched_skills": m["matched_skills"],
            "missing_skills": m["missing_skills"],
            "match_score": m["match_score"],
            "source": "advisor_tools.match_companies",
        })
    return rows


def tool_project_rows(tool_results: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = []
    for p in ((tool_results or {}).get("project_matches") or {}).get("matches", []):
        rows.append({
            "project_title": p["project_title"],
            "project_type": p["project_type"],
            "professors": [p["professor"]] if p.get("professor") else [],
            "matched_skills": p["matched_skills"],
            "missing_prerequisite_courses": p["missing_prerequisite_courses"],
            "match_score": p["match_score"],
            "source": "advisor_tools.match_projects",
        })
    return rows


def build_tool_facts_section(tool_results: dict[str, Any] | None) -> str:
    compact = compact_tool_results(tool_results)
    if len(compact) <= 2:
        return ""
    return (
        "\n\nAUTHORITATIVE ADVISOR FACTS (computed deterministically from IIITD regulations, the course "
        "directory, company postings and the student's own uploads). Prefer these over anything else; "
        "do not contradict them, do not invent courses or companies that are not listed here or in the "
        "evidence above, and say plainly when something is unknown:\n"
        + json.dumps(compact, ensure_ascii=False, indent=1)
    )
