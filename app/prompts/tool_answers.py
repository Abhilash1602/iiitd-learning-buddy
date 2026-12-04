"""Student-facing answers built only from deterministic advisor tool output.

Used when the LLM answer is unusable: unlike the older template (built from the
analyzer's free-text course guesses) every course, credit and rule here comes
from the degree audit and the course directory, filtered against the transcript.
"""

from __future__ import annotations

import re
from typing import Any

_CODE_RE = re.compile(r"[A-Z]{2,4}\d{3}[A-Z]?")


def completed_codes(completed_rows: list[dict[str, Any]] | None) -> set[str]:
    """All course codes on the transcript, including cross-listed aliases."""
    from app.services import advisor_tools

    catalog = advisor_tools.course_catalog()
    codes: set[str] = set()
    for row in completed_rows or []:
        if not isinstance(row, dict):
            continue
        code = str(row.get("course_code", "")).replace(" ", "").upper()
        if code:
            codes.add(code)
            codes.update((catalog.get(code) or {}).get("all_codes", []))
    return codes


def drop_completed_courses(academic_analysis: dict[str, Any], completed_rows: list[dict[str, Any]] | None
                           ) -> dict[str, Any]:
    """Remove already-completed courses from the analyzer's suggested next courses."""
    done = completed_codes(completed_rows)
    if not done:
        return academic_analysis
    kept, dropped = [], []
    for item in academic_analysis.get("eligible_next_courses", []) or []:
        text = str(item.get("course_code", "") if isinstance(item, dict) else item).replace(" ", "").upper()
        codes = set(_CODE_RE.findall(text))
        (dropped if codes and codes <= done else kept).append(item)
    if not dropped:
        return academic_analysis
    return {**academic_analysis, "eligible_next_courses": kept,
            "already_completed_suggestions_removed": [str(d.get("course_code", d) if isinstance(d, dict) else d)
                                                      for d in dropped]}


def _course(rec: dict[str, Any]) -> str:
    terms = "/".join(rec.get("terms_offered") or [])
    label = f"{rec['course_code']} {rec['course_name']}"
    return f"{label} ({terms})" if terms else label


def build_tool_academic_answer(tool_results: dict[str, Any] | None) -> dict[str, Any] | None:
    """Deterministic synthesis payload, or None when the tools produced no audit."""
    results = tool_results or {}
    audit = results.get("degree_audit")
    if not audit:
        return None

    program = audit.get("program_name") or results.get("program_name") or "your programme"
    lines = [
        f"For {program} you need {audit['total_credits_required']} credits. Under the "
        f"{audit['completion_option_label'].lower()} option that is {audit['coursework_required']} coursework "
        f"credits" + (f" plus {audit['project_credits_required']} {audit['project_kind']} credits"
                      if audit.get("project_credits_required") else "") + "."
    ]
    if results.get("transcript_courses"):
        lines.append(f"From your transcript, {audit['coursework_earned']} coursework credits count so far; "
                     f"{audit['coursework_remaining']} remain.")
    else:
        lines.append("Upload your transcript and I can check exactly which requirements you have already met.")

    pending = [b for b in audit.get("buckets", []) if not b["satisfied"]]
    done = [b for b in audit.get("buckets", []) if b["satisfied"]]
    if done and results.get("transcript_courses"):
        lines.append("Completed: " + "; ".join(
            f"{b['bucket_name']} ({', '.join(c['course_code'] for c in b['counted_courses'])})" for b in done) + ".")
    if pending:
        lines.append("Still to do:\n" + "\n".join(
            f"- {b['bucket_name']}: {b['required_credits'] - b['earned_credits']} more credits"
            + (f", e.g. {', '.join(b['eligible_course_codes'][:4])}" if b.get("eligible_course_codes") else "")
            for b in pending))

    recs = (results.get("course_recommendations") or {}).get("recommendations", [])[:4]
    if recs:
        lines.append("Good next courses:\n" + "\n".join(
            f"- {_course(r)}: {'; '.join(r['reasons'][:2])}"
            + (f" ({r['eligibility_reason']})" if r.get("eligibility") != "eligible" and r.get("eligibility_reason")
               else "")
            for r in recs))

    for check in results.get("eligibility_checks", []) or []:
        lines.append(f"{check['course_code']}: {check.get('reason') or check['status'].replace('_', ' ')}.")

    warnings = audit.get("warnings", [])[:3]
    if warnings:
        lines.append("Watch out: " + " ".join(warnings))
    if audit.get("source_regulation"):
        lines.append(f"Source: {audit['source_regulation']}. Confirm with the academic office before registering.")

    answer = "\n\n".join(lines)
    return {
        "pathway_analysis": {"candidate_pathways": []},
        "final_response_context": {
            "direct_answer": lines[0],
            "recommended_pathways": [],
            "top_recommendation": {},
            "warnings": warnings,
            "assumptions": [] if results.get("transcript_courses") else ["No transcript uploaded."],
            "explanation_points": [],
        },
        "final_answer": answer,
    }
