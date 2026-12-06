"""Plan the remaining semesters (up to the 4th) without breaking registration-load rules.

Deterministic and explainable: the planner fills each remaining semester with the best
eligible courses that are offered in that term (Monsoon for odd semesters, Winter for even),
counting thesis/capstone credits and TA duty against the semester's credit limit. Overload
is used only when the student's CGPA meets the regulation's threshold and the plan cannot
finish otherwise (or the student asks for it).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from app.services import advisor_tools
from app.services.program_rules import get_load_rules

SEMESTER_TERMS = {1: "Monsoon", 2: "Winter", 3: "Monsoon", 4: "Winter"}


def semesters_completed(completed_rows: Iterable[dict[str, Any]]) -> int:
    numbers = []
    for row in completed_rows or []:
        match = re.search(r"sem(?:ester)?\s*(\d)", str(row.get("semester") or ""), re.IGNORECASE)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0)


def _project_split(project_credits: int, semesters: list[int]) -> dict[int, int]:
    """Thesis/capstone credits go in the last two semesters (sem 3 and 4), split evenly."""
    later = [s for s in semesters if s >= 3] or semesters[-1:]
    if not project_credits or not later:
        return {}
    share, extra = divmod(project_credits, len(later))
    return {s: share + (1 if i < extra else 0) for i, s in enumerate(later)}


def plan_to_completion(
    scope: str,
    completed_rows: Iterable[dict[str, Any]] | None,
    *,
    cgpa: float | None = None,
    option: str | None = None,
    ta_semesters: Iterable[int] | bool = (),
    allow_overload: bool | None = None,
    interests: Iterable[str] = (),
    prefer_grade_safe: bool = False,
    offered: dict[str, Iterable[str]] | None = None,
    load_overrides: dict[str, Any] | None = None,
    goal: str = "",
    custom_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a semester-by-semester plan with reasons, load bars and risks.

    ta_semesters: semesters with TA duty (True = every remaining semester).
    allow_overload: None = only if needed; True = use it whenever permitted; False = never.
    offered: {"Winter": [codes], ...} from an uploaded timetable (overrides the Term column).
    """
    load = get_load_rules({**((custom_rules or {}).get("load") or {}), **(load_overrides or {})})
    rules, _ = advisor_tools.apply_custom_rules(scope, custom_rules)
    option = option if option in rules["completion_options"] else rules["default_option"]
    completed = list(completed_rows or [])
    done_sems = semesters_completed(completed)
    remaining = [s for s in range(done_sems + 1, int(load["semesters"]) + 1)]
    audit = advisor_tools.degree_audit(scope, completed, option, custom_rules)

    overload_permitted = cgpa is not None and cgpa >= float(load["overload_min_cgpa"])
    if isinstance(ta_semesters, bool):
        ta_set = set(remaining) if ta_semesters else set()
    else:
        ta_set = set(ta_semesters)
    project_by_sem = _project_split(max(audit["project_credits_required"] - audit["project_credits_earned"], 0),
                                    remaining)

    def capacity(sem: int, overload: bool) -> int:
        limit = int(load["overload_max_credits"] if overload else load["normal_max_credits"])
        ta = int(load["ta_credits"]) if sem in ta_set and load["ta_counts_towards_load"] else 0
        return max(limit - ta - project_by_sem.get(sem, 0), 0)

    coursework_needed = audit["coursework_remaining"]
    normal_capacity = sum(capacity(s, False) for s in remaining)
    use_overload = bool(overload_permitted and (allow_overload or (allow_overload is None
                                                                  and normal_capacity < coursework_needed)))

    caps = {cap["code"]: cap["max_credits"] for cap in rules["caps"]}
    non_cse_cap = int(caps.get("NON_CSE_REGULAR") or caps.get("OPEN_ELECTIVE") or 8)
    non_cse_used = sum(int(r.get("credits") or 0) for r in advisor_tools.normalize_completed(completed)
                       if not r["course_code"].startswith(("CSE", "RFM")))
    planned: list[dict[str, Any]] = []
    semesters_out = []
    still_needed = coursework_needed
    for index, sem in enumerate(remaining):
        term = SEMESTER_TERMS.get(sem, "")
        cap = capacity(sem, use_overload)
        # Spread coursework evenly over the remaining capacity instead of front-loading it.
        capacity_left = sum(capacity(s, use_overload) for s in remaining[index:]) or 1
        target = min(cap, -(-int(still_needed * cap / capacity_left) // 4) * 4 if still_needed else 0)
        if index == len(remaining) - 1:
            target = min(cap, still_needed)
        chosen: list[dict[str, Any]] = []
        credits = 0
        term_offered = list((offered or {}).get(term) or []) or None
        while credits < target:
            recs = advisor_tools.recommend_courses(
                scope, completed + planned, term=term, interests=interests, option=option, limit=60,
                offered=term_offered, prefer_grade_safe=prefer_grade_safe or goal == "grade_safe",
                min_score=-1.0, custom_rules=custom_rules,
            )["recommendations"]
            # Prefer courses whose offering in this term is confirmed by the timetable or directory.
            recs.sort(key=lambda r: -(r["score"] + (0.75 if term_offered or term in r["terms_offered"] else 0)))
            rec = next((
                r for r in recs
                if r["eligibility"] != "missing_prerequisite" and credits + r["credits"] <= cap
                and (r["course_code"].startswith("CSE") or non_cse_used + r["credits"] <= non_cse_cap)
            ), None)
            if rec is None:
                break
            if not rec["course_code"].startswith("CSE"):
                non_cse_used += rec["credits"]
            chosen.append({
                "course_code": rec["course_code"],
                "course_name": rec["course_name"],
                "credits": rec["credits"],
                "reasons": rec["reasons"][:3],
                "eligibility": rec["eligibility"],
                "term_confirmed": bool(term_offered) or term in rec["terms_offered"],
                "past_share_a_range": rec.get("past_share_a_range"),
            })
            credits += rec["credits"]
            planned.append({"course_code": rec["course_code"], "credits": rec["credits"], "grade": "P",
                            "semester": f"Sem {sem} (planned)"})
        still_needed = max(still_needed - credits, 0)
        ta = int(load["ta_credits"]) if sem in ta_set else 0
        limit = int(load["overload_max_credits"] if use_overload else load["normal_max_credits"])
        semesters_out.append({
            "semester": sem,
            "term": term,
            "courses": chosen,
            "course_credits": credits,
            "project_credits": project_by_sem.get(sem, 0),
            "project_kind": audit["project_kind"],
            "ta_credits": ta,
            "load_total": credits + project_by_sem.get(sem, 0) + (ta if load["ta_counts_towards_load"] else 0),
            "max_allowed": limit,
            "overload": use_overload and credits + project_by_sem.get(sem, 0) + ta > int(load["normal_max_credits"]),
        })

    final_audit = advisor_tools.degree_audit(scope, completed + planned, option, custom_rules)
    risks = []
    if still_needed > 0:
        risks.append(f"{still_needed} coursework credits do not fit in the remaining semesters"
                     + (" even with overload." if use_overload else "."))
        if not overload_permitted and cgpa is not None:
            risks.append(f"Overload is not allowed: CGPA {cgpa} < {load['overload_min_cgpa']}.")
        if ta_set:
            risks.append(f"TA duty uses {load['ta_credits']} credits of load in semesters "
                         f"{', '.join(map(str, sorted(ta_set)))}; without TA there is room for more courses.")
    for bucket in final_audit["unsatisfied_buckets"]:
        risks.append(f"Requirement not covered by the plan: {bucket}.")
    unconfirmed = [c["course_code"] for s in semesters_out for c in s["courses"] if not c["term_confirmed"]]
    if unconfirmed:
        risks.append("Term offering not confirmed for " + ", ".join(unconfirmed[:6])
                     + ". Upload the timetable to confirm.")

    notes = []
    if overload_permitted:
        notes.append(f"Overload permitted (CGPA {cgpa} >= {load['overload_min_cgpa']}), up to "
                     f"{load['overload_max_credits']} credits." + ("" if use_overload else " Not needed for this plan."))
    elif cgpa is not None:
        notes.append(f"Overload not allowed: CGPA {cgpa} < {load['overload_min_cgpa']}; "
                     f"limit {load['normal_max_credits']} credits per semester.")
    else:
        notes.append("CGPA unknown, so overload is not planned.")
    if not load.get("verified"):
        notes.append("Load limits are unverified defaults: " + load["source"])

    return {
        "program_scope": scope,
        "program_name": rules["program_name"],
        "completion_option": option,
        "semesters_completed": done_sems,
        "semesters": semesters_out,
        "coursework_remaining_before": coursework_needed,
        "coursework_unplanned": still_needed,
        "requirements_after_plan": final_audit["unsatisfied_buckets"],
        "feasible": still_needed == 0 and not final_audit["unsatisfied_buckets"],
        "overload_permitted": overload_permitted,
        "overload_used": use_overload,
        "load_rules": load,
        "risks": risks,
        "notes": notes,
    }
