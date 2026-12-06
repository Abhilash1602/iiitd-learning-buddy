"""Deterministic advisor tools.

The agents call these instead of asking the LLM to do arithmetic or matching:
the LLM explains results, it does not compute them. Every function reads only the
knowledge pack and the student's own uploads, and returns JSON-serialisable data
with the evidence behind each result.

Tools
-----
degree_audit(scope, completed, option)       credits per requirement bucket
check_eligibility(course_code, completed)     prerequisite check for one course
recommend_courses(scope, completed, ...)      ranked next courses with reasons
match_companies(skills, ...)                  ranked companies with matched/missing skills
match_projects(skills, completed, ...)        ranked faculty projects
match_faculty(skills, interests)              faculty whose public research areas fit the student
compare_tracks(completed)                     General vs AI audit side by side
"""

from __future__ import annotations

import copy
import json
import math
import re
from functools import lru_cache
from typing import Any, Iterable

from app.services import knowledge_pack
from app.services.data_normalizer import extract_numeric_ctc, safe_float, safe_int
from app.services.program_rules import (
    IP_IS_PREFIXES,
    NON_DEGREE_PREFIXES,
    THESIS_PREFIXES,
    bucket_min_credits,
    get_program_rules,
)
from app.services.skill_normalizer import extract_skills

_CODE_RE = re.compile(r"([A-Z]{2,4})?\s*-?\s*(\d{3}(?:[A-Z](?![A-Z]))?)")
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(technologies|technology|tech|pvt|private|ltd|limited|inc|llp|india|solutions|services|"
    r"software|labs|corporation|corp|co)\b\.?", re.IGNORECASE)


def company_key(name: Any) -> str:
    """'HCL Technologies Pvt. Ltd.' -> 'hcl' (for joining postings with placement stats)."""
    text = _COMPANY_SUFFIX_RE.sub(" ", str(name or "").lower())
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
PASSING_EXCLUDED = {"F", "X", "I", "W", "NP"}
BAND_WEIGHT = {"25+": 1.0, "10-24": 0.7, "5-9": 0.4}
GRADE_ORDER = ("A+", "A", "A-", "B", "B-", "C", "C-", "D", "F")


# --------------------------------------------------------------------------- #
# Course codes and catalogue
# --------------------------------------------------------------------------- #
def expand_course_codes(value: Any) -> list[str]:
    """'ECE363/ECE563/CSE343/543' -> ['ECE363', 'ECE563', 'CSE343', 'CSE543']."""
    codes: list[str] = []
    prefix = ""
    for part in re.split(r"[/,;]| or ", str(value or "").upper()):
        match = _CODE_RE.search(part.strip())
        if not match:
            continue
        prefix = match.group(1) or prefix
        if prefix:
            code = f"{prefix}{match.group(2)}"
            if code not in codes:
                codes.append(code)
    return codes


def _level(code: str) -> int:
    digits = re.search(r"\d{3}", code)
    return int(digits.group(0)) if digits else 0


def _terms(value: str) -> list[str]:
    return [t.strip().title() for t in re.split(r"[,/]", str(value or "")) if t.strip()]


def _regulation_codes() -> set[str]:
    df = knowledge_pack.read_csv("CSE_course_regulation_structured.csv")
    return {c for value in df.get("course_code", []) for c in expand_course_codes(value)}


def _prefer_codes(codes: list[str], regulation_codes: set[str]) -> list[str]:
    """Order cross-listed codes so the one students know comes first.

    The techtree lists cross-listed courses in any order ("AI501/ECE363/ECE563/CSE343/CSE543");
    the regulations and transcripts use the M.Tech CSE code (CSE543). Prefer a code the
    regulations name, then a 500+ CSE code, then the directory's order.
    """
    order = {code: index for index, code in enumerate(codes)}
    return sorted(codes, key=lambda c: (c not in regulation_codes, not c.startswith("CSE"),
                                        _level(c) < 500, order[c]))


@lru_cache(maxsize=1)
def _catalog_cached(pack_mtime: float) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    df = knowledge_pack.read_csv("course_directory.csv")
    regulation_codes = _regulation_codes()
    for _, row in df.iterrows():
        codes = _prefer_codes(expand_course_codes(row.get("Course Code", "")), regulation_codes)
        if not codes:
            continue
        prereq_text = str(row.get("Prerequisites", "") or "")
        entry = {
            "course_code": codes[0],
            "all_codes": codes,
            "course_name": str(row.get("Course Name", "")).strip(),
            "acronym": str(row.get("Course Acronym", "")).strip(),
            "credits": safe_int(row.get("Credits")) or 4,
            "terms": _terms(row.get("Term", "")),
            "prerequisite_text": prereq_text.strip(),
            "prerequisite_codes": expand_course_codes(prereq_text),
            "professors": str(row.get("Professors", "")).strip(),
        }
        for code in codes:
            existing = catalog.get(code)
            if existing:  # same course listed twice (e.g. two sections): merge terms
                existing["terms"] = sorted(set(existing["terms"]) | set(entry["terms"]))
            else:
                catalog[code] = dict(entry)
    return catalog


def course_catalog() -> dict[str, dict[str, Any]]:
    path = knowledge_pack.pack_path("course_directory.csv")
    return _catalog_cached(path.stat().st_mtime if path.exists() else 0.0)


@lru_cache(maxsize=1)
def _bucket_membership_cached(pack_mtime: float) -> dict[str, dict[str, set[str]]]:
    """{scope: {bucket_code: {course codes}}} from the structured regulation CSV."""
    membership: dict[str, dict[str, set[str]]] = {}
    df = knowledge_pack.read_csv("CSE_course_regulation_structured.csv")
    for _, row in df.iterrows():
        scope = str(row.get("program_scope", "")).strip()
        bucket = str(row.get("bucket_code", "")).strip()
        if scope and bucket:
            membership.setdefault(scope, {}).setdefault(bucket, set()).update(
                expand_course_codes(row.get("course_code", "")))
        # AI core courses also count for the General buckets (AI regulation 3.3).
        if str(row.get("counts_for_cse_gen_bucket", "")).lower() == "true" and scope == "CSE_AI":
            gen_bucket = {"AI_CORE_ALGO": "CSE_CORE_ALGO", "AI_CORE_ML": "CSE_CORE_ML"}.get(bucket)
            if gen_bucket:
                membership.setdefault("CSE_GEN", {}).setdefault(gen_bucket, set()).update(
                    expand_course_codes(row.get("course_code", "")))
    return membership


def bucket_membership(scope: str) -> dict[str, set[str]]:
    path = knowledge_pack.pack_path("CSE_course_regulation_structured.csv")
    return _bucket_membership_cached(path.stat().st_mtime if path.exists() else 0.0).get(scope, {})


# --------------------------------------------------------------------------- #
# Student records
# --------------------------------------------------------------------------- #
def normalize_completed(rows: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Clean transcript rows: passed courses only, one row per course code."""
    seen: dict[str, dict[str, Any]] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        codes = expand_course_codes(row.get("course_code", ""))
        if not codes:
            continue
        grade = str(row.get("grade", "")).strip().upper()
        if grade in PASSING_EXCLUDED:
            continue
        code = codes[0]
        catalog_entry = course_catalog().get(code, {})
        seen[code] = {
            "course_code": code,
            "all_codes": codes,
            "course_name": str(row.get("course_name") or catalog_entry.get("course_name", "")).strip(),
            "credits": safe_int(row.get("credits")) or catalog_entry.get("credits") or 0,
            "grade": grade,
            "semester": str(row.get("semester", "")).strip(),
        }
    return list(seen.values())


def _variant_base(code: str) -> str:
    """CSE587A -> CSE587: a letter suffix marks a variant (e.g. a 2-credit half) of the same course."""
    match = re.match(r"^([A-Z]+\d+)[A-Z]$", code or "")
    return match.group(1) if match else code


def _completed_code_set(completed: list[dict[str, Any]]) -> set[str]:
    codes: set[str] = set()
    for row in completed:
        codes.update(row.get("all_codes") or [row["course_code"]])
        codes.update(course_catalog().get(row["course_code"], {}).get("all_codes", []))
    return codes


# --------------------------------------------------------------------------- #
# Tool: degree audit
# --------------------------------------------------------------------------- #
def apply_custom_rules(scope: str, custom_rules: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Built-in rules for ``scope`` with a student's accepted regulation-PDF overrides applied.

    custom_rules = {"program": {total_credits, thesis_coursework_credits, thesis_credits,
    capstone_credits, max_ip_is_credits, max_online_credits, max_open_elective_credits},
    "buckets": [{"name", "min_credits", "course_codes"}]} (see regulation_extractor).
    """
    rules = copy.deepcopy(get_program_rules(scope))
    membership = {k: set(v) for k, v in bucket_membership(scope if scope in ("CSE_GEN", "CSE_AI") else "CSE_GEN").items()}
    if not custom_rules:
        return rules, membership
    program = custom_rules.get("program") or {}
    if program.get("total_credits"):
        rules["total_credits"] = int(program["total_credits"])
    for key, opt in (("thesis_credits", "thesis"), ("capstone_credits", "capstone")):
        if program.get(key) and opt in rules["completion_options"]:
            option_rules = rules["completion_options"][opt]
            option_rules["project_credits"] = int(program[key])
            option_rules["coursework"] = rules["total_credits"] - option_rules["project_credits"]
    if program.get("thesis_coursework_credits") and "thesis" in rules["completion_options"]:
        rules["completion_options"]["thesis"]["coursework"] = int(program["thesis_coursework_credits"])
    for key, cap_code in (("max_ip_is_credits", "IP_IS"), ("max_online_credits", "ONLINE"),
                          ("max_open_elective_credits", "OPEN_ELECTIVE")):
        if program.get(key):
            caps = {c["code"]: c for c in rules["caps"]}
            if cap_code in caps:
                caps[cap_code]["max_credits"] = int(program[key])
            else:
                rules["caps"].append({"code": cap_code, "label": cap_code.replace("_", " ").title(),
                                      "max_credits": int(program[key])})
    custom_buckets = [b for b in custom_rules.get("buckets") or [] if b.get("course_codes")]
    if custom_buckets:
        rules["buckets"] = []
        membership = {}
        for index, bucket in enumerate(custom_buckets, start=1):
            code = f"PDF_BUCKET_{index}"
            rules["buckets"].append({"code": code, "name": bucket["name"] or code,
                                     "min_credits": int(bucket["min_credits"]), "kind": "core"})
            membership[code] = {c for code_ in bucket["course_codes"] for c in expand_course_codes(code_)}
    rules["source"] = custom_rules.get("source") or rules["source"]
    return rules, membership


def degree_audit(scope: str, completed_rows: Iterable[dict[str, Any]] | None,
                 option: str | None = None, custom_rules: dict[str, Any] | None = None) -> dict[str, Any]:
    rules, membership = apply_custom_rules(scope, custom_rules)
    option = option if option in rules["completion_options"] else rules["default_option"]
    option_rules = rules["completion_options"][option]
    completed = normalize_completed(completed_rows)

    used: set[str] = set()
    buckets_out = []
    for bucket in rules["buckets"]:
        required = bucket_min_credits(bucket, option)
        members = membership.get(bucket["code"], set())
        counted = []
        earned = 0
        for row in completed:
            if row["course_code"] in used or earned >= required:
                continue
            if set(row["all_codes"]) & members or set(course_catalog().get(row["course_code"], {}).get("all_codes", [])) & members:
                counted.append({"course_code": row["course_code"], "course_name": row["course_name"],
                                "credits": row["credits"]})
                earned += row["credits"]
                used.add(row["course_code"])
        done_codes = _completed_code_set(completed)
        options_left = sorted(code for code in members if code not in done_codes and _level(code) >= 500)
        buckets_out.append({
            "bucket_code": bucket["code"],
            "bucket_name": bucket["name"],
            "required_credits": required,
            "earned_credits": earned,
            "remaining_credits": max(required - earned, 0),
            "satisfied": earned >= required,
            "counted_courses": counted,
            "eligible_course_codes": options_left[:12],
        })

    degree_rows = [r for r in completed if not r["course_code"].startswith(NON_DEGREE_PREFIXES)]
    project_rows = [r for r in degree_rows if r["course_code"].startswith(THESIS_PREFIXES)]
    coursework_rows = [r for r in degree_rows if r not in project_rows]
    coursework_credits = sum(r["credits"] for r in coursework_rows)
    project_credits = sum(r["credits"] for r in project_rows)
    ip_is_credits = sum(r["credits"] for r in coursework_rows if r["course_code"].startswith(IP_IS_PREFIXES))
    non_cse_credits = sum(r["credits"] for r in coursework_rows
                          if not r["course_code"].startswith(("CSE",) + IP_IS_PREFIXES))
    low_level_credits = sum(r["credits"] for r in coursework_rows if 300 <= _level(r["course_code"]) < 500)

    warnings = []
    caps = {cap["code"]: cap for cap in rules["caps"]}
    if "IP_IS" in caps and ip_is_credits > caps["IP_IS"]["max_credits"]:
        warnings.append(f"Independent Project/Study credits ({ip_is_credits}) exceed the "
                        f"{caps['IP_IS']['max_credits']}-credit cap.")
    if "NON_CSE_REGULAR" in caps and non_cse_credits > caps["NON_CSE_REGULAR"]["max_credits"]:
        warnings.append(f"Non-CSE course credits ({non_cse_credits}) exceed the "
                        f"{caps['NON_CSE_REGULAR']['max_credits']}-credit cap; extra credits may not count.")
    if low_level_credits > option_rules["max_300_400_credits"]:
        warnings.append(f"300/400-level credits ({low_level_credits}) exceed the "
                        f"{option_rules['max_300_400_credits']}-credit limit for this option.")

    coursework_needed = option_rules["coursework"]
    return {
        "program_scope": scope,
        "program_name": rules["program_name"],
        "completion_option": option,
        "completion_option_label": option_rules["label"],
        "available_options": list(rules["completion_options"]),
        "total_credits_required": rules["total_credits"],
        "coursework_required": coursework_needed,
        "coursework_earned": coursework_credits,
        "coursework_remaining": max(coursework_needed - coursework_credits, 0),
        "project_kind": option_rules["project_kind"],
        "project_credits_required": option_rules["project_credits"],
        "project_credits_earned": project_credits,
        "buckets": buckets_out,
        "unsatisfied_buckets": [b["bucket_name"] for b in buckets_out if not b["satisfied"]],
        "ip_is_credits": ip_is_credits,
        "non_cse_credits": non_cse_credits,
        "warnings": warnings,
        "notes": rules["notes"] + ([option_rules["note"]] if option_rules.get("note") else []),
        "source_regulation": rules["source"],
        "courses_considered": len(completed),
    }


def compare_tracks(completed_rows: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
    rows = list(completed_rows or [])
    gen = degree_audit("CSE_GEN", rows)
    ai = degree_audit("CSE_AI", rows)
    return {
        "CSE_GEN": gen,
        "CSE_AI": ai,
        "summary": {
            "CSE_GEN_unsatisfied": gen["unsatisfied_buckets"],
            "CSE_AI_unsatisfied": ai["unsatisfied_buckets"],
            "CSE_AI_bucket_credits_remaining": sum(b["remaining_credits"] for b in ai["buckets"]),
            "CSE_GEN_bucket_credits_remaining": sum(b["remaining_credits"] for b in gen["buckets"]),
        },
    }


# --------------------------------------------------------------------------- #
# Tool: eligibility
# --------------------------------------------------------------------------- #
def check_eligibility(course_code: str, completed_rows: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
    codes = expand_course_codes(course_code)
    course = course_catalog().get(codes[0]) if codes else None
    if not course:
        return {"course_code": course_code, "status": "unknown_course",
                "reason": "Course not found in the course directory."}
    done = _completed_code_set(normalize_completed(completed_rows))
    if set(course["all_codes"]) & done:
        return {"course_code": course["course_code"], "course_name": course["course_name"],
                "status": "already_completed", "reason": "Already on the transcript."}

    graduate_missing = [c for c in course["prerequisite_codes"] if _level(c) >= 500 and c not in done]
    background = [c for c in course["prerequisite_codes"] if _level(c) < 500 and c not in done]
    text_only = course["prerequisite_text"] and not course["prerequisite_codes"]

    if graduate_missing:
        status, reason = "missing_prerequisite", f"Requires {', '.join(graduate_missing)} (not on transcript)."
    elif background or text_only:
        status = "eligible_with_background"
        reason = ("Expects undergraduate background: "
                  + (", ".join(background) if background else course["prerequisite_text"]))
    else:
        status, reason = "eligible", "No unmet prerequisites listed."
    return {
        "course_code": course["course_code"],
        "course_name": course["course_name"],
        "status": status,
        "reason": reason,
        "prerequisite_text": course["prerequisite_text"],
        "terms_offered": course["terms"],
    }


# --------------------------------------------------------------------------- #
# Tool: course recommendation
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _cohort_cached(pack_mtime: float) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    cohort = {str(r["course_code"]): dict(r) for _, r in knowledge_pack.read_csv("course_cohort_stats.csv").iterrows()}
    pairs: dict[str, dict[str, str]] = {}
    for _, r in knowledge_pack.read_csv("course_coenrollment.csv").iterrows():
        pairs.setdefault(str(r["course_a"]), {})[str(r["course_b"])] = str(r["students_band"])
        pairs.setdefault(str(r["course_b"]), {})[str(r["course_a"])] = str(r["students_band"])
    return cohort, pairs


def _cohort_data():
    path = knowledge_pack.pack_path("course_cohort_stats.csv")
    return _cohort_cached(path.stat().st_mtime if path.exists() else 0.0)


@lru_cache(maxsize=1)
def _grade_stats_cached(pack_mtime: float) -> dict[str, dict[str, Any]]:
    """Course-level grade aggregates (k-anonymous; small classes are blank in the pack)."""
    stats: dict[str, dict[str, Any]] = {}
    for _, row in knowledge_pack.read_csv("grades_review.csv").iterrows():
        average = safe_float(row.get("average_grade"))
        if average is None:
            continue
        try:
            dist = json.loads(str(row.get("grade_dist") or "{}"))
        except ValueError:
            dist = {}
        graded = {k: int(v) for k, v in dist.items() if k in GRADE_ORDER}
        total = sum(graded.values())
        share_a = round(sum(graded.get(g, 0) for g in ("A+", "A", "A-")) / total, 2) if total else None
        entry = {"average_grade_points": average, "share_a_range": share_a,
                 "class_size_band": str(row.get("class_size_band") or "")}
        for code in expand_course_codes(row.get("course_codes", "")):
            stats[code] = entry
    return stats


def grade_stats(course_code: str) -> dict[str, Any] | None:
    path = knowledge_pack.pack_path("grades_review.csv")
    stats = _grade_stats_cached(path.stat().st_mtime if path.exists() else 0.0)
    for code in course_catalog().get(course_code, {}).get("all_codes", [course_code]):
        if code in stats:
            return stats[code]
    return None


def _interest_terms(interests: Iterable[str]) -> list[str]:
    terms = []
    for interest in interests or []:
        for token in re.split(r"[,;/]", str(interest).lower()):
            token = token.strip()
            if len(token) >= 2:
                terms.append(token)
    return terms


def recommend_courses(scope: str, completed_rows: Iterable[dict[str, Any]] | None, *,
                      term: str | None = None, interests: Iterable[str] = (),
                      option: str | None = None, limit: int = 8,
                      offered: Iterable[str] | None = None, prefer_grade_safe: bool = False,
                      min_score: float = 0.4, custom_rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """Rank next courses.

    ``offered``: course codes from an uploaded timetable; when given, only these are considered.
    ``prefer_grade_safe``: weight courses where past cohorts earned many A-range grades.
    """
    offered_set = {c for code in (offered or []) for c in expand_course_codes(code)} or None
    audit = degree_audit(scope, completed_rows, option, custom_rules)
    completed = normalize_completed(completed_rows)
    done = _completed_code_set(completed)
    done_bases = {_variant_base(c) for c in done}
    _, membership = apply_custom_rules(scope, custom_rules)
    open_buckets = {b["bucket_code"]: b for b in audit["buckets"] if not b["satisfied"]}
    cohort, pairs = _cohort_data()
    interest_terms = _interest_terms(interests)
    wanted_term = (term or "").strip().title()
    wanted_term = wanted_term if wanted_term in {"Monsoon", "Winter", "Summer"} else ""

    scored = []
    seen_names: set[str] = set()
    for code, course in course_catalog().items():
        if code != course["course_code"] or _level(code) < 500 or set(course["all_codes"]) & done:
            continue
        if {_variant_base(c) for c in course["all_codes"]} & done_bases:
            continue  # a variant of a course already taken or planned
        if offered_set is not None:
            if not set(course["all_codes"]) & offered_set:
                continue
        elif wanted_term and course["terms"] and wanted_term not in course["terms"]:
            continue
        name_key = course["course_name"].lower()
        if name_key in seen_names:
            continue

        reasons, score = [], 0.0
        for bucket_code, bucket in open_buckets.items():
            if set(course["all_codes"]) & membership.get(bucket_code, set()):
                weight = 3.0 if "Core" in bucket["bucket_name"] and "elective" not in bucket["bucket_name"].lower() else 2.0
                score += weight
                reasons.append(f"fills '{bucket['bucket_name']}' ({bucket['remaining_credits']} credits left)")
        haystack = f"{course['course_name']} {course['acronym']}".lower()
        hits = [t for t in interest_terms if re.search(rf"(?<![a-z]){re.escape(t)}", haystack)]
        if hits:
            score += 1.5
            reasons.append(f"matches interest: {', '.join(sorted(set(hits)))}")
        stats = cohort.get(code)
        if stats is not None:
            score += 0.5 * BAND_WEIGHT.get(str(stats.get("mtech_students_band")), 0)
            reasons.append(f"taken by {stats.get('mtech_students_band')} past M.Tech students"
                           + (f", usually in {stats.get('typical_semester')}" if stats.get("typical_semester") else ""))
        together = [c for c in pairs.get(code, {}) if c in done]
        if together:
            score += 0.3
            reasons.append(f"often taken alongside {', '.join(sorted(together)[:2])}")

        grades = grade_stats(code)
        if prefer_grade_safe and grades and grades["share_a_range"] is not None:
            score += grades["share_a_range"]
            if grades["share_a_range"] >= 0.4:
                reasons.append(f"{int(grades['share_a_range'] * 100)}% of past grades in the A range")

        eligibility = check_eligibility(code, completed)
        if eligibility["status"] == "missing_prerequisite":
            score -= 2.5
        if score <= min_score:
            continue
        seen_names.add(name_key)
        scored.append({
            "course_code": code,
            "course_name": course["course_name"],
            "credits": course["credits"],
            "terms_offered": course["terms"],
            "score": round(score, 2),
            "reasons": reasons,
            "eligibility": eligibility["status"],
            "eligibility_reason": eligibility["reason"],
            "past_average_grade_points": grades["average_grade_points"] if grades else None,
            "past_share_a_range": grades["share_a_range"] if grades else None,
        })

    scored.sort(key=lambda item: (-item["score"], item["course_code"]))
    return {
        "program_scope": scope,
        "term_filter": "uploaded timetable" if offered_set is not None else (wanted_term or "any"),
        "open_requirements": [b["bucket_name"] for b in open_buckets.values()],
        "recommendations": scored[:limit],
        "method": "Ranked by unmet requirement buckets, stated interests, past M.Tech enrolment "
                  "(k-anonymous bands) and prerequisite status.",
    }


# --------------------------------------------------------------------------- #
# Tool: company and project matching
# --------------------------------------------------------------------------- #
def _marks(value: Any) -> float | None:
    number = safe_float(re.sub(r"[^\d.]", "", str(value or ""))) if value not in (None, "", "N/A") else None
    if number is None:
        return None
    return number * 10 if number <= 10 else number  # CGPA out of 10 -> rough percentage


def match_companies(skills: Iterable[str], *, mtech_cgpa: float | None = None,
                    tenth_marks: Any = None, twelfth_marks: Any = None,
                    interests: Iterable[str] = (), limit: int = 8) -> dict[str, Any]:
    profile = set(extract_skills(list(skills or [])))
    postings = knowledge_pack.read_csv("superset_company_data.csv")
    stats = {company_key(r["company_name"]): str(r["offers_band"])
             for _, r in knowledge_pack.read_csv("company_placement_stats.csv").iterrows()}
    signals: dict[str, list[tuple[str, float]]] = {}
    for _, r in knowledge_pack.read_csv("company_skill_signals.csv").iterrows():
        signals.setdefault(company_key(r["company_name"]), []).append(
            (str(r["skill"]), safe_float(r["share_of_placed_students"]) or 0.0))
    interest_terms = _interest_terms(interests)
    tenth, twelfth = _marks(tenth_marks), _marks(twelfth_marks)

    results = []
    for _, row in postings.iterrows():
        company = str(row.get("Company Name", "")).strip()
        role = str(row.get("Role", "")).strip()
        if not company:
            continue
        key = company_key(company)
        required = set(extract_skills(f"{role}, {row.get('Pre-requisite (if any)', '')}"))
        valued = {skill for skill, share in signals.get(key, []) if share >= 0.5}
        wanted = required | valued
        matched = sorted(profile & wanted)
        missing = sorted(wanted - profile)

        # Coverage of what the company asks for, damped when it asks for very little
        # (one matched skill out of one is weaker evidence than four out of five).
        coverage = (len(matched) / len(wanted)) if wanted else 0.0
        depth = min(len(matched), 3) / 3
        score = 0.6 * coverage + 0.4 * depth
        role_hits = [t for t in interest_terms if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", role.lower())]
        if role_hits:
            score += 0.2

        blockers = []
        min_cgpa = safe_float(row.get("Mtech Requirement (CGPA)"))
        if min_cgpa and mtech_cgpa is not None and mtech_cgpa < min_cgpa:
            blockers.append(f"M.Tech CGPA {mtech_cgpa} below required {min_cgpa}")
        min_10 = safe_float(row.get("10th Requirement"))
        if min_10 and tenth is not None and tenth < min_10:
            blockers.append(f"10th marks below required {min_10}")
        min_12 = safe_float(row.get("12th Requirement"))
        if min_12 and twelfth is not None and twelfth < min_12:
            blockers.append(f"12th marks below required {min_12}")
        if blockers:
            score *= 0.3

        results.append({
            "company_name": company,
            "role": role,
            "location": str(row.get("Location", "")).strip(),
            "offer_type": str(row.get("Offer type ( Intern/ FT/ Intern+FT)", "")).strip(),
            "ctc_lpa": extract_numeric_ctc(row.get("Package Offered (CTC / pm)", "")),
            "min_mtech_cgpa": min_cgpa,
            "match_score": round(score, 2),
            "matched_skills": matched,
            "missing_skills": missing,
            "eligibility_blockers": blockers,
            "past_offers_band": stats.get(key, "no IIITD offers recorded"),
            "evidence": "posting requirements" + (" + skills common among placed IIITD students" if valued else ""),
        })

    results.sort(key=lambda item: (-item["match_score"], item["company_name"]))
    top = [r for r in results if r["match_score"] > 0][:limit]
    skill_gaps: dict[str, int] = {}
    for r in top:
        for skill in r["missing_skills"]:
            skill_gaps[skill] = skill_gaps.get(skill, 0) + 1
    return {
        "profile_skills": sorted(profile),
        "matches": top,
        "most_common_gaps": [s for s, _ in sorted(skill_gaps.items(), key=lambda kv: (-kv[1], kv[0]))[:6]],
        "postings_considered": len(results),
        "method": "Overlap between canonical resume skills and skills named in each posting, plus skills "
                  "held by at least half of placed IIITD students at that company (k-anonymous).",
    }


def match_projects(skills: Iterable[str], completed_rows: Iterable[dict[str, Any]] | None = None, *,
                   interests: Iterable[str] = (), project_type: str | None = None,
                   limit: int = 6) -> dict[str, Any]:
    profile = set(extract_skills(list(skills or [])))
    done = _completed_code_set(normalize_completed(completed_rows))
    interest_terms = _interest_terms(interests)
    results = []
    seen_titles: set[str] = set()
    for _, row in knowledge_pack.read_csv("project_list.csv").iterrows():
        title = str(row.get("Project Title", "")).strip()
        if not title or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())
        kind = str(row.get("Project Type", "")).strip()
        if project_type and project_type.lower() not in kind.lower():
            continue
        needed = set(extract_skills(row.get("Technical Skills", "")))
        required_courses = expand_course_codes(row.get("Prequisite Course", ""))
        matched = sorted(profile & needed)
        score = len(matched) / len(needed) if needed else 0.1
        text = f"{title} {row.get('Problem Statement', '')}".lower()
        hits = [t for t in interest_terms if t in text]
        if hits:
            score += 0.4
        missing_courses = [c for c in required_courses if c not in done]
        if missing_courses:
            score *= 0.6
        if score <= 0.1:
            continue
        results.append({
            "project_title": title,
            "project_type": kind,
            "professor": str(row.get("Professors Name", "")).strip(),
            "credits": safe_int(row.get("Credits")),
            "match_score": round(score, 2),
            "matched_skills": matched,
            "missing_skills": sorted(needed - profile),
            "missing_prerequisite_courses": missing_courses,
            "min_cgpa": str(row.get("Pre-requisite CGPA", "")).strip(),
            "how_to_apply": str(row.get("Application Process", "")).strip()[:200],
        })
    results.sort(key=lambda item: (-item["match_score"], item["project_title"]))
    return {"matches": results[:limit], "projects_considered": len(results)}


# Canonical skill -> words that appear in faculty research-interest phrases.
_RESEARCH_ALIASES = {
    "nlp": "text speech sentiment dialog multilingual", "llms / genai": "large language models generative",
    "computer vision": "vision image", "deep learning": "deep learning neural networks",
    "machine learning": "machine learning", "reinforcement learning": "reinforcement learning",
    "statistics": "statistics statistical", "data analysis": "data mining analytics",
    "big data": "big data", "databases": "database data management", "security": "security privacy cryptography",
    "computer networks": "networks networking wireless", "distributed systems": "distributed systems cloud",
    "operating systems": "operating systems", "cloud": "cloud computing", "embedded / hardware": "embedded vlsi hardware",
    "data structures & algorithms": "algorithms", "web development": "software engineering web",
}
_STOPWORDS = {"and", "the", "for", "with", "of", "in", "on", "to", "its", "based", "approaches", "systems", "system",
              "methods", "learning", "applications", "analysis", "theory", "design", "data", "computing"}


def _research_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9+-]{2,}", str(text).lower())
    stems = {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words}
    return {w for w in stems if w not in _STOPWORDS}


def match_faculty(skills: Iterable[str] = (), interests: Iterable[str] = (), *, limit: int = 6) -> dict[str, Any]:
    """Faculty whose public research interests overlap the student's interests and skills.

    Reads knowledge_pack/faculty_research.csv (scripts/refresh_public_data.py); returns no matches when
    the file is absent. Interests count double: they are what the student says they want to work on.
    """
    faculty = knowledge_pack.read_csv("faculty_research.csv")
    if faculty.empty:
        return {"matches": [], "faculty_considered": 0}
    interest_phrases = [t for t in _interest_terms(interests) if len(t) >= 3]
    interest_tokens = set().union(*(_research_tokens(t) for t in interest_phrases)) if interest_phrases else set()
    skill_tokens: set[str] = set()
    for skill in extract_skills(list(skills or [])):
        skill_tokens |= _research_tokens(_RESEARCH_ALIASES.get(skill.lower(), skill))
    postings = knowledge_pack.read_csv("project_list.csv")
    posted_by = " ".join(str(v).lower() for v in postings.get("Professors Name", []))
    people = []
    for _, row in faculty.iterrows():
        areas = [a.strip() for a in str(row.get("research_interests") or "").split(";") if a.strip()]
        if areas:
            people.append((row, areas, set().union(*(_research_tokens(a) for a in areas))))
    # Inverse document frequency over faculty: "processing" or "systems" says little, "language" a lot.
    document_frequency: dict[str, int] = {}
    for _, _, tokens in people:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1
    total = max(len(people), 1)
    idf = {t: math.log(total / (1 + n)) for t, n in document_frequency.items()}
    rare = max(3, round(0.06 * total))  # a word used by this many faculty or fewer is distinctive
    # An interest counts when at least half of its words appear in a research area ("natural language
    # processing" must not match "safe languages" on one word); an exact interest phrase counts most.
    interest_sets = [t for t in (_research_tokens(p) for p in interest_phrases) if t]
    skill_phrases = [s.lower() for s in extract_skills(list(skills or [])) if " " in s and not set("/&") & set(s)]
    results = []
    for row, areas, _ in people:
        matched, score = [], 0.0
        for area in areas:
            tokens = _research_tokens(area)
            lowered = area.lower()
            from_interests = set().union(*(tokens & group for group in interest_sets
                                           if 2 * len(tokens & group) >= len(group))) if interest_sets else set()
            from_skills = (tokens & skill_tokens) - from_interests
            shared = from_interests | from_skills
            interest_hit = any(re.search(rf"\b{re.escape(p)}", lowered) for p in interest_phrases
                               if _research_tokens(p))
            skill_hit = any(p in lowered for p in skill_phrases)
            distinctive = any(document_frequency.get(t, 0) <= rare for t in shared)
            if not (interest_hit or skill_hit or distinctive or len(shared) >= 2):
                continue
            matched.append(area)
            score += (4.0 * interest_hit + 1.0 * skill_hit + sum(2 * idf.get(t, 0) for t in from_interests)
                      + sum(idf.get(t, 0) for t in from_skills))
        if not matched:
            continue
        name = str(row.get("professor") or "").strip()
        surname = name.split()[-1].lower() if name else ""
        results.append({
            "professor": name,
            "departments": str(row.get("departments") or ""),
            "matched_areas": matched[:4],
            "research_interests": areas[:8],
            "labs": [l.strip() for l in str(row.get("labs") or "").split(";") if l.strip()][:3],
            "profile_url": str(row.get("profile_url") or ""),
            "has_open_postings": bool(surname) and surname in posted_by,
            "match_score": round(score / (len(areas) ** 0.5), 2),
        })
    results.sort(key=lambda item: (-item["match_score"], item["professor"]))
    return {"matches": results[:limit], "faculty_considered": int(len(faculty))}
