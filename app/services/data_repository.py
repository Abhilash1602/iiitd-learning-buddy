import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.academic_rule_registry import get_academic_rule_context
from app.services.course_faiss_retriever import course_faiss_retriever
from app.services.data_normalizer import (
    extract_course_codes,
    extract_numeric_ctc,
    normalize_company_name,
    normalize_course_code,
    normalize_student_roll_number,
    parse_grade_distribution,
    parse_professor_list,
    parse_skill_list,
    safe_float,
    safe_int,
)
from app.services.neo4j_service import neo4j_service


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _read_csv(filename: str) -> pd.DataFrame:
    path = DATA_PROCESSED_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path).fillna("")


def _read_json(filename: str) -> dict[str, Any]:
    path = DATA_PROCESSED_DIR / filename
    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _merge_unique_strings(values: list[str]) -> list[str]:
    merged: list[str] = []
    for value in values:
        value_str = _normalize_text(value)
        if value_str and value_str not in merged:
            merged.append(value_str)
    return merged


def _get_student_roll_number(user_context: dict[str, Any]) -> str:
    return normalize_student_roll_number(user_context.get("student_roll_number", ""))


def _get_requested_term(query_context: dict[str, Any]) -> str:
    return _normalize_text(query_context.get("requested_term", "")).lower()


def _query_requires_academic_context(query_context: dict[str, Any]) -> bool:
    intent = _normalize_text(query_context.get("intent", "general_query"))
    return bool(
        query_context.get("requires_academic_analysis", False)
        or query_context.get("needs_course_catalog", False)
        or query_context.get("needs_bucket_reasoning", False)
        or query_context.get("needs_student_history", False)
        or intent in {"academic_query", "mixed_query", "pathway_query"}
    )


def _query_requires_career_context(query_context: dict[str, Any]) -> bool:
    intent = _normalize_text(query_context.get("intent", "general_query"))
    return bool(
        query_context.get("requires_career_analysis", False)
        or query_context.get("requires_pathway_generation", False)
        or intent in {"career_query", "pathway_query", "mixed_query"}
    )


def _query_requires_project_context(query_context: dict[str, Any]) -> bool:
    intent = _normalize_text(query_context.get("intent", "general_query"))
    query_text = _normalize_text(
        query_context.get("normalized_query") or query_context.get("user_query", "")
    ).lower()

    return bool(
        query_context.get("requires_pathway_generation", False)
        or intent in {"pathway_query", "mixed_query", "career_query"}
        or "project" in query_text
        or "research" in query_text
        or "nlp" in query_text
        or "ai" in query_text
    )


def _query_requires_profile_graph_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> bool:
    retrieval_plan = query_context.get("neo4j_retrieval_plan", {})
    if not isinstance(retrieval_plan, dict):
        retrieval_plan = {}

    has_uploaded_profile_docs = bool(user_context.get("resume_structured")) or bool(
        user_context.get("transcript_structured")
    )

    query_mode = _normalize_text(query_context.get("query_mode", ""))
    doc_driven_student_specific_query = has_uploaded_profile_docs and (
        query_mode == "student_specific_planning"
        or query_context.get("requires_pathway_generation", False)
        or query_context.get("requires_career_analysis", False)
    )

    return bool(
        retrieval_plan.get("fetch_student_subgraph", False)
        or query_context.get("needs_student_history", False)
        or query_context.get("requires_academic_analysis", False)
        or doc_driven_student_specific_query
    )


def _term_matches(requested_term: str, course_term: str) -> bool:
    requested = _normalize_text(requested_term).lower()
    offered = _normalize_text(course_term).lower()

    if not requested or requested == "unknown":
        return True
    if not offered:
        return True

    return requested in offered


def _dedupe_course_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for row in records:
        if not isinstance(row, dict):
            continue

        course_code = normalize_course_code(row.get("course_code", ""))
        if not course_code:
            continue

        semester = _normalize_text(row.get("semester", ""))
        grade = _normalize_text(row.get("grade", ""))
        source = _normalize_text(row.get("source", ""))

        key = (course_code, semester, grade, source)
        if key in seen:
            continue

        seen.add(key)
        deduped.append(
            {
                **row,
                "course_code": course_code,
                "course_name": _normalize_text(row.get("course_name", "")),
                "grade": grade.upper(),
                "semester": semester,
                "mapped_term": _normalize_text(row.get("mapped_term", semester)),
            }
        )

    return deduped


def _get_course_codes_from_records(records: list[dict[str, Any]]) -> list[str]:
    codes: list[str] = []
    seen = set()

    for row in records:
        if not isinstance(row, dict):
            continue

        code = normalize_course_code(row.get("course_code", ""))
        if not code or code in seen:
            continue

        seen.add(code)
        codes.append(code)

    return codes


def _merge_course_search_candidates(
    course_catalog_subset: list[dict[str, Any]],
    graph_course_context: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen_codes: set[str] = set()

    for row in [*course_catalog_subset, *graph_course_context]:
        if not isinstance(row, dict):
            continue

        course_code = normalize_course_code(row.get("course_code", ""))
        course_name = _normalize_text(row.get("course_name", ""))
        dedupe_key = course_code or course_name.lower()
        if not dedupe_key or dedupe_key in seen_codes:
            continue

        seen_codes.add(dedupe_key)
        merged.append(
            {
                "course_code": course_code,
                "course_name": course_name,
                "course_acronym": _normalize_text(row.get("course_acronym", "")),
                "credits": safe_int(row.get("credits")),
                "term": _normalize_text(row.get("term", "")),
                "prerequisites_text": _normalize_text(
                    row.get("prerequisites_text", "")
                ),
                "preferable_prerequisites_text": _normalize_text(
                    row.get("preferable_prerequisites_text", "")
                ),
                "professors": (
                    row.get("professors", [])
                    if isinstance(row.get("professors", []), list)
                    else []
                ),
                "source": _normalize_text(row.get("source", "")),
            }
        )

    return merged


def _get_transcript_course_records(user_context: dict[str, Any]) -> list[dict[str, Any]]:
    transcript_rows = user_context.get("transcript_structured", [])
    if not isinstance(transcript_rows, list):
        return []

    normalized_rows: list[dict[str, Any]] = []
    for row in transcript_rows:
        if not isinstance(row, dict):
            continue

        course_code = normalize_course_code(row.get("course_code", ""))
        if not course_code:
            continue

        normalized_rows.append(
            {
                "student_roll_number": _get_student_roll_number(user_context),
                "course_code": course_code,
                "course_name": _normalize_text(row.get("course_name", "")),
                "grade": _normalize_text(row.get("grade", "")).upper(),
                "credits": safe_int(row.get("credits")),
                "semester": _normalize_text(row.get("semester", "")),
                "mapped_term": _normalize_text(row.get("semester", "")),
                "numeric_grade_weight": None,
                "source": "uploaded_transcript",
            }
        )

    return _dedupe_course_records(normalized_rows)


def _get_graph_profile_course_records(
    graph_profile: dict[str, Any],
    student_roll_number: str,
) -> list[dict[str, Any]]:
    course_rows = graph_profile.get("courses", [])
    if not isinstance(course_rows, list):
        return []

    normalized_rows: list[dict[str, Any]] = []
    for row in course_rows:
        if not isinstance(row, dict):
            continue

        course_code = normalize_course_code(row.get("course_code", ""))
        if not course_code:
            continue

        normalized_rows.append(
            {
                "student_roll_number": student_roll_number,
                "course_code": course_code,
                "course_name": _normalize_text(row.get("course_name", "")),
                "grade": _normalize_text(row.get("grade", "")).upper(),
                "credits": safe_int(row.get("credits")),
                "semester": _normalize_text(row.get("semester", "")),
                "mapped_term": _normalize_text(row.get("semester", "")),
                "numeric_grade_weight": safe_float(row.get("numeric_weight")),
                "source": "graph_student_profile",
            }
        )

    return _dedupe_course_records(normalized_rows)


def _collect_skills_from_resume_blob(resume_blob: dict[str, Any]) -> list[str]:
    if not isinstance(resume_blob, dict):
        return []

    collected: list[str] = []

    explicit_skills = resume_blob.get("skills", [])
    if isinstance(explicit_skills, list):
        collected.extend(_normalize_text(skill) for skill in explicit_skills)

    for work_item in resume_blob.get("work_experience", []):
        if not isinstance(work_item, dict):
            continue

        collected.extend(parse_skill_list(work_item.get("role", "")))
        collected.extend(parse_skill_list(work_item.get("company", "")))
        collected.extend(parse_skill_list(work_item.get("description", "")))

    for project in resume_blob.get("projects", []):
        if not isinstance(project, dict):
            continue

        collected.extend(parse_skill_list(project.get("name", "")))
        collected.extend(parse_skill_list(project.get("title", "")))
        collected.extend(parse_skill_list(project.get("description", "")))
        collected.extend(parse_skill_list(project.get("summary", "")))

    return _merge_unique_strings(collected)


def _get_graph_profile_skills(graph_profile: dict[str, Any]) -> list[str]:
    skills = graph_profile.get("skills", [])
    if not isinstance(skills, list):
        return []
    return _merge_unique_strings([_normalize_text(skill) for skill in skills])


def _get_query_signal_skills(query_context: dict[str, Any]) -> list[str]:
    query_text = _normalize_text(
        query_context.get("normalized_query") or query_context.get("user_query", "")
    ).lower()
    program_scope = _normalize_text(query_context.get("program_scope", ""))

    hints: list[str] = []

    if "ai" in query_text or "artificial intelligence" in query_text:
        hints.extend(["artificial intelligence", "machine learning"])

    if "machine learning" in query_text or re.search(r"\bml\b", query_text):
        hints.extend(["machine learning"])

    if "nlp" in query_text or "natural language processing" in query_text:
        hints.extend(["natural language processing", "nlp", "machine learning"])

    if "data science" in query_text or "analytics" in query_text:
        hints.extend(["data science", "analytics"])

    if "backend" in query_text:
        hints.extend(["backend", "systems"])

    if "research" in query_text:
        hints.extend(["research"])

    if program_scope == "CSE_AI":
        hints.extend(["artificial intelligence", "machine learning"])

    return _merge_unique_strings(hints)


def _get_evidence_backed_profile_skills(
    user_context: dict[str, Any],
    student_resume_record: dict[str, Any],
    graph_profile: dict[str, Any],
) -> list[str]:
    uploaded_resume_skills = _collect_skills_from_resume_blob(
        user_context.get("resume_structured", {})
    )
    stored_resume_skills = _collect_skills_from_resume_blob(student_resume_record)
    graph_skills = _get_graph_profile_skills(graph_profile)

    return _merge_unique_strings(
        [
            *uploaded_resume_skills,
            *stored_resume_skills,
            *graph_skills,
        ]
    )


def _get_effective_profile_skill_hints(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
    student_resume_record: dict[str, Any],
    graph_profile: dict[str, Any],
) -> list[str]:
    evidence_backed_skills = _get_evidence_backed_profile_skills(
        user_context=user_context,
        student_resume_record=student_resume_record,
        graph_profile=graph_profile,
    )
    query_signal_skills = _get_query_signal_skills(query_context)

    return _merge_unique_strings(
        [
            *evidence_backed_skills,
            *query_signal_skills,
        ]
    )


def _filter_superset_companies_for_query(
    companies: list[dict[str, Any]],
    query_context: dict[str, Any],
) -> list[dict[str, Any]]:
    if not companies:
        return []

    query_text = _normalize_text(
        query_context.get("normalized_query") or query_context.get("user_query", "")
    ).lower()

    ai_keywords = [
        "ai",
        "artificial intelligence",
        "machine learning",
        "ml",
        "nlp",
        "data science",
        "analytics",
    ]

    if not any(keyword in query_text for keyword in ai_keywords):
        return companies

    filtered: list[dict[str, Any]] = []
    for row in companies:
        role = _normalize_text(row.get("role", "")).lower()
        prereq = _normalize_text(row.get("pre_requisite", "")).lower()
        company_name = _normalize_text(row.get("company_name", "")).lower()

        if any(
            keyword in role or keyword in prereq or keyword in company_name
            for keyword in ai_keywords
        ):
            filtered.append(row)

    return filtered or companies


def _filter_projects_for_query(
    projects: list[dict[str, Any]],
    query_context: dict[str, Any],
) -> list[dict[str, Any]]:
    if not projects:
        return []

    query_text = _normalize_text(
        query_context.get("normalized_query") or query_context.get("user_query", "")
    ).lower()

    keywords: list[str] = []
    if "nlp" in query_text:
        keywords.extend(["nlp", "natural language processing", "text"])
    if "ai" in query_text or "machine learning" in query_text or re.search(r"\bml\b", query_text):
        keywords.extend(["ai", "machine learning", "ml", "deep learning"])
    if "research" in query_text:
        keywords.extend(["research"])

    if not keywords:
        return projects

    filtered: list[dict[str, Any]] = []
    for row in projects:
        haystack = " ".join(
            [
                _normalize_text(row.get("project_title", "")),
                _normalize_text(row.get("project_type", "")),
                _normalize_text(row.get("problem_statement", "")),
                " ".join(row.get("skills", []))
                if isinstance(row.get("skills", []), list)
                else "",
            ]
        ).lower()

        if any(keyword in haystack for keyword in keywords):
            filtered.append(row)

    return filtered or projects


def load_profile_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    student_roll_number = _get_student_roll_number(user_context)
    master_resumes = _read_json("master_resumes.json")

    student_resume_record: dict[str, Any] = {}
    if student_roll_number and student_roll_number in master_resumes:
        raw = master_resumes.get(student_roll_number, {})
        if isinstance(raw, dict):
            student_resume_record = {
                "student_roll_number": student_roll_number,
                "hometown": _normalize_text(raw.get("hometown", "")),
                "gate_rank": _normalize_text(raw.get("gate_rank", "")),
                "tenth": raw.get("10th", {}) if isinstance(raw.get("10th", {}), dict) else {},
                "twelfth": raw.get("12th", {}) if isinstance(raw.get("12th", {}), dict) else {},
                "work_experience": raw.get("work_experience", [])
                if isinstance(raw.get("work_experience", []), list)
                else [],
                "projects": raw.get("projects", [])
                if isinstance(raw.get("projects", []), list)
                else [],
                "skills": raw.get("skills", [])
                if isinstance(raw.get("skills", []), list)
                else [],
                "source": "processed_master_resumes_json",
            }

    graph_profile = {}
    if student_roll_number and _query_requires_profile_graph_context(
        query_context=query_context,
        user_context=user_context,
    ):
        graph_profile = neo4j_service.get_student_graph_profile(student_roll_number)

    return {
        "student_resume_record": student_resume_record,
        "graph_profile_context": graph_profile,
    }


def load_academic_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
    graph_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    student_roll_number = _get_student_roll_number(user_context)
    graph_profile = graph_profile or {}

    master_grades_df = _read_csv("master_grades.csv")
    course_directory_df = _read_csv("course_directory.csv")
    grades_review_df = _read_csv("grades_review.csv")

    student_grade_records = _get_transcript_course_records(user_context)

    if not master_grades_df.empty and student_roll_number:
        filtered = master_grades_df[
            master_grades_df["Roll_Number"].astype(str).str.upper().str.strip()
            == student_roll_number
        ]

        for _, row in filtered.iterrows():
            course_code = normalize_course_code(row.get("Course_Code", ""))
            if not course_code:
                continue

            student_grade_records.append(
                {
                    "student_roll_number": student_roll_number,
                    "course_code": course_code,
                    "course_name": _normalize_text(row.get("Course_Name", "")),
                    "grade": _normalize_text(row.get("Grade", "")).upper(),
                    "credits": safe_int(row.get("Credits")),
                    "semester": _normalize_text(row.get("Semester", "")),
                    "mapped_term": _normalize_text(row.get("Semester", "")),
                    "numeric_grade_weight": None,
                    "source": "processed_master_grades",
                }
            )

    student_grade_records.extend(
        _get_graph_profile_course_records(graph_profile, student_roll_number)
    )
    student_grade_records = _dedupe_course_records(student_grade_records)

    all_known_completed_course_codes = _get_course_codes_from_records(student_grade_records)

    requested_term = _get_requested_term(query_context)
    course_catalog_subset: list[dict[str, Any]] = []
    if not course_directory_df.empty:
        for _, row in course_directory_df.iterrows():
            course_code = normalize_course_code(row.get("Course Code", ""))
            if not course_code:
                continue

            course_row = {
                "course_code": course_code,
                "course_name": _normalize_text(row.get("Course Name", "")),
                "course_acronym": _normalize_text(row.get("Course Acronym", "")),
                "credits": safe_int(row.get("Credits")),
                "term": _normalize_text(row.get("Term", "")),
                "prerequisites_text": _normalize_text(row.get("Prerequisites", "")),
                "preferable_prerequisites_text": _normalize_text(
                    row.get("Preferable Prerequisites", "")
                ),
                "prerequisite_course_codes": extract_course_codes(
                    row.get("Prerequisites", "")
                ),
                "preferable_prerequisite_course_codes": extract_course_codes(
                    row.get("Preferable Prerequisites", "")
                ),
                "professors": parse_professor_list(row.get("Professors", "")),
                "source": "processed_course_directory",
            }

            if not _term_matches(requested_term, course_row["term"]):
                continue

            course_catalog_subset.append(course_row)

    course_grade_reviews: list[dict[str, Any]] = []
    if not grades_review_df.empty:
        course_catalog_codes = {
            normalize_course_code(row.get("course_code", ""))
            for row in course_catalog_subset
            if isinstance(row, dict)
        }

        for _, row in grades_review_df.iterrows():
            course_code = normalize_course_code(row.get("course_codes", ""))
            if not course_code:
                continue

            if course_catalog_codes and course_code not in course_catalog_codes:
                continue

            course_grade_reviews.append(
                {
                    "course_code": course_code,
                    "average_grade": safe_float(row.get("average_grade")),
                    "grade_distribution": parse_grade_distribution(row.get("grade_dist", "")),
                    "remarks": _normalize_text(row.get("remarks", "")),
                    "source": "processed_grades_review",
                }
            )

    graph_course_context: list[dict[str, Any]] = []
    graph_program_rule_context: dict[str, Any] = {}
    if _query_requires_academic_context(query_context):
        graph_course_context = neo4j_service.get_course_recommendation_context(
            completed_course_codes=all_known_completed_course_codes
        )
        graph_program_rule_context = neo4j_service.get_program_rule_context(
            _normalize_text(query_context.get("program_scope", "UNKNOWN")) or "UNKNOWN"
        )

    academic_rule_context = get_academic_rule_context(
        query_context=query_context,
        user_context=user_context,
        course_catalog_subset=course_catalog_subset,
        neo4j_rule_context=graph_program_rule_context,
    )

    semantic_course_matches: list[dict[str, Any]] = []
    if query_context.get("use_faiss_course_retrieval", False):
        semantic_course_matches = course_faiss_retriever.search_courses(
            query=_normalize_text(
                query_context.get("normalized_query")
                or query_context.get("user_query", "")
            ),
            course_rows=_merge_course_search_candidates(
                course_catalog_subset=course_catalog_subset,
                graph_course_context=graph_course_context,
            ),
            academic_rule_context=academic_rule_context,
            top_k=8,
            program_scope=_normalize_text(query_context.get("program_scope", "")),
            requested_term=requested_term,
        )

    return {
        "student_grade_records": student_grade_records,
        "course_catalog_subset": course_catalog_subset,
        "course_grade_reviews": course_grade_reviews,
        "graph_course_context": graph_course_context,
        "graph_program_rule_context": graph_program_rule_context,
        "academic_rule_context": academic_rule_context,
        "semantic_course_matches": semantic_course_matches,
    }


def load_career_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
    student_resume_record: dict[str, Any] | None = None,
    graph_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    student_roll_number = _get_student_roll_number(user_context)
    student_resume_record = student_resume_record or {}
    graph_profile = graph_profile or {}

    evidence_backed_profile_skills = _get_evidence_backed_profile_skills(
        user_context=user_context,
        student_resume_record=student_resume_record,
        graph_profile=graph_profile,
    )
    query_signal_skills = _get_query_signal_skills(query_context)
    effective_profile_skill_hints = _get_effective_profile_skill_hints(
        query_context=query_context,
        user_context=user_context,
        student_resume_record=student_resume_record,
        graph_profile=graph_profile,
    )

    placements_df = _read_csv("placements_review.csv")
    company_df = _read_csv("superset_company_data.csv")

    placement_records_subset: list[dict[str, Any]] = []
    if not placements_df.empty and student_roll_number:
        filtered = placements_df[
            placements_df["Rolno."].astype(str).str.upper().str.strip()
            == student_roll_number
        ]

        for _, row in filtered.iterrows():
            company_name = normalize_company_name(row.get("company_name", ""))
            if not company_name:
                continue

            placement_records_subset.append(
                {
                    "student_roll_number": normalize_student_roll_number(
                        row.get("Rolno.", "")
                    ),
                    "company_name": company_name,
                    "offer_date": _normalize_text(row.get("Offer_Date", "")),
                    "source": "processed_placements_review",
                }
            )

    superset_company_subset: list[dict[str, Any]] = []
    if not company_df.empty:
        for _, row in company_df.iterrows():
            company_name = normalize_company_name(row.get("Company Name", ""))
            if not company_name:
                continue

            superset_company_subset.append(
                {
                    "company_name": company_name,
                    "role": _normalize_text(row.get("Role", "")),
                    "location": _normalize_text(row.get("Location", "")),
                    "date": _normalize_text(row.get("Date ", "")),
                    "ctc_lpa": extract_numeric_ctc(
                        row.get("Package Offered (CTC / pm)", "")
                    ),
                    "offer_type": _normalize_text(
                        row.get("Offer type ( Intern/ FT/ Intern+FT)", "")
                    ),
                    "tenth_requirement": safe_float(row.get("10th Requirement")),
                    "twelfth_requirement": safe_float(row.get("12th Requirement")),
                    "bachelors_requirement_cgpa": _normalize_text(
                        row.get("Bachelors Requirement (CGPA)", "")
                    ),
                    "mtech_requirement_cgpa": safe_float(
                        row.get("Mtech Requirement (CGPA)")
                    ),
                    "pre_requisite": _normalize_text(
                        row.get("Pre-requisite (if any)", "")
                    ),
                    "process_completed": _normalize_text(
                        row.get("Process Completed (Yes /No)", "")
                    ),
                    "source": "processed_superset_company_data",
                }
            )

    superset_company_subset = _filter_superset_companies_for_query(
        superset_company_subset,
        query_context,
    )

    graph_company_matches: list[dict[str, Any]] = []
    if _query_requires_career_context(query_context) and evidence_backed_profile_skills:
        graph_company_matches = neo4j_service.get_company_matches_for_skills(
            evidence_backed_profile_skills
        )

    return {
        "placement_records_subset": placement_records_subset,
        "superset_company_subset": superset_company_subset,
        "graph_company_matches": graph_company_matches,
        "profile_evidence_skills": evidence_backed_profile_skills,
        "query_signal_skills": query_signal_skills,
        "effective_profile_skill_hints": effective_profile_skill_hints,
    }


def load_project_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
    student_resume_record: dict[str, Any] | None = None,
    graph_profile: dict[str, Any] | None = None,
    academic_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    project_df = _read_csv("project_list.csv")
    student_resume_record = student_resume_record or {}
    graph_profile = graph_profile or {}
    academic_context = academic_context or {}

    evidence_backed_profile_skills = _get_evidence_backed_profile_skills(
        user_context=user_context,
        student_resume_record=student_resume_record,
        graph_profile=graph_profile,
    )
    query_signal_skills = _get_query_signal_skills(query_context)
    effective_profile_skill_hints = _get_effective_profile_skill_hints(
        query_context=query_context,
        user_context=user_context,
        student_resume_record=student_resume_record,
        graph_profile=graph_profile,
    )

    transcript_course_codes = _get_course_codes_from_records(
        _get_transcript_course_records(user_context)
    )
    graph_course_codes = _get_course_codes_from_records(
        _get_graph_profile_course_records(
            graph_profile,
            _get_student_roll_number(user_context),
        )
    )
    academic_context_course_codes = _get_course_codes_from_records(
        academic_context.get("student_grade_records", [])
        if isinstance(academic_context.get("student_grade_records", []), list)
        else []
    )

    effective_completed_course_codes = _merge_unique_strings(
        [
            *transcript_course_codes,
            *graph_course_codes,
            *academic_context_course_codes,
        ]
    )

    project_opportunities_subset: list[dict[str, Any]] = []
    if not project_df.empty:
        for index, row in project_df.iterrows():
            title = _normalize_text(row.get("Project Title", ""))
            if not title:
                continue

            project_opportunities_subset.append(
                {
                    "project_id": f"project_{index + 1}",
                    "project_title": title,
                    "project_type": _normalize_text(row.get("Project Type", "")),
                    "problem_statement": _normalize_text(
                        row.get("Problem Statement", "")
                    ),
                    "application_process": _normalize_text(
                        row.get("Application Process", "")
                    ),
                    "pre_requisite_cgpa": _normalize_text(
                        row.get("Pre-requisite CGPA", "")
                    ),
                    "project_outcome": _normalize_text(row.get("Project Outcome", "")),
                    "credits": safe_int(row.get("Credits")),
                    "professors": parse_professor_list(row.get("Professors Name", "")),
                    "skills": parse_skill_list(row.get("Technical Skills", "")),
                    "required_course_codes": extract_course_codes(
                        row.get("Prequisite Course", "")
                    ),
                    "source": "processed_project_list",
                }
            )

    project_opportunities_subset = _filter_projects_for_query(
        project_opportunities_subset,
        query_context,
    )

    graph_project_matches: list[dict[str, Any]] = []
    if _query_requires_project_context(query_context) and (
        evidence_backed_profile_skills or effective_completed_course_codes
    ):
        graph_project_matches = neo4j_service.get_project_matches_for_profile(
            skills=evidence_backed_profile_skills,
            completed_course_codes=effective_completed_course_codes,
        )

    return {
        "project_opportunities_subset": project_opportunities_subset,
        "graph_project_matches": graph_project_matches,
        "profile_evidence_skills": evidence_backed_profile_skills,
        "query_signal_skills": query_signal_skills,
        "effective_profile_skill_hints": effective_profile_skill_hints,
        "completed_course_codes_for_matching": effective_completed_course_codes,
    }


def load_institutional_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    profile_context = load_profile_context(query_context, user_context)
    academic_context = load_academic_context(
        query_context,
        user_context,
        graph_profile=profile_context.get("graph_profile_context", {}),
    )
    career_context = load_career_context(
        query_context,
        user_context,
        student_resume_record=profile_context.get("student_resume_record", {}),
        graph_profile=profile_context.get("graph_profile_context", {}),
    )
    project_context = load_project_context(
        query_context,
        user_context,
        student_resume_record=profile_context.get("student_resume_record", {}),
        graph_profile=profile_context.get("graph_profile_context", {}),
        academic_context=academic_context,
    )

    return {
        "student_grade_records": academic_context.get("student_grade_records", []),
        "student_resume_record": profile_context.get("student_resume_record", {}),
        "course_catalog_subset": academic_context.get("course_catalog_subset", []),
        "course_grade_reviews": academic_context.get("course_grade_reviews", []),
        "academic_rule_context": academic_context.get("academic_rule_context", {}),
        "graph_program_rule_context": academic_context.get(
            "graph_program_rule_context", {}
        ),
        "semantic_course_matches": academic_context.get("semantic_course_matches", []),
        "placement_records_subset": career_context.get("placement_records_subset", []),
        "superset_company_subset": career_context.get("superset_company_subset", []),
        "project_opportunities_subset": project_context.get(
            "project_opportunities_subset", []
        ),
        "graph_course_context": academic_context.get("graph_course_context", []),
        "graph_profile_context": profile_context.get("graph_profile_context", {}),
        "graph_company_matches": career_context.get("graph_company_matches", []),
        "graph_project_matches": project_context.get("graph_project_matches", []),
        "profile_evidence_skills": career_context.get("profile_evidence_skills", []),
        "query_signal_skills": career_context.get("query_signal_skills", []),
        "effective_profile_skill_hints": career_context.get(
            "effective_profile_skill_hints", []
        ),
        "project_profile_evidence_skills": project_context.get(
            "profile_evidence_skills", []
        ),
        "project_query_signal_skills": project_context.get(
            "query_signal_skills", []
        ),
        "completed_course_codes_for_matching": project_context.get(
            "completed_course_codes_for_matching", []
        ),
    }
