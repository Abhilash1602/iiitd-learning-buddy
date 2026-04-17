import json
from pathlib import Path
from typing import Any

import pandas as pd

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


def _get_student_roll_number(user_context: dict[str, Any]) -> str:
    return normalize_student_roll_number(user_context.get("student_roll_number", ""))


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
                "course_name": str(row.get("course_name", "")).strip(),
                "grade": str(row.get("grade", "")).strip().upper(),
                "credits": safe_int(row.get("credits")),
                "semester": str(row.get("semester", "")).strip(),
                "mapped_term": str(row.get("semester", "")).strip(),
                "numeric_grade_weight": None,
                "source": "uploaded_transcript",
            }
        )

    return normalized_rows


def _get_transcript_course_codes(user_context: dict[str, Any]) -> list[str]:
    rows = _get_transcript_course_records(user_context)

    course_codes: list[str] = []
    seen = set()

    for row in rows:
        code = normalize_course_code(row.get("course_code", ""))
        if not code or code in seen:
            continue
        seen.add(code)
        course_codes.append(code)

    return course_codes


def _get_resume_skills(user_context: dict[str, Any]) -> list[str]:
    resume_structured = user_context.get("resume_structured", {})
    if not isinstance(resume_structured, dict):
        return []

    collected: list[str] = []
    seen = set()

    for work_item in resume_structured.get("work_experience", []):
        if not isinstance(work_item, dict):
            continue
        for token in parse_skill_list(work_item.get("role", "")):
            if token not in seen:
                seen.add(token)
                collected.append(token)

    for project in resume_structured.get("projects", []):
        if not isinstance(project, dict):
            continue

        for token in parse_skill_list(project.get("name", "")):
            if token not in seen:
                seen.add(token)
                collected.append(token)

        for token in parse_skill_list(project.get("description", "")):
            if token not in seen:
                seen.add(token)
                collected.append(token)

    return collected


def load_academic_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    student_roll_number = _get_student_roll_number(user_context)

    master_grades_df = _read_csv("master_grades.csv")
    course_directory_df = _read_csv("course_directory.csv")
    grades_review_df = _read_csv("grades_review.csv")

    student_grade_records = _get_transcript_course_records(user_context)

    if not master_grades_df.empty and student_roll_number:
        filtered = master_grades_df[
            master_grades_df["Roll_Number"].astype(str).str.upper().str.strip() == student_roll_number
        ]

        for _, row in filtered.iterrows():
            course_code = normalize_course_code(row.get("Course_Code", ""))
            if not course_code:
                continue

            student_grade_records.append(
                {
                    "student_roll_number": student_roll_number,
                    "course_code": course_code,
                    "course_name": str(row.get("Course_Name", "")).strip(),
                    "grade": str(row.get("Grade", "")).strip().upper(),
                    "credits": safe_int(row.get("Credits")),
                    "semester": str(row.get("Semester", "")).strip(),
                    "mapped_term": str(row.get("Semester", "")).strip(),
                    "numeric_grade_weight": None,
                    "source": "processed_master_grades",
                }
            )

    transcript_course_codes = set(_get_transcript_course_codes(user_context))
    student_course_codes = {
        normalize_course_code(row.get("course_code", ""))
        for row in student_grade_records
        if row.get("course_code")
    }

    all_known_completed_course_codes = sorted(
        code for code in (transcript_course_codes | student_course_codes) if code
    )

    course_catalog_subset: list[dict[str, Any]] = []
    if not course_directory_df.empty:
        for _, row in course_directory_df.iterrows():
            course_code = normalize_course_code(row.get("Course Code", ""))
            if not course_code:
                continue

            course_catalog_subset.append(
                {
                    "course_code": course_code,
                    "course_name": str(row.get("Course Name", "")).strip(),
                    "course_acronym": str(row.get("Course Acronym", "")).strip(),
                    "credits": safe_int(row.get("Credits")),
                    "term": str(row.get("Term", "")).strip(),
                    "prerequisites_text": str(row.get("Prerequisites", "")).strip(),
                    "preferable_prerequisites_text": str(
                        row.get("Preferable Prerequisites", "")
                    ).strip(),
                    "prerequisite_course_codes": extract_course_codes(
                        row.get("Prerequisites", "")
                    ),
                    "preferable_prerequisite_course_codes": extract_course_codes(
                        row.get("Preferable Prerequisites", "")
                    ),
                    "professors": parse_professor_list(row.get("Professors", "")),
                    "source": "processed_course_directory",
                }
            )

    course_grade_reviews: list[dict[str, Any]] = []
    if not grades_review_df.empty:
        for _, row in grades_review_df.iterrows():
            course_code = normalize_course_code(row.get("course_codes", ""))
            if not course_code:
                continue

            if all_known_completed_course_codes and course_code not in all_known_completed_course_codes:
                continue

            course_grade_reviews.append(
                {
                    "course_code": course_code,
                    "average_grade": safe_float(row.get("average_grade")),
                    "grade_distribution": parse_grade_distribution(row.get("grade_dist", "")),
                    "remarks": str(row.get("remarks", "")).strip(),
                    "source": "processed_grades_review",
                }
            )

    graph_course_context = neo4j_service.get_course_recommendation_context(
        completed_course_codes=all_known_completed_course_codes
    )

    return {
        "student_grade_records": student_grade_records,
        "course_catalog_subset": course_catalog_subset,
        "course_grade_reviews": course_grade_reviews,
        "graph_course_context": graph_course_context,
    }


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
                "hometown": str(raw.get("hometown", "")).strip(),
                "gate_rank": str(raw.get("gate_rank", "")).strip(),
                "tenth": raw.get("10th", {}) if isinstance(raw.get("10th", {}), dict) else {},
                "twelfth": raw.get("12th", {}) if isinstance(raw.get("12th", {}), dict) else {},
                "work_experience": raw.get("work_experience", [])
                if isinstance(raw.get("work_experience", []), list)
                else [],
                "projects": raw.get("projects", [])
                if isinstance(raw.get("projects", []), list)
                else [],
                "source": "processed_master_resumes_json",
            }

    graph_profile = {}
    if student_roll_number:
        graph_profile = neo4j_service.get_student_graph_profile(student_roll_number)

    return {
        "student_resume_record": student_resume_record,
        "graph_profile_context": graph_profile,
    }


def load_career_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    student_roll_number = _get_student_roll_number(user_context)
    resume_skills = _get_resume_skills(user_context)

    placements_df = _read_csv("placements_review.csv")
    company_df = _read_csv("superset_company_data.csv")

    placement_records_subset: list[dict[str, Any]] = []
    if not placements_df.empty and student_roll_number:
        filtered = placements_df[
            placements_df["Rolno."].astype(str).str.upper().str.strip() == student_roll_number
        ]

        for _, row in filtered.iterrows():
            company_name = normalize_company_name(row.get("company_name", ""))
            if not company_name:
                continue

            placement_records_subset.append(
                {
                    "student_roll_number": normalize_student_roll_number(row.get("Rolno.", "")),
                    "company_name": company_name,
                    "offer_date": str(row.get("Offer_Date", "")).strip(),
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
                    "role": str(row.get("Role", "")).strip(),
                    "location": str(row.get("Location", "")).strip(),
                    "date": str(row.get("Date ", "")).strip(),
                    "ctc_lpa": extract_numeric_ctc(row.get("Package Offered (CTC / pm)", "")),
                    "offer_type": str(
                        row.get("Offer type ( Intern/ FT/ Intern+FT)", "")
                    ).strip(),
                    "tenth_requirement": safe_float(row.get("10th Requirement")),
                    "twelfth_requirement": safe_float(row.get("12th Requirement")),
                    "bachelors_requirement_cgpa": str(
                        row.get("Bachelors Requirement (CGPA)", "")
                    ).strip(),
                    "mtech_requirement_cgpa": safe_float(row.get("Mtech Requirement (CGPA)")),
                    "pre_requisite": str(row.get("Pre-requisite (if any)", "")).strip(),
                    "process_completed": str(
                        row.get("Process Completed (Yes /No)", "")
                    ).strip(),
                    "source": "processed_superset_company_data",
                }
            )

    graph_company_matches = neo4j_service.get_company_matches_for_skills(resume_skills)

    return {
        "placement_records_subset": placement_records_subset,
        "superset_company_subset": superset_company_subset,
        "graph_company_matches": graph_company_matches,
    }


def load_project_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    project_df = _read_csv("project_list.csv")

    transcript_course_codes = _get_transcript_course_codes(user_context)
    resume_skills = _get_resume_skills(user_context)

    project_opportunities_subset: list[dict[str, Any]] = []
    if not project_df.empty:
        for index, row in project_df.iterrows():
            title = str(row.get("Project Title", "")).strip()
            if not title:
                continue

            project_opportunities_subset.append(
                {
                    "project_id": f"project_{index + 1}",
                    "project_title": title,
                    "project_type": str(row.get("Project Type", "")).strip(),
                    "problem_statement": str(row.get("Problem Statement", "")).strip(),
                    "application_process": str(row.get("Application Process", "")).strip(),
                    "pre_requisite_cgpa": str(row.get("Pre-requisite CGPA", "")).strip(),
                    "project_outcome": str(row.get("Project Outcome", "")).strip(),
                    "credits": safe_int(row.get("Credits")),
                    "professors": parse_professor_list(row.get("Professors Name", "")),
                    "skills": parse_skill_list(row.get("Technical Skills", "")),
                    "required_course_codes": extract_course_codes(
                        row.get("Prequisite Course", "")
                    ),
                    "source": "processed_project_list",
                }
            )

    graph_project_matches = neo4j_service.get_project_matches_for_profile(
        skills=resume_skills,
        completed_course_codes=transcript_course_codes,
    )

    return {
        "project_opportunities_subset": project_opportunities_subset,
        "graph_project_matches": graph_project_matches,
    }


def load_institutional_context(
    query_context: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, Any]:
    academic_context = load_academic_context(query_context, user_context)
    profile_context = load_profile_context(query_context, user_context)
    career_context = load_career_context(query_context, user_context)
    project_context = load_project_context(query_context, user_context)

    return {
        "student_grade_records": academic_context.get("student_grade_records", []),
        "student_resume_record": profile_context.get("student_resume_record", {}),
        "course_catalog_subset": academic_context.get("course_catalog_subset", []),
        "course_grade_reviews": academic_context.get("course_grade_reviews", []),
        "placement_records_subset": career_context.get("placement_records_subset", []),
        "superset_company_subset": career_context.get("superset_company_subset", []),
        "project_opportunities_subset": project_context.get("project_opportunities_subset", []),
        "graph_course_context": academic_context.get("graph_course_context", []),
        "graph_profile_context": profile_context.get("graph_profile_context", {}),
        "graph_company_matches": career_context.get("graph_company_matches", []),
        "graph_project_matches": project_context.get("graph_project_matches", []),
    }
