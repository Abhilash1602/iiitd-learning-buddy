"""
Unified Neo4j ingestion for the IIITD learning pathway knowledge graph.

This script reads sanitized student files and processed academic/company/project files,
normalizes the exact CSV headers discovered on the local filesystem, and ingests the
heterogeneous graph into Neo4j using batched UNWIND queries.

Database connection:
- URI: bolt://localhost:7687
- Auth: None
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from neo4j import GraphDatabase

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

RESUMES_CSV_PATH = DATA_DIR / "sanitized" / "master_resumes.csv"
MASTER_GRADES_CSV_PATH = DATA_DIR / "sanitized" / "master_grades.csv"
GRADE_LIST_CSV_PATH = DATA_DIR / "sanitized" / "grade_list.csv"
PLACEMENTS_CSV_PATH = DATA_DIR / "sanitized" / "placements_review.csv"
COURSE_DIRECTORY_CSV_PATH = DATA_DIR / "processed" / "course_directory.csv"
GRADES_REVIEW_CSV_PATH = DATA_DIR / "processed" / "grades_review.csv"
PROJECT_LIST_CSV_PATH = DATA_DIR / "processed" / "project_list.csv"
COMPANY_DATA_CSV_PATH = DATA_DIR / "processed" / "superset_company_data.csv"

NEO4J_URI = "bolt://localhost:7687"
BATCH_SIZE = 500

GRADE_WEIGHTS = {
    "A+": 10,
    "A": 10,
    "A-": 9,
    "B": 8,
    "B-": 7,
    "C": 6,
    "C-": 5,
    "D": 4,
    "F": 2,
    "S": 10,
}


def chunked(items: list[dict[str, Any]], chunk_size: int) -> Iterable[list[dict[str, Any]]]:
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    text = str(value).strip()
    return text == "" or text.lower() in {"na", "n/a", "none", "null", "nan"}


def clean_text(value: Any) -> str | None:
    if is_missing(value):
        return None
    text = str(value).strip()
    return text if text else None


def normalize_rollno(value: Any) -> str:
    text = clean_text(value)
    return text.upper() if text else ""


def normalize_course_code(value: Any) -> str:
    text = clean_text(value)
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r"[\s\-]+", "", text)
    return text


def normalize_professor_name(value: Any) -> str:
    text = clean_text(value)
    return text if text else ""


def to_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    try:
        return float(str(value).strip())
    except Exception:
        return None


def to_int(value: Any) -> int | None:
    if is_missing(value):
        return None
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def extract_numeric_ctc(value: Any) -> float | None:
    """Extract a numeric value from CTC text like '36 LPA', '1.2 Cr', '₹ 25,00,000'."""
    if is_missing(value):
        return None
    text = str(value).strip().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    number = float(match.group(1))
    lowered = text.lower()
    if "cr" in lowered or "crore" in lowered:
        return number * 100.0
    return number


def split_multi_values(value: Any) -> list[str]:
    """Split common multi-value fields on commas, semicolons, slashes, ampersands, and newlines."""
    text = clean_text(value)
    if not text:
        return []
    parts = re.split(r"[,;/\n&]+|\band\b", text, flags=re.IGNORECASE)
    return [part.strip() for part in parts if part.strip()]


def parse_skills(value: Any) -> list[str]:
    skills: list[str] = []
    for item in split_multi_values(value):
        skill = item.lower().strip()
        if skill and skill not in skills:
            skills.append(skill)
    return skills


def parse_professors(value: Any) -> list[str]:
    names: list[str] = []
    for item in split_multi_values(value):
        name = normalize_professor_name(item)
        if name and name not in names:
            names.append(name)
    return names


def parse_numeric_grade_weight(value: Any) -> int | None:
    if is_missing(value):
        return None
    grade = str(value).strip().upper()
    grade = grade.replace(" ", "")
    if grade in GRADE_WEIGHTS:
        return GRADE_WEIGHTS[grade]
    # fallback: support A+, A-, etc. even if mixed case or minor punctuation
    grade = re.sub(r"[^A-Z0-9+\-]", "", grade)
    return GRADE_WEIGHTS.get(grade)


def ensure_required_columns(df: pd.DataFrame, required: list[str], file_label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {file_label}: {missing}. Available: {list(df.columns)}")


def load_csv(path: Path, required_cols: list[str] | None = None, file_label: str | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    if required_cols is not None and file_label is not None:
        ensure_required_columns(df, required_cols, file_label)
    return df


def load_grade_list_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(df, ["Roll No", "SPI", "CPI"], "grade_list.csv")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rollno = normalize_rollno(row.get("Roll No"))
        if not rollno:
            continue
        rows.append(
            {
                "rollno": rollno,
                "spi": to_float(row.get("SPI")),
                "cpi": to_float(row.get("CPI")),
                "status": clean_text(row.get("Status")),
                "gender": clean_text(row.get("M/F")),
            }
        )
    return rows


def load_resume_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(df, ["Roll_Number"], "master_resumes.csv")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rollno = normalize_rollno(row.get("Roll_Number"))
        if not rollno:
            continue
        rows.append(
            {
                "rollno": rollno,
                "hometown": clean_text(row.get("Hometown")),
                "tenth_school": clean_text(row.get("10th_School")),
                "tenth_year": clean_text(row.get("10th_Year")),
                "tenth_marks": to_float(row.get("10th_Marks")),
                "twelfth_school": clean_text(row.get("12th_School")),
                "twelfth_year": clean_text(row.get("12th_Year")),
                "twelfth_marks": to_float(row.get("12th_Marks")),
                "competitive_exam_rank": clean_text(row.get("Competitive_Exam_Rank")),
                "projects_summarized": clean_text(row.get("Projects_Summarized")),
                "technical_skills": parse_skills(row.get("Technical_Skills")),
            }
        )
    return rows


def load_master_grades_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(df, ["Roll_Number", "Course_Code", "Grade", "Semester"], "master_grades.csv")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rollno = normalize_rollno(row.get("Roll_Number"))
        course_code = normalize_course_code(row.get("Course_Code"))
        if not rollno or not course_code:
            continue
        rows.append(
            {
                "rollno": rollno,
                "course_code": course_code,
                "course_name": clean_text(row.get("Course_Name")),
                "grade": clean_text(row.get("Grade")),
                "numeric_weight": parse_numeric_grade_weight(row.get("Grade")),
                "credits": to_int(row.get("Credits")),
                "semester": clean_text(row.get("Semester")),
            }
        )
    return rows


def load_placement_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(df, ["Rolno.", "company_name"], "placements_review.csv")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rollno = normalize_rollno(row.get("Rolno."))
        company_name = clean_text(row.get("company_name"))
        if not rollno or not company_name:
            continue
        rows.append(
            {
                "rollno": rollno,
                "company_name": company_name,
                "offer_date": clean_text(row.get("Offer_Date")),
            }
        )
    return rows


def load_course_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(
        df,
        ["Course Name", "Course Acronym", "Course Code", "Prerequisites", "Professors", "Credits"],
        "course_directory.csv",
    )
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        course_code = normalize_course_code(row.get("Course Code"))
        if not course_code:
            continue

        # Term can appear under inconsistent headers in raw CSV exports. 
        term_value = None
        for key in ("Term", "Term; ", "Credits\tTerm; "):
            if key in row.index:
                term_value = clean_text(row.get(key))
                if term_value:
                    break

        # Fallback: any header containing 'term'
        if not term_value:
            for col in row.index:
                if "term" in str(col).lower():
                    term_value = clean_text(row.get(col))
                    if term_value:
                        break

        rows.append(
            {
                "course_code": course_code,
                "name": clean_text(row.get("Course Name")),
                "acronym": clean_text(row.get("Course Acronym")),
                "prerequisites": clean_text(row.get("Prerequisites")),
                "preferable_prerequisites": clean_text(row.get("Preferable Prerequisites")),
                "credits": to_int(row.get("Credits")),
                "term": term_value,
                "professors": parse_professors(row.get("Professors")),
            }
        )
    return rows


def load_grade_stats_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(df, ["course_codes", "average_grade", "grade_dist"], "grades_review.csv")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        course_code = normalize_course_code(row.get("course_codes"))
        if not course_code:
            continue
        rows.append(
            {
                "course_code": course_code,
                "average_grade": to_float(row.get("average_grade")),
                "grade_dist": clean_text(row.get("grade_dist")),
                "remarks": clean_text(row.get("remarks")),
            }
        )
    return rows


def load_company_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(
        df,
        [
            "Company Name",
            "Role",
            "Package Offered (CTC / pm)",
            "Pre-requisite (if any)",
        ],
        "superset_company_data.csv",
    )
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        company_name = clean_text(row.get("Company Name"))
        if not company_name:
            continue
        rows.append(
            {
                "company_name": company_name,
                "role": clean_text(row.get("Role")),
                "location": clean_text(row.get("Location")),
                "date": clean_text(row.get("Date ")),
                "ctc": extract_numeric_ctc(row.get("Package Offered (CTC / pm)")),
                "offer_type": clean_text(row.get("Offer type ( Intern/ FT/ Intern+FT)")),
                "tenth_requirement": to_float(row.get("10th Requirement")),
                "twelfth_requirement": to_float(row.get("12th Requirement")),
                "bachelors_requirement_cgpa": clean_text(row.get("Bachelors Requirement (CGPA)")),
                "mtech_requirement_cgpa": to_float(row.get("Mtech Requirement (CGPA)")),
                "pre_requisite": clean_text(row.get("Pre-requisite (if any)")),
                "process_completed": clean_text(row.get("Process Completed (Yes /No)")),
            }
        )
    return rows


def load_project_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    ensure_required_columns(
        df,
        ["Professors Name", "Project Type", "Project Title", "Problem Statement", "Technical Skills", "Credits"],
        "project_list.csv",
    )
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        project_title = clean_text(row.get("Project Title"))
        if not project_title:
            continue

        req_course_list: list[str] = []
        req_raw = clean_text(row.get("Prequisite Course"))
        if req_raw and req_raw.upper() not in {"NA", "N/A", "NONE", "NULL", "NAN"}:
            req_course_list = [
                normalize_course_code(token)
                for token in req_raw.split(",")
                if normalize_course_code(token)
            ]

        rows.append(
            {
                "project_title": project_title,
                "project_type": clean_text(row.get("Project Type")),
                "problem_statement": clean_text(row.get("Problem Statement")),
                "credits": to_int(row.get("Credits")),
                "prequisite_course": clean_text(row.get("Prequisite Course")),
                "application_process": clean_text(row.get("Application Process")),
                "pre_requisite_cgpa": clean_text(row.get("Pre-requisite CGPA")),
                "project_outcome": clean_text(row.get("Project Outcome")),
                "professors": parse_professors(row.get("Professors Name")),
                "skills": parse_skills(row.get("Technical Skills")),
                "req_course_list": req_course_list,
            }
        )
    return rows


def ingest_batches(driver: Any, rows: list[dict[str, Any]], query: str, label: str) -> None:
    if not rows:
        print(f"{label}: no valid rows to ingest.")
        return

    total = len(rows)
    done = 0
    print(f"{label}: ingesting {total} rows...")
    with driver.session() as session:
        for batch in chunked(rows, BATCH_SIZE):
            session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
            done += len(batch)
            print(f"{label}: {done}/{total}")
    print(f"{label}: completed.")


def main() -> None:
    required_files = [
        RESUMES_CSV_PATH,
        MASTER_GRADES_CSV_PATH,
        GRADE_LIST_CSV_PATH,
        PLACEMENTS_CSV_PATH,
        COURSE_DIRECTORY_CSV_PATH,
        GRADES_REVIEW_CSV_PATH,
        PROJECT_LIST_CSV_PATH,
        COMPANY_DATA_CSV_PATH,
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")

    print("Loading CSV files...")
    resumes_df = load_csv(RESUMES_CSV_PATH, ["Roll_Number"], "master_resumes.csv")
    master_grades_df = load_csv(MASTER_GRADES_CSV_PATH, ["Roll_Number", "Course_Code", "Grade", "Semester"], "master_grades.csv")
    grade_list_df = load_csv(GRADE_LIST_CSV_PATH, ["Roll No", "SPI", "CPI"], "grade_list.csv")
    placements_df = load_csv(PLACEMENTS_CSV_PATH, ["Rolno.", "company_name"], "placements_review.csv")
    course_df = load_csv(COURSE_DIRECTORY_CSV_PATH, ["Course Name", "Course Acronym", "Course Code", "Prerequisites", "Professors", "Credits"], "course_directory.csv")
    grades_review_df = load_csv(GRADES_REVIEW_CSV_PATH, ["course_codes", "average_grade", "grade_dist"], "grades_review.csv")
    project_df = load_csv(PROJECT_LIST_CSV_PATH, ["Professors Name", "Project Type", "Project Title", "Problem Statement", "Technical Skills", "Credits"], "project_list.csv")
    company_df = load_csv(COMPANY_DATA_CSV_PATH, ["Company Name", "Role", "Package Offered (CTC / pm)", "Pre-requisite (if any)"], "superset_company_data.csv")

    resume_rows = load_resume_rows(resumes_df)
    master_grade_rows = load_master_grades_rows(master_grades_df)
    grade_list_rows = load_grade_list_rows(grade_list_df)
    placement_rows = load_placement_rows(placements_df)
    course_rows = load_course_rows(course_df)
    grade_stats_rows = load_grade_stats_rows(grades_review_df)
    project_rows = load_project_rows(project_df)
    company_rows = load_company_rows(company_df)

    query_students_from_grade_list = """
    UNWIND $rows AS row
    MERGE (s:Student {rollno: row.rollno})
    SET s.spi = coalesce(row.spi, s.spi),
        s.cpi = coalesce(row.cpi, s.cpi),
        s.status = coalesce(row.status, s.status),
        s.gender = coalesce(row.gender, s.gender)
    """

    query_students_from_resumes = """
    UNWIND $rows AS row
    MATCH (s:Student {rollno: row.rollno})
    SET s.hometown = coalesce(row.hometown, s.hometown),
        s.tenth_school = coalesce(row.tenth_school, s.tenth_school),
        s.tenth_year = coalesce(row.tenth_year, s.tenth_year),
        s.tenth_marks = coalesce(row.tenth_marks, s.tenth_marks),
        s.twelfth_school = coalesce(row.twelfth_school, s.twelfth_school),
        s.twelfth_year = coalesce(row.twelfth_year, s.twelfth_year),
        s.twelfth_marks = coalesce(row.twelfth_marks, s.twelfth_marks),
        s.competitive_exam_rank = coalesce(row.competitive_exam_rank, s.competitive_exam_rank),
        s.projects_summarized = coalesce(row.projects_summarized, s.projects_summarized)
    """

    query_student_skills = """
    UNWIND $rows AS row
    MATCH (s:Student {rollno: row.rollno})
    WITH s, row
    UNWIND coalesce(row.technical_skills, []) AS skill_name
    MERGE (sk:Skill {name: skill_name})
    MERGE (s)-[:HAS_SKILL]->(sk)
    """

    query_company_nodes = """
    UNWIND $rows AS row
    MERGE (c:Company {name: row.company_name})
    SET c.role = coalesce(row.role, c.role),
        c.location = coalesce(row.location, c.location),
        c.date = coalesce(row.date, c.date),
        c.ctc = coalesce(row.ctc, c.ctc),
        c.offer_type = coalesce(row.offer_type, c.offer_type),
        c.tenth_requirement = coalesce(row.tenth_requirement, c.tenth_requirement),
        c.twelfth_requirement = coalesce(row.twelfth_requirement, c.twelfth_requirement),
        c.bachelors_requirement_cgpa = coalesce(row.bachelors_requirement_cgpa, c.bachelors_requirement_cgpa),
        c.mtech_requirement_cgpa = coalesce(row.mtech_requirement_cgpa, c.mtech_requirement_cgpa),
        c.pre_requisite = coalesce(row.pre_requisite, c.pre_requisite),
        c.process_completed = coalesce(row.process_completed, c.process_completed)
    """

    query_placements = """
    UNWIND $rows AS row
    MATCH (s:Student {rollno: row.rollno})
    MATCH (c:Company {name: row.company_name})
    MERGE (s)-[r:PLACED_AT]->(c)
    SET r.offer_date = coalesce(row.offer_date, r.offer_date)
    """

    query_course_nodes = """
    UNWIND $rows AS row
    MERGE (c:Course {course_code: row.course_code})
    SET c.name = coalesce(row.name, c.name),
        c.acronym = coalesce(row.acronym, c.acronym),
        c.prerequisites = coalesce(row.prerequisites, c.prerequisites),
        c.preferable_prerequisites = coalesce(row.preferable_prerequisites, c.preferable_prerequisites),
        c.credits = coalesce(row.credits, c.credits),
        c.term = coalesce(row.term, c.term)
    """

    query_professors_teach_course = """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    WITH c, row
    UNWIND coalesce(row.professors, []) AS professor_name
    MERGE (p:Professor {name: professor_name})
    MERGE (p)-[:TEACHES]->(c)
    """

    query_grade_stats = """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    SET c.average_grade = coalesce(row.average_grade, c.average_grade),
        c.grade_dist = coalesce(row.grade_dist, c.grade_dist),
        c.remarks = coalesce(row.remarks, c.remarks)
    """

    query_project_nodes = """
    UNWIND $rows AS row
    MERGE (p:Project {title: row.project_title})
    SET p.type = coalesce(row.project_type, p.type),
        p.problem_statement = coalesce(row.problem_statement, p.problem_statement),
        p.credits = coalesce(row.credits, p.credits),
        p.prequisite_course = coalesce(row.prequisite_course, p.prequisite_course),
        p.application_process = coalesce(row.application_process, p.application_process),
        p.pre_requisite_cgpa = coalesce(row.pre_requisite_cgpa, p.pre_requisite_cgpa),
        p.project_outcome = coalesce(row.project_outcome, p.project_outcome)
    """

    query_project_professors = """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.professors, []) AS professor_name
    MERGE (pr:Professor {name: professor_name})
    MERGE (pr)-[:OFFERS_PROJECT]->(p)
    """

    query_project_skills = """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.skills, []) AS skill_name
    MERGE (sk:Skill {name: skill_name})
    MERGE (p)-[:REQUIRES_SKILL]->(sk)
    """

    query_project_courses = """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.req_course_list, []) AS req_course
    MATCH (c:Course {course_code: req_course})
    MERGE (p)-[:REQUIRES_COURSE]->(c)
    """

    query_took = """
    UNWIND $rows AS row
    MATCH (s:Student {rollno: row.rollno})
    MATCH (c:Course {course_code: row.course_code})
    MERGE (s)-[r:TOOK]->(c)
    SET r.grade = coalesce(row.grade, r.grade),
        r.numeric_weight = coalesce(row.numeric_weight, r.numeric_weight),
        r.semester = coalesce(row.semester, r.semester),
        r.course_name = coalesce(row.course_name, r.course_name),
        r.credits = coalesce(row.credits, r.credits)
    """

    print(f"Connecting to Neo4j at {NEO4J_URI} (no auth)...")
    driver = GraphDatabase.driver(NEO4J_URI)

    try:
        ingest_batches(driver, grade_list_rows, query_students_from_grade_list, "grade_list.csv -> Student")
        ingest_batches(driver, resume_rows, query_students_from_resumes, "master_resumes.csv -> Student profile")
        ingest_batches(driver, resume_rows, query_student_skills, "master_resumes.csv -> Student skills")
        ingest_batches(driver, company_rows, query_company_nodes, "superset_company_data.csv -> Company")
        ingest_batches(driver, placement_rows, query_placements, "placements_review.csv -> PLACED_AT")
        ingest_batches(driver, course_rows, query_course_nodes, "course_directory.csv -> Course")
        ingest_batches(driver, course_rows, query_professors_teach_course, "course_directory.csv -> Professor TEACHES")
        ingest_batches(driver, grade_stats_rows, query_grade_stats, "grades_review.csv -> Course stats")
        ingest_batches(driver, project_rows, query_project_nodes, "project_list.csv -> Project")
        ingest_batches(driver, project_rows, query_project_professors, "project_list.csv -> Professor OFFERS_PROJECT")
        ingest_batches(driver, project_rows, query_project_skills, "project_list.csv -> Project skills")
        ingest_batches(driver, project_rows, query_project_courses, "project_list.csv -> Project REQUIRES_COURSE")
        ingest_batches(driver, master_grade_rows, query_took, "master_grades.csv -> TOOK")
        print("Knowledge graph ingestion completed successfully.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
