"""
Neo4j ingestion for the IIITD learning pathway knowledge graph.

Reads ONLY the shareable knowledge pack (see scripts/build_knowledge_pack.py), so it
can run inside the Docker bundle. The graph holds institutional entities and
aggregate signals; there are no Student nodes.

Nodes: Course, Professor, Project, Company, Skill
Edges: TEACHES, OFFERS_PROJECT, REQUIRES_SKILL, REQUIRES_COURSE, PREREQUISITE_FOR,
       CO_TAKEN_WITH {students_band}, VALUES_SKILL {share}

Run:  python -m app.database.ingest_master_graph [--reset]
"""

from __future__ import annotations

import argparse
import re
from typing import Any, Iterable

import pandas as pd
from neo4j import GraphDatabase

from app.core.config import settings
from app.services.knowledge_pack import pack_path
from app.services.skill_normalizer import extract_skills

COURSE_DIRECTORY_CSV_PATH = pack_path("course_directory.csv")
GRADES_REVIEW_CSV_PATH = pack_path("grades_review.csv")
PROJECT_LIST_CSV_PATH = pack_path("project_list.csv")
COMPANY_DATA_CSV_PATH = pack_path("superset_company_data.csv")
COMPANY_STATS_CSV_PATH = pack_path("company_placement_stats.csv")
COMPANY_SKILLS_CSV_PATH = pack_path("company_skill_signals.csv")
COHORT_CSV_PATH = pack_path("course_cohort_stats.csv")
COENROLL_CSV_PATH = pack_path("course_coenrollment.csv")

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
                "skills": extract_skills(f"{row.get('Role', '')}, {row.get('Pre-requisite (if any)', '')}"),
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
                "skills": extract_skills(row.get("Technical Skills")) or parse_skills(row.get("Technical Skills")),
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


def _optional_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame()


QUERIES = {
    "company_nodes": """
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
    WITH c, row
    UNWIND coalesce(row.skills, []) AS skill_name
    MERGE (sk:Skill {name: skill_name})
    MERGE (c)-[:REQUIRES_SKILL]->(sk)
    """,
    "company_stats": """
    UNWIND $rows AS row
    MERGE (c:Company {name: row.company_name})
    SET c.offers_band = row.offers_band
    """,
    "company_skill_signals": """
    UNWIND $rows AS row
    MERGE (c:Company {name: row.company_name})
    MERGE (sk:Skill {name: row.skill})
    MERGE (c)-[r:VALUES_SKILL]->(sk)
    SET r.share_of_placed_students = toFloat(row.share_of_placed_students)
    """,
    "course_nodes": """
    UNWIND $rows AS row
    MERGE (c:Course {course_code: row.course_code})
    SET c.name = coalesce(row.name, c.name),
        c.acronym = coalesce(row.acronym, c.acronym),
        c.prerequisites = coalesce(row.prerequisites, c.prerequisites),
        c.preferable_prerequisites = coalesce(row.preferable_prerequisites, c.preferable_prerequisites),
        c.credits = coalesce(row.credits, c.credits),
        c.term = coalesce(row.term, c.term)
    """,
    "course_prerequisites": """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    WITH c, row
    UNWIND coalesce(row.prerequisite_codes, []) AS pre_code
    MATCH (pre:Course {course_code: pre_code})
    MERGE (pre)-[:PREREQUISITE_FOR]->(c)
    """,
    "professors_teach": """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    WITH c, row
    UNWIND coalesce(row.professors, []) AS professor_name
    MERGE (p:Professor {name: professor_name})
    MERGE (p)-[:TEACHES]->(c)
    """,
    "grade_stats": """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    SET c.average_grade = coalesce(row.average_grade, c.average_grade),
        c.grade_dist = coalesce(row.grade_dist, c.grade_dist),
        c.remarks = coalesce(row.remarks, c.remarks)
    """,
    "cohort_stats": """
    UNWIND $rows AS row
    MATCH (c:Course {course_code: row.course_code})
    SET c.mtech_students_band = row.mtech_students_band,
        c.typical_semester = row.typical_semester
    """,
    "coenrollment": """
    UNWIND $rows AS row
    MATCH (a:Course {course_code: row.course_a})
    MATCH (b:Course {course_code: row.course_b})
    MERGE (a)-[r:CO_TAKEN_WITH]-(b)
    SET r.students_band = row.students_band
    """,
    "project_nodes": """
    UNWIND $rows AS row
    MERGE (p:Project {title: row.project_title})
    SET p.type = coalesce(row.project_type, p.type),
        p.problem_statement = coalesce(row.problem_statement, p.problem_statement),
        p.credits = coalesce(row.credits, p.credits),
        p.prequisite_course = coalesce(row.prequisite_course, p.prequisite_course),
        p.application_process = coalesce(row.application_process, p.application_process),
        p.pre_requisite_cgpa = coalesce(row.pre_requisite_cgpa, p.pre_requisite_cgpa),
        p.project_outcome = coalesce(row.project_outcome, p.project_outcome)
    """,
    "project_professors": """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.professors, []) AS professor_name
    MERGE (pr:Professor {name: professor_name})
    MERGE (pr)-[:OFFERS_PROJECT]->(p)
    """,
    "project_skills": """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.skills, []) AS skill_name
    MERGE (sk:Skill {name: skill_name})
    MERGE (p)-[:REQUIRES_SKILL]->(sk)
    """,
    "project_courses": """
    UNWIND $rows AS row
    MATCH (p:Project {title: row.project_title})
    WITH p, row
    UNWIND coalesce(row.req_course_list, []) AS req_course
    MATCH (c:Course {course_code: req_course})
    MERGE (p)-[:REQUIRES_COURSE]->(c)
    """,
}


def graph_is_populated(driver: Any) -> bool:
    with driver.session() as session:
        record = session.run("MATCH (c:Course) RETURN count(c) AS n").single()
        return bool(record and record["n"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the knowledge pack into Neo4j.")
    parser.add_argument("--reset", action="store_true", help="delete all nodes first")
    parser.add_argument("--if-empty", action="store_true", help="skip when the graph already has courses")
    args = parser.parse_args()

    missing = [str(p) for p in (COURSE_DIRECTORY_CSV_PATH, PROJECT_LIST_CSV_PATH, COMPANY_DATA_CSV_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Knowledge pack files missing: {missing}. Run scripts/build_knowledge_pack.py")

    course_rows = load_course_rows(load_csv(COURSE_DIRECTORY_CSV_PATH, ["Course Name", "Course Acronym", "Course Code", "Prerequisites", "Professors", "Credits"], "course_directory.csv"))
    for row in course_rows:
        row["prerequisite_codes"] = [normalize_course_code(code) for code in re.findall(r"[A-Z]{2,4}\s?-?\d{3}", str(row.get("prerequisites") or "").upper())]
    grade_stats_rows = load_grade_stats_rows(_optional_csv(GRADES_REVIEW_CSV_PATH)) if GRADES_REVIEW_CSV_PATH.exists() else []
    project_rows = load_project_rows(load_csv(PROJECT_LIST_CSV_PATH, ["Professors Name", "Project Type", "Project Title", "Problem Statement", "Technical Skills", "Credits"], "project_list.csv"))
    company_rows = load_company_rows(load_csv(COMPANY_DATA_CSV_PATH, ["Company Name", "Role", "Package Offered (CTC / pm)", "Pre-requisite (if any)"], "superset_company_data.csv"))
    company_stats_rows = _optional_csv(COMPANY_STATS_CSV_PATH).to_dict("records")
    company_skill_rows = _optional_csv(COMPANY_SKILLS_CSV_PATH).to_dict("records")
    cohort_rows = _optional_csv(COHORT_CSV_PATH).to_dict("records")
    coenroll_rows = _optional_csv(COENROLL_CSV_PATH).to_dict("records")

    auth = (settings.NEO4J_USER, settings.NEO4J_PASSWORD) if (settings.NEO4J_USER or settings.NEO4J_PASSWORD) else None
    print(f"Connecting to Neo4j at {settings.NEO4J_URI}...")
    driver = GraphDatabase.driver(settings.NEO4J_URI, auth=auth)
    try:
        driver.verify_connectivity()
        if args.if_empty and graph_is_populated(driver):
            print("Graph already populated; skipping (use --reset to rebuild).")
            return
        if args.reset:
            with driver.session() as session:
                session.run("MATCH (n) DETACH DELETE n").consume()
            print("Graph cleared.")

        steps = [
            ("company_nodes", company_rows), ("company_stats", company_stats_rows),
            ("company_skill_signals", company_skill_rows), ("course_nodes", course_rows),
            ("course_prerequisites", course_rows), ("professors_teach", course_rows),
            ("grade_stats", grade_stats_rows), ("cohort_stats", cohort_rows),
            ("coenrollment", coenroll_rows), ("project_nodes", project_rows),
            ("project_professors", project_rows), ("project_skills", project_rows),
            ("project_courses", project_rows),
        ]
        for name, rows in steps:
            ingest_batches(driver, rows, QUERIES[name], name)
        print("Knowledge graph ingestion completed successfully.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
