"""
Ingest student grades into Neo4j from:
- data/processed/master_grades.csv
- data/raw/course_directory.csv

Neo4j target:
- URI: bolt://localhost:7687
- Auth: none (matches docker-compose NEO4J_AUTH=none)

Graph model:
- (:Student {roll_number})
- (:Course {course_code})
- (:Student)-[:TOOK {grade, semester, mapped_term}]->(:Course)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from neo4j import GraphDatabase


ROOT_DIR = Path(__file__).resolve().parents[1]
GRADES_CSV_PATH = ROOT_DIR / "data" / "processed" / "master_grades.csv"
COURSE_DIR_CSV_PATH = ROOT_DIR / "data" / "raw" / "course_directory.csv"

NEO4J_URI = "bolt://localhost:7687"


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
    """Yield fixed-size chunks from a list."""
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def is_missing(value: object) -> bool:
    """Return True if value is missing/blank/NA-like."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    text = str(value).strip()
    return not text or text.upper() in {"NA", "N/A", "NONE", "NULL", "NAN"}


def normalize_code(value: object) -> str:
    """Normalize course code by removing spaces and upper-casing."""
    if is_missing(value):
        return ""
    return re.sub(r"\s+", "", str(value)).upper().strip()


def normalize_roll(value: object) -> str:
    """Normalize roll number."""
    if is_missing(value):
        return ""
    return str(value).strip().upper()


def map_semester_to_term(semester: object) -> str:
    """
    Map Semester values to term labels.

    Rules:
    - contains 1 or 3 -> Monsoon
    - contains 2 or 4 -> Winter
    - equals ST -> Summer
    - equals RM -> Refresher Module
    """
    if is_missing(semester):
        return "NA"

    text = str(semester).strip().upper()

    if text == "ST":
        return "Summer"
    if text == "RM":
        return "Refresher Module"
    if "1" in text or "3" in text:
        return "Monsoon"
    if "2" in text or "4" in text:
        return "Winter"

    return "NA"


def load_course_rows(course_df: pd.DataFrame) -> List[dict]:
    """Build course rows for UNWIND ingestion."""
    required = ["Course Code", "Course Name", "Credits"]
    missing_cols = [col for col in required if col not in course_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing columns in course_directory.csv: {missing_cols}. "
            f"Available: {list(course_df.columns)}"
        )

    rows: List[dict] = []
    for _, row in course_df.iterrows():
        course_code = normalize_code(row["Course Code"])
        if not course_code:
            continue

        course_name = "" if is_missing(row["Course Name"]) else str(row["Course Name"]).strip()
        credits = "" if is_missing(row["Credits"]) else str(row["Credits"]).strip()

        rows.append(
            {
                "course_code": course_code,
                "course_name": course_name,
                "credits": credits,
            }
        )

    return rows


def load_grade_rows(grades_df: pd.DataFrame) -> List[dict]:
    """Build student-course enrollment rows for UNWIND ingestion."""
    required = ["Roll_Number", "Course_Code", "Grade", "Semester"]
    missing_cols = [col for col in required if col not in grades_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing columns in master_grades.csv: {missing_cols}. "
            f"Available: {list(grades_df.columns)}"
        )

    rows: List[dict] = []
    for _, row in grades_df.iterrows():
        roll_number = normalize_roll(row["Roll_Number"])
        course_code = normalize_code(row["Course_Code"])
        if not roll_number or not course_code:
            continue

        grade = "" if is_missing(row["Grade"]) else str(row["Grade"]).strip()
        semester_raw = "" if is_missing(row["Semester"]) else str(row["Semester"]).strip()
        mapped_term = map_semester_to_term(semester_raw)

        rows.append(
            {
                "roll_number": roll_number,
                "course_code": course_code,
                "grade": grade,
                "semester": semester_raw,
                "mapped_term": mapped_term,
            }
        )

    return rows


def ingest_courses(driver: GraphDatabase.driver, course_rows: List[dict]) -> None:
    """Ingest courses in batches via UNWIND."""
    if not course_rows:
        print("No valid course rows found in course_directory.csv.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (c:Course {course_code: row.course_code})
    SET c.course_name = row.course_name,
        c.credits = row.credits
    """

    total = len(course_rows)
    done = 0
    batch_size = 500

    with driver.session() as session:
        for batch in chunked(course_rows, batch_size):
            session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
            done += len(batch)
            print(f"Courses ingested: {done}/{total}")


def ingest_took_relationships(driver: GraphDatabase.driver, grade_rows: List[dict]) -> None:
    """Ingest Student, Course, and TOOK edges in batches via UNWIND."""
    if not grade_rows:
        print("No valid grade rows found in master_grades.csv.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (s:Student {roll_number: row.roll_number})
    MERGE (c:Course {course_code: row.course_code})
    MERGE (s)-[r:TOOK]->(c)
    SET r.grade = row.grade,
        r.semester = row.semester,
        r.mapped_term = row.mapped_term
    """

    total = len(grade_rows)
    done = 0
    batch_size = 1000

    with driver.session() as session:
        for batch in chunked(grade_rows, batch_size):
            session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
            done += len(batch)
            print(f"Grade records ingested: {done}/{total}")


def main() -> None:
    if not GRADES_CSV_PATH.exists():
        raise FileNotFoundError(f"master_grades.csv not found: {GRADES_CSV_PATH}")
    if not COURSE_DIR_CSV_PATH.exists():
        raise FileNotFoundError(f"course_directory.csv not found: {COURSE_DIR_CSV_PATH}")

    print(f"Reading grades from: {GRADES_CSV_PATH}")
    grades_df = pd.read_csv(GRADES_CSV_PATH).fillna("")
    print(f"Reading course directory from: {COURSE_DIR_CSV_PATH}")
    course_df = pd.read_csv(COURSE_DIR_CSV_PATH).fillna("")

    grade_rows = load_grade_rows(grades_df)
    course_rows = load_course_rows(course_df)

    print(f"Prepared {len(course_rows)} course rows")
    print(f"Prepared {len(grade_rows)} grade rows")

    driver = GraphDatabase.driver(NEO4J_URI)
    try:
        ingest_courses(driver, course_rows)
        ingest_took_relationships(driver, grade_rows)
        print("Grades ingestion completed successfully.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
