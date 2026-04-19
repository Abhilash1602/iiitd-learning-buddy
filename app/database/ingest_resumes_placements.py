"""
Ingest resume + placement data into Neo4j.

Inputs:
- data/processed/master_resumes.csv
- data/processed/placements_review.csv

Resume ingestion:
- updates Student profile fields
- creates Skill nodes and HAS_SKILL links
- parses Work_Experience and creates WORKED_AT links with role property

Placement ingestion:
- merges Company nodes
- creates RECEIVED_OFFER relationships with date property
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT_DIR / ".env"
RESUMES_CSV_PATH = ROOT_DIR / "data" / "processed" / "master_resumes.csv"
PLACEMENTS_CSV_PATH = ROOT_DIR / "data" / "processed" / "placements_review.csv"


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
    """Yield fixed-size chunks from a list."""
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def is_missing(value: object) -> bool:
    """Return True for empty / null / NA-like values."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    text = str(value).strip()
    return not text or text.upper() in {"NA", "N/A", "NONE", "NULL", "NAN"}


def hash_roll_number(roll_number: str, secret_salt: str) -> str:
    """Hash roll number + secret salt with SHA-256 (consistent Student identity)."""
    payload = f"{roll_number.strip().upper()}{secret_salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_csv_values(value: object, delimiter: str = ",") -> List[str]:
    """Split a delimited field and return unique cleaned items in order."""
    if is_missing(value):
        return []

    result: List[str] = []
    seen = set()
    for token in str(value).split(delimiter):
        item = token.strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def parse_work_experience_items(work_exp: object) -> List[dict]:
    """
    Parse Work_Experience values split by '|'.

    Expected patterns include:
    - Company Name (Role)
    - Company Name
    """
    items = split_csv_values(work_exp, delimiter="|")
    parsed: List[dict] = []

    for item in items:
        text = item.strip()
        if not text:
            continue

        # Greedy role capture supports nested parentheses in role text.
        match = re.match(r"^(.*?)\((.*)\)\s*$", text)
        if match:
            company = match.group(1).strip(" -:\t")
            role = match.group(2).strip()
        else:
            company = text
            role = ""

        if not company or company.upper() in {"NA", "N/A"}:
            continue

        parsed.append({"company_name": company, "role": role})

    return parsed


def build_resume_rows(df: pd.DataFrame, secret_salt: str) -> List[dict]:
    """Build normalized rows for resume ingestion."""
    required_columns = [
        "Roll_Number",
        "Hometown",
        "10th_School",
        "10th_Year",
        "10th_Marks",
        "12th_School",
        "12th_Year",
        "12th_Marks",
        "Competitive_Exam_Rank",
        "Technical_Skills",
        "Work_Experience",
    ]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"master_resumes.csv missing columns: {missing_columns}. "
            f"Available: {list(df.columns)}"
        )

    rows: List[dict] = []
    for _, row in df.iterrows():
        roll_number = str(row["Roll_Number"]).strip().upper()
        if is_missing(roll_number):
            continue

        rows.append(
            {
                "hash_id": hash_roll_number(roll_number, secret_salt),
                "hometown": "" if is_missing(row["Hometown"]) else str(row["Hometown"]).strip(),
                "tenth_school": "" if is_missing(row["10th_School"]) else str(row["10th_School"]).strip(),
                "tenth_year": "" if is_missing(row["10th_Year"]) else str(row["10th_Year"]).strip(),
                "tenth_marks": "" if is_missing(row["10th_Marks"]) else str(row["10th_Marks"]).strip(),
                "twelfth_school": "" if is_missing(row["12th_School"]) else str(row["12th_School"]).strip(),
                "twelfth_year": "" if is_missing(row["12th_Year"]) else str(row["12th_Year"]).strip(),
                "twelfth_marks": "" if is_missing(row["12th_Marks"]) else str(row["12th_Marks"]).strip(),
                "competitive_exam_rank": ""
                if is_missing(row["Competitive_Exam_Rank"])
                else str(row["Competitive_Exam_Rank"]).strip(),
                "skills": split_csv_values(row["Technical_Skills"], delimiter=","),
                "work_experience": parse_work_experience_items(row["Work_Experience"]),
            }
        )

    return rows


def build_placement_rows(df: pd.DataFrame, secret_salt: str) -> List[dict]:
    """Build normalized rows for placement ingestion."""
    required_columns = ["Rolno.", "company_name", "Offer_Date"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"placements_review.csv missing columns: {missing_columns}. "
            f"Available: {list(df.columns)}"
        )

    rows: List[dict] = []
    for _, row in df.iterrows():
        roll_number = str(row["Rolno."]).strip().upper()
        company_name = str(row["company_name"]).strip()
        offer_date = "" if is_missing(row["Offer_Date"]) else str(row["Offer_Date"]).strip()

        if is_missing(roll_number) or is_missing(company_name):
            continue

        rows.append(
            {
                "hash_id": hash_roll_number(roll_number, secret_salt),
                "company_name": company_name,
                "offer_date": offer_date,
            }
        )

    return rows


def ingest_resumes(driver: GraphDatabase.driver, rows: List[dict]) -> None:
    """Ingest resume rows into Neo4j using UNWIND batching."""
    if not rows:
        print("No valid resume rows to ingest.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (s:Student {hash_id: row.hash_id})
    SET s.hometown = row.hometown,
        s.tenth_school = row.tenth_school,
        s.tenth_year = row.tenth_year,
        s.tenth_marks = row.tenth_marks,
        s.twelfth_school = row.twelfth_school,
        s.twelfth_year = row.twelfth_year,
        s.twelfth_marks = row.twelfth_marks,
        s.competitive_exam_rank = row.competitive_exam_rank
    WITH s, row
    UNWIND row.skills AS skill_name
      MERGE (sk:Skill {name: skill_name})
      MERGE (s)-[:HAS_SKILL]->(sk)
    WITH s, row
    UNWIND row.work_experience AS work_item
      MERGE (c:Company {name: work_item.company_name})
      MERGE (s)-[r:WORKED_AT]->(c)
      SET r.role = work_item.role
    """

    total = len(rows)
    ingested = 0
    batch_size = 200
    with driver.session() as session:
        for batch in chunked(rows, batch_size):
            session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
            ingested += len(batch)
            print(f"Ingested resume rows: {ingested}/{total}")


def ingest_placements(driver: GraphDatabase.driver, rows: List[dict]) -> None:
    """Ingest placement rows into Neo4j using UNWIND batching."""
    if not rows:
        print("No valid placement rows to ingest.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (c:Company {name: row.company_name})
    MERGE (s:Student {hash_id: row.hash_id})
    MERGE (s)-[r:RECEIVED_OFFER]->(c)
    SET r.date = row.offer_date
    """

    total = len(rows)
    ingested = 0
    batch_size = 200
    with driver.session() as session:
        for batch in chunked(rows, batch_size):
            session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
            ingested += len(batch)
            print(f"Ingested placement rows: {ingested}/{total}")


def main() -> None:
    load_dotenv(dotenv_path=ENV_PATH)
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    secret_salt = os.getenv("SECRET_SALT", "")

    if not secret_salt:
        raise ValueError("SECRET_SALT is missing in .env. Please set it before ingestion.")

    if not RESUMES_CSV_PATH.exists():
        raise FileNotFoundError(f"master_resumes.csv not found: {RESUMES_CSV_PATH}")
    if not PLACEMENTS_CSV_PATH.exists():
        raise FileNotFoundError(f"placements_review.csv not found: {PLACEMENTS_CSV_PATH}")

    print(f"Reading resumes from: {RESUMES_CSV_PATH}")
    resumes_df = pd.read_csv(RESUMES_CSV_PATH).fillna("")
    resume_rows = build_resume_rows(resumes_df, secret_salt)
    print(f"Prepared resume rows: {len(resume_rows)}")

    print(f"Reading placements from: {PLACEMENTS_CSV_PATH}")
    placements_df = pd.read_csv(PLACEMENTS_CSV_PATH).fillna("")
    placement_rows = build_placement_rows(placements_df, secret_salt)
    print(f"Prepared placement rows: {len(placement_rows)}")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        ingest_resumes(driver, resume_rows)
        ingest_placements(driver, placement_rows)
        print("Resume + placement ingestion completed successfully.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
