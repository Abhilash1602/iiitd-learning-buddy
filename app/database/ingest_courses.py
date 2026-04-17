"""
Ingest IIIT-Delhi course directory CSV into local Neo4j.

Expected CSV path: data/raw/course_directory.csv
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
import os


ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "raw" / "course_directory.csv"
ENV_PATH = ROOT_DIR / ".env"


def clean_token_list(value: str) -> List[str]:
    """Split comma-separated strings and return non-empty trimmed tokens."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() == "none":
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def extract_course_codes(value: str) -> List[str]:
    """
    Extract likely course codes from prerequisite text.

    Handles:
    - comma-separated course codes
    - noisy text containing code-like fragments (e.g., "CSE101", "CSE 101")
    """
    raw_tokens = clean_token_list(value)
    if not raw_tokens:
        return []

    codes: List[str] = []
    seen = set()
    code_pattern = re.compile(r"[A-Za-z]{2,}\s*-?\s*\d{2,}[A-Za-z0-9]*")

    for token in raw_tokens:
        matches = code_pattern.findall(token)
        if matches:
            for match in matches:
                code = re.sub(r"\s+", "", match).upper()
                if code not in seen:
                    seen.add(code)
                    codes.append(code)
        else:
            # Fallback: keep token as-is if it appears code-like.
            fallback = re.sub(r"\s+", "", token).upper()
            if fallback and fallback != "NONE" and fallback not in seen:
                seen.add(fallback)
                codes.append(fallback)

    return codes


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
    """Yield fixed-size chunks from a list."""
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def main() -> None:
    load_dotenv(dotenv_path=ENV_PATH)
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Input CSV not found: {CSV_PATH}")

    print(f"Reading courses CSV from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH).fillna("")

    # Normalize headers (trim whitespace / handle BOM) and map aliases from source CSV.
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
    alias_map = {
        "Course Name": ["Course Name"],
        "Course Acronym": ["Course Acronym"],
        "Course Code": ["Course Code"],
        "Prerequisites": ["Prerequisites"],
        "Professors": ["Professors"],
        # Real file often has plural form.
        "Preferable Prerequisite": ["Preferable Prerequisite", "Preferable Prerequisites"],
        "Credits": ["Credits"],
        # Some files don't provide Term; keep optional.
        "Term": ["Term"],
    }

    resolved_columns: dict[str, str | None] = {}
    for canonical, aliases in alias_map.items():
        found = next((name for name in aliases if name in df.columns), None)
        resolved_columns[canonical] = found

    required_columns = [
        "Course Name",
        "Course Acronym",
        "Course Code",
        "Prerequisites",
        "Professors",
        "Preferable Prerequisite",
        "Credits",
    ]
    missing = [col for col in required_columns if resolved_columns[col] is None]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available columns: {list(df.columns)}"
        )

    rows: List[dict] = []
    for _, row in df.iterrows():
        course_code = str(row[resolved_columns["Course Code"]]).strip().upper()
        if not course_code:
            continue

        professors = clean_token_list(str(row[resolved_columns["Professors"]]))
        prereq_codes = extract_course_codes(str(row[resolved_columns["Prerequisites"]]))
        preferred_prereq_codes = extract_course_codes(
            str(row[resolved_columns["Preferable Prerequisite"]])
        )
        term_col = resolved_columns["Term"]
        term_value = str(row[term_col]).strip() if term_col else ""

        combined_prereq_codes: List[str] = []
        seen_codes = set()
        for code in prereq_codes + preferred_prereq_codes:
            if code != course_code and code not in seen_codes:
                seen_codes.add(code)
                combined_prereq_codes.append(code)

        rows.append(
            {
                "Course Name": str(row[resolved_columns["Course Name"]]).strip(),
                "Course Acronym": str(row[resolved_columns["Course Acronym"]]).strip(),
                "Course Code": course_code,
                "Credits": str(row[resolved_columns["Credits"]]).strip(),
                "Term": term_value,
                "ProfessorsList": professors,
                "PrereqCodes": combined_prereq_codes,
            }
        )

    if not rows:
        print("No valid course rows found. Nothing to ingest.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (c:Course {code: row.`Course Code`})
    SET c.name = row.`Course Name`,
        c.acronym = row.`Course Acronym`,
        c.credits = row.Credits,
        c.term = row.Term
    WITH c, row
    FOREACH (prof_name IN row.ProfessorsList |
      MERGE (p:Professor {name: prof_name})
      MERGE (p)-[:TEACHES]->(c)
    )
    FOREACH (pr_code IN row.PrereqCodes |
      MERGE (prereq:Course {code: pr_code})
      MERGE (prereq)-[:PREREQUISITE_FOR]->(c)
    )
    """

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))

    try:
        total = len(rows)
        batch_size = 200
        print(f"Starting ingestion of {total} courses...")
        with driver.session() as session:
            ingested = 0
            for batch in chunked(rows, batch_size):
                session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
                ingested += len(batch)
                print(f"Ingested {ingested}/{total} courses...")
        print(f"Course ingestion completed. Total ingested: {total}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()

