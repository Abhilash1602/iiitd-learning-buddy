"""
Extract course average grades from Excel files and update Neo4j Course nodes.

Inputs:
- data/raw/_Data_Pending_DL.xlsx
- data/raw/Data_Monsoon_2025_Combined.xlsx
- data/raw/Data_Winter_2024_Combined.xlsx
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT_DIR / ".env"
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REVIEW_CSV_PATH = PROCESSED_DIR / "grades_review.csv"

TARGET_FILES = [
    "_Data_Pending_DL.xlsx",
    "Data_Monsoon_2025_Combined.xlsx",
    "Data_Winter_2024_Combined.xlsx",
]

COURSE_CODE_PATTERN = re.compile(
    r"(?:CSE|ECE|BIO|DES|MTH|SSH|ECO|ENT|ENG)[\s\/\-]*\d{3,4}[A-Za-z]?",
    flags=re.IGNORECASE,
)
GRADE_LABEL_PATTERN = re.compile(r"average grade", flags=re.IGNORECASE)
GRADE_MAP = {
    "A+": 10.0,
    "A": 10.0,
    "A-": 9.0,
    "B": 8.0,
    "B-": 7.0,
    "C": 6.0,
    "C-": 5.0,
    "D": 4.0,
    "F": 2.0,
}
VALID_GRADE_STRINGS = {"A+", "A", "A-", "B", "B-", "C", "C-", "D", "F", "I", "W"}
ALIAS_MAP = {"CSE643A": "CSE643"}


def _to_float(value: object) -> float | None:
    """Convert a value to float if possible."""
    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    try:
        return float(text)
    except ValueError:
        return None


def extract_course_code(df: pd.DataFrame) -> List[str]:
    """
    Extract all valid IIIT-D course codes from the sheet text.
    Returns unique normalized codes (e.g., ["CSE301", "CSE601"]).
    """
    sheet_text = " ".join(df.fillna("").astype(str).values.ravel().tolist())
    matches = COURSE_CODE_PATTERN.findall(sheet_text)
    if not matches:
        return []

    normalized: List[str] = []
    seen = set()
    for m in matches:
        code = str(m).replace(" ", "").upper()
        if code and code not in seen:
            seen.add(code)
            normalized.append(code)
    return normalized


def extract_average_grade_from_sheet(df: pd.DataFrame) -> float | None:
    """
    Find the row containing 'average' and extract first non-empty value to the right
    of that marker cell. Supports both numeric grades and letter grades via GRADE_MAP.
    """
    for _, row in df.iterrows():
        raw_values = row.tolist()
        row_values = [str(v).strip() for v in row.fillna("").tolist()]

        marker_idx = None
        for idx, cell in enumerate(row_values):
            if "average" in cell.lower():
                marker_idx = idx
                break

        if marker_idx is None:
            continue

        for idx in range(marker_idx + 1, len(raw_values)):
            raw_cell = raw_values[idx]
            if raw_cell is None:
                continue
            if isinstance(raw_cell, float) and pd.isna(raw_cell):
                continue

            cell_text = str(raw_cell).strip()
            if not cell_text:
                continue

            numeric = _to_float(raw_cell)
            if numeric is not None:
                return numeric

            mapped = GRADE_MAP.get(cell_text.upper())
            if mapped is not None:
                return mapped

            return None
    return None


def _normalize_cell_text(value: object) -> str:
    """Normalize a cell's string value for case-insensitive matching."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _extract_int_count(value: object) -> int | None:
    """Extract integer count from mixed cell values such as '12', '12.0', or '12 students'."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    text = str(value).strip()
    if not text:
        return None

    match = re.search(r"-?\d+", text)
    if not match:
        return None

    try:
        return int(match.group(0))
    except ValueError:
        return None


def extract_grade_distribution_and_remarks(df: pd.DataFrame) -> tuple[dict[str, int], str | None]:
    """
    Parse the grade distribution table by finding the header row with
    'Grade' and 'No. of students' columns, then reading rows until 'Total'/'Average'.
    """
    header_row_idx = None
    grade_col_idx = None
    students_col_idx = None
    remarks_col_idx = None

    for row_idx, row in df.iterrows():
        row_str = " ".join([str(cell).lower() for cell in row.values])
        if "grade" not in row_str or ("student" not in row_str and "no." not in row_str):
            continue

        header_row_idx = row_idx
        for idx, cell in enumerate(row.values):
            cell_str = str(cell).lower()
            if grade_col_idx is None and "grade" in cell_str:
                grade_col_idx = idx
            elif students_col_idx is None and ("student" in cell_str or "no." in cell_str):
                students_col_idx = idx
            elif remarks_col_idx is None and "remark" in cell_str:
                remarks_col_idx = idx
        break

    if header_row_idx is None or grade_col_idx is None or students_col_idx is None:
        return {}, None

    grade_dist: dict[str, int] = {}
    remarks_text: str | None = None

    for row_idx in range(int(header_row_idx) + 1, len(df)):
        row = df.iloc[row_idx]
        grade_cell = _normalize_cell_text(row.iloc[grade_col_idx] if grade_col_idx < len(row) else None)
        if not grade_cell:
            if remarks_col_idx is not None and remarks_col_idx < len(row):
                remarks_candidate = _normalize_cell_text(row.iloc[remarks_col_idx])
                if remarks_candidate and remarks_text is None:
                    remarks_text = remarks_candidate
            continue

        upper_grade = grade_cell.upper()
        if "TOTAL" in upper_grade or "AVERAGE" in upper_grade:
            break

        if upper_grade in VALID_GRADE_STRINGS:
            count_value = row.iloc[students_col_idx] if students_col_idx < len(row) else None
            count = _extract_int_count(count_value)
            if count is not None:
                grade_dist[upper_grade] = count

        if remarks_col_idx is not None and remarks_col_idx < len(row):
            remarks_candidate = _normalize_cell_text(row.iloc[remarks_col_idx])
            if remarks_candidate and remarks_text is None:
                remarks_text = remarks_candidate

    return grade_dist, remarks_text


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
    """Yield fixed-size chunks from a list."""
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def main() -> None:
    load_dotenv(dotenv_path=ENV_PATH)
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")

    # Required by spec
    extracted_grades_data: List[dict] = []

    for filename in TARGET_FILES:
        filepath = RAW_DIR / filename
        if not filepath.exists():
            print(f"Warning: file not found, skipping -> {filepath}")
            continue

        print(f"Processing workbook: {filepath}")
        try:
            sheets = pd.read_excel(filepath, sheet_name=None, header=None)
        except Exception as exc:
            print(f"Warning: failed to read workbook {filepath}: {exc}")
            continue

        for sheet_name, df in sheets.items():
            try:
                course_codes = extract_course_code(df)
                average_grade = extract_average_grade_from_sheet(df)
                grade_dist, remarks_text = extract_grade_distribution_and_remarks(df)

                if not course_codes or not grade_dist:
                    print(
                        f"Skipping sheet '{sheet_name}' in '{filename}' "
                        f"(missing course code or grade distribution)."
                    )
                    continue

                extracted_grades_data.append(
                    {
                        "course_codes": course_codes,
                        "average_grade": float(average_grade) if average_grade is not None else None,
                        "grade_dist": json.dumps(grade_dist, ensure_ascii=True),
                        "remarks": remarks_text,
                    }
                )
            except Exception as exc:
                print(
                    f"Warning: failed to parse sheet '{sheet_name}' in '{filename}': {exc}"
                )

    # Save intermediate review file
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    review_rows = [
        {
            "course_codes": ",".join(row["course_codes"]),
            "average_grade": row["average_grade"],
            "grade_dist": row["grade_dist"],
            "remarks": row["remarks"],
        }
        for row in extracted_grades_data
    ]
    review_df = pd.DataFrame(
        review_rows,
        columns=["course_codes", "average_grade", "grade_dist", "remarks"],
    )
    review_df.to_csv(REVIEW_CSV_PATH, index=False)
    print(f"Saved review CSV to: {REVIEW_CSV_PATH}")

    if not extracted_grades_data:
        print("Saved 0 grades to CSV and updated 0 Course nodes in Neo4j.")
        return

    updated_count = 0
    unmatched_courses: List[str] = []
    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        with driver.session() as session:
            # Step 1: fetch all course codes from Neo4j
            db_result = session.run("MATCH (c:Course) RETURN c.code AS code")
            db_codes = [record["code"] for record in db_result if record.get("code")]

            # Step 2: Python-side fuzzy matching, then strict update on exact code
            update_query = """
            MATCH (c:Course {code: $db_code})
            SET c.average_grade = toFloat($grade),
                c.grade_distribution = $dist_json,
                c.grading_remarks = $remarks
            RETURN c.code
            """

            for row in extracted_grades_data:
                grade = row["average_grade"]
                dist_json = row["grade_dist"]
                remarks = row["remarks"]
                sheet_codes: List[str] = row["course_codes"]
                sheet_matched = False

                for extracted_code in sheet_codes:
                    clean_extracted_code = re.sub(r'[\s\/\-]', '', extracted_code.lower())
                    alias_code = ALIAS_MAP.get(re.sub(r'[\s\/\-]', '', extracted_code.upper()))
                    if alias_code:
                        clean_extracted_code = re.sub(r'[\s\/\-]', '', alias_code.lower())
                    for db_code in db_codes:
                        clean_db_code = re.sub(r'[\s\/\-]', '', db_code.lower())
                        if len(clean_db_code) >= 5 and len(clean_extracted_code) >= 5:
                            if clean_extracted_code in clean_db_code:
                                result = session.run(
                                    update_query,
                                    db_code=db_code,
                                    grade=grade,
                                    dist_json=dist_json,
                                    remarks=remarks,
                                )
                                if result.single() is not None:
                                    updated_count += 1
                                    print(
                                        f"SUCCESS: Updated {db_code} with grade {grade}, "
                                        f"distribution and remarks"
                                    )
                                sheet_matched = True
                                break
                    if sheet_matched:
                        break

                if not sheet_matched:
                    unmatched_courses.append(sheet_codes)
    except Exception as exc:
        raise RuntimeError(f"Neo4j ingestion failed: {exc}") from exc
    finally:
        driver.close()

    print(
        f"Saved {len(extracted_grades_data)} grades to CSV and updated "
        f"{updated_count} Course nodes in Neo4j."
    )
    print(
        f"Failed to match these {len(unmatched_courses)} courses: {unmatched_courses}"
    )


if __name__ == "__main__":
    main()

