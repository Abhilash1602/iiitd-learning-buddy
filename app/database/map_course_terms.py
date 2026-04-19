"""
Update course_directory.csv with offered terms inferred from timetable PDFs.

Reads timetable PDFs from data/raw/course_tt, extracts course codes from the
first few pages, maps each code to one or more terms, and writes an updated CSV
to data/processed/course_directory_updated.csv.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Set

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
COURSE_CSV_PATH = ROOT_DIR / "data" / "raw" / "course_directory.csv"
TIMETABLE_DIR = ROOT_DIR / "data" / "raw" / "course_tt"
OUTPUT_CSV_PATH = ROOT_DIR / "data" / "processed" / "course_directory_updated.csv"

# Only scan the first few pages where tabular course lists typically exist.
MAX_PAGES_TO_SCAN = 5

# Example matches: BIO101, CSE525, CSE 525, DES301A
COURSE_CODE_PATTERN = re.compile(r"[A-Z]{2,4}\s?\d{3}[A-Z]?")


def get_term_from_filename(filename: str) -> Optional[str]:
    """Infer academic term from the PDF filename."""
    lowered = filename.lower()
    if "winter" in lowered:
        return "Winter"
    if "monsoon" in lowered:
        return "Monsoon"
    if "summer" in lowered:
        return "Summer"
    return None


def extract_text_first_pages_with_fitz(pdf_path: Path, max_pages: int) -> str:
    """Extract text from the first max_pages of a PDF using PyMuPDF."""
    import fitz  # type: ignore

    text_parts = []
    with fitz.open(pdf_path) as doc:
        pages_to_scan = min(max_pages, len(doc))
        for page_index in range(pages_to_scan):
            text_parts.append(doc[page_index].get_text("text"))
    return "\n".join(text_parts)


def extract_text_first_pages_with_pdfplumber(pdf_path: Path, max_pages: int) -> str:
    """Extract text from the first max_pages of a PDF using pdfplumber."""
    import pdfplumber  # type: ignore

    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        pages_to_scan = min(max_pages, len(pdf.pages))
        for page_index in range(pages_to_scan):
            page_text = pdf.pages[page_index].extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_first_pages(pdf_path: Path, max_pages: int = MAX_PAGES_TO_SCAN) -> str:
    """Extract text from first pages, preferring PyMuPDF and falling back to pdfplumber."""
    try:
        return extract_text_first_pages_with_fitz(pdf_path, max_pages)
    except ModuleNotFoundError:
        return extract_text_first_pages_with_pdfplumber(pdf_path, max_pages)


def normalize_course_code(raw_code: str) -> str:
    """Normalize code format by removing spaces and uppercasing."""
    return re.sub(r"\s+", "", raw_code).upper().strip()


def build_course_term_map(tt_dir: Path) -> Dict[str, Set[str]]:
    """Build a mapping: course code -> set of offered terms."""
    course_term_map: Dict[str, Set[str]] = {}

    if not tt_dir.exists():
        print(f"[WARN] Timetable directory not found: {tt_dir}")
        return course_term_map

    pdf_files = sorted(tt_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files found in: {tt_dir}")
        return course_term_map

    print(f"Found {len(pdf_files)} timetable PDF(s).")

    for pdf_path in pdf_files:
        term = get_term_from_filename(pdf_path.name)
        if term is None:
            print(f"[INFO] Skipping {pdf_path.name}: term keyword not found.")
            continue

        try:
            extracted_text = extract_text_first_pages(pdf_path)
        except ModuleNotFoundError:
            print(
                "[ERROR] Neither PyMuPDF (fitz) nor pdfplumber is installed. "
                "Install at least one of them to parse timetable PDFs."
            )
            return course_term_map
        except Exception as exc:
            print(f"[WARN] Failed to process {pdf_path.name}: {exc}")
            continue

        raw_codes = COURSE_CODE_PATTERN.findall(extracted_text.upper())
        if not raw_codes:
            print(f"[INFO] No course codes extracted from {pdf_path.name}.")
            continue

        unique_codes = {normalize_course_code(code) for code in raw_codes}
        for code in unique_codes:
            course_term_map.setdefault(code, set()).add(term)

        print(f"Processed {pdf_path.name}: mapped {len(unique_codes)} unique code(s) to {term}.")

    return course_term_map


def update_course_directory(course_csv_path: Path, output_csv_path: Path, course_term_map: Dict[str, Set[str]]) -> None:
    """Load source CSV, map terms by course code, and save updated output CSV."""
    if not course_csv_path.exists():
        print(f"[ERROR] Course directory CSV not found: {course_csv_path}")
        return

    df = pd.read_csv(course_csv_path)
    if "Course Code" not in df.columns:
        print("[ERROR] Missing required column 'Course Code' in input CSV.")
        return

    normalized_codes = df["Course Code"].astype(str).map(normalize_course_code)

    def terms_for_code(course_code: str) -> str:
        terms = course_term_map.get(course_code)
        if not terms:
            return "NA"
        return ", ".join(sorted(terms))

    df["Term"] = normalized_codes.map(terms_for_code)

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)

    total_courses = len(df)
    mapped_courses = int((df["Term"] != "NA").sum())
    unmapped_courses = total_courses - mapped_courses

    print("\n=== Mapping Summary ===")
    print(f"Total courses in CSV      : {total_courses}")
    print(f"Courses mapped to term(s) : {mapped_courses}")
    print(f"Courses not found in PDFs : {unmapped_courses}")
    print(f"Unique extracted codes    : {len(course_term_map)}")
    print(f"Output written to         : {output_csv_path}")


def main() -> None:
    course_term_map = build_course_term_map(TIMETABLE_DIR)
    update_course_directory(COURSE_CSV_PATH, OUTPUT_CSV_PATH, course_term_map)


if __name__ == "__main__":
    main()
