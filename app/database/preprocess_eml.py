"""Extract M.Tech placements and offer dates from an .eml file.

Input file: data/raw/FT_Offers_Batch_Graduating_2026.eml
Output: CSV with placement records and offer dates.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable, List, Tuple

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parents[2]
EML_PATH = ROOT_DIR / "data" / "raw" / "FT_Offers_Batch_Graduating_2026.eml"
PDF_PATH = ROOT_DIR / "data" / "raw" / "FT_Offers_Batch_Graduating_2026.pdf"
ENV_PATH = ROOT_DIR / ".env"
REVIEW_CSV_PATH = ROOT_DIR / "data" / "processed" / "placements_review.csv"

MTECH_ROLL_PATTERN = re.compile(r"\bMT\d{5}\b", flags=re.IGNORECASE)
COMPANY_PATTERN = re.compile(r"^(.*?)\boffers?\b", flags=re.IGNORECASE)
INLINE_DATE_PATTERN = re.compile(
    r"On\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+([a-zA-Z]{3}\s+\d{1,2},\s+\d{4})\s+at",
    re.IGNORECASE,
)
DISALLOWED_COMPANY_HINTS = {
    "kindly",
    "request",
    "failure",
    "withdrawal",
    "confirm acceptance",
    "share his/her",
}


def normalize_company_name(raw_text: str) -> str:
    """Extract and normalize company name from text containing offer/offers."""
    # Flatten stylized markdown/html artifacts so "EXL **Offers" is parseable.
    cleaned_text = re.sub(r"[*_`#]+", " ", raw_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    match = COMPANY_PATTERN.search(cleaned_text)
    if not match:
        return ""
    company = match.group(1).strip(" :-\t\n\r")
    company = re.sub(r"\s+", " ", company).strip(" .,:;-")

    low = company.lower()
    if not company:
        return ""
    if any(hint in low for hint in DISALLOWED_COMPANY_HINTS):
        return ""
    if len(company) > 60:
        return ""
    return company


def extract_lines_from_pdf(pdf_path: Path) -> List[str]:
    """Extract non-empty text lines from PDF pages in order."""
    lines: List[str] = []
    reader = PdfReader(str(pdf_path))
    for page in reader.pages:
        text = page.extract_text() or ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line:
                lines.append(line)
    return lines


def extract_html_from_eml(eml_path: Path) -> str:
    """
    Parse .eml and extract HTML payload.

    Handles multipart and single-part messages with graceful fallback.
    """
    with eml_path.open("rb") as f:
        message = BytesParser(policy=policy.default).parse(f)

    if message.is_multipart():
        for part in message.walk():
            content_type = part.get_content_type()
            if content_type == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
                content = part.get_content()
                if isinstance(content, str) and content.strip():
                    return content
    else:
        if message.get_content_type() == "text/html":
            content = message.get_content()
            if isinstance(content, str) and content.strip():
                return content
            payload = message.get_payload(decode=True)
            if payload:
                charset = message.get_content_charset() or "utf-8"
                return payload.decode(charset, errors="replace")

    # Fallback for unusual structure: attempt to read entire decoded payload.
    payload = message.get_payload(decode=True)
    if payload:
        charset = message.get_content_charset() or "utf-8"
        fallback = payload.decode(charset, errors="replace")
        if "<html" in fallback.lower() or "<table" in fallback.lower():
            return fallback

    raise ValueError("No HTML body found in EML payload.")


def parse_placements_from_html(html: str) -> List[Tuple[str, str, str, str]]:
    """
    Sequential parser:
    - extract inline thread dates from text (e.g., "On Fri, Oct 17, 2025 at...")
    - update current_company on text containing offer/offers
    - when table appears, extract MT roll numbers from all td cells
    - pair found roll numbers with current_company and current_date
    """
    soup = BeautifulSoup(html, "html.parser")
    root = soup.body or soup

    results: List[Tuple[str, str, str, str]] = []
    current_company: str | None = None
    current_date: str = ""
    handled_tables: set[int] = set()

    # Walk tags in document order so state-machine aligns with company->table sequence.
    for element in root.find_all(True):
        if not isinstance(element, Tag):
            continue

        if element.name == "table":
            table_id = id(element)
            if table_id in handled_tables:
                continue
            handled_tables.add(table_id)
            if not current_company:
                continue

            for tr in element.find_all("tr"):
                row_cells = [
                    cell.get_text(" ", strip=True)
                    for cell in tr.find_all(["td", "th"])
                    if cell.get_text(" ", strip=True)
                ]
                if not row_cells:
                    continue

                row_text = " | ".join(row_cells)
                rolls = MTECH_ROLL_PATTERN.findall(row_text)
                if not rolls:
                    continue

                # Heuristic: name is first non-roll textual cell.
                name = ""
                for cell_text in row_cells:
                    if not MTECH_ROLL_PATTERN.search(cell_text):
                        cleaned = re.sub(r"\s+", " ", cell_text).strip()
                        if cleaned:
                            name = cleaned
                            break

                for roll in rolls:
                    results.append((name, roll.upper(), current_company, current_date))
            continue

        # Evaluate full block text so fragmented nodes like "EXL" + "Offers" are captured.
        block_text = element.get_text(" ", strip=True)
        if not block_text:
            continue
        
        # Check for inline thread date patterns
        date_match = INLINE_DATE_PATTERN.search(block_text)
        if date_match:
            try:
                current_date = datetime.strptime(date_match.group(1), "%b %d, %Y").strftime("%Y-%m-%d")
            except ValueError:
                pass
        
        low = block_text.lower()
        if " offer" in low or " offers" in low:
            company = normalize_company_name(block_text)
            if company:
                current_company = company

    return results


def parse_placements_from_pdf_lines(lines: List[str]) -> List[Tuple[str, str, str, str]]:
    """
    Parse placement records from sequential PDF lines.

    - Extract inline thread dates from text (e.g., "On Fri, Oct 17, 2025 at...").
    - Update current_company when line contains offer/offers.
    - Extract all MT##### roll numbers.
    - Try to derive name from text immediately after roll token.
    """
    results: List[Tuple[str, str, str, str]] = []
    current_company: str | None = None
    current_date: str = ""

    for line in lines:
        # Check for inline thread date patterns
        date_match = INLINE_DATE_PATTERN.search(line)
        if date_match:
            try:
                current_date = datetime.strptime(date_match.group(1), "%b %d, %Y").strftime("%Y-%m-%d")
            except ValueError:
                pass
        
        lower = line.lower()
        if " offer" in lower or " offers" in lower:
            company = normalize_company_name(line)
            if company:
                current_company = company

        if not current_company:
            continue

        for match in MTECH_ROLL_PATTERN.finditer(line):
            roll = match.group(0).upper()
            trailing = line[match.end() :].strip(" |:-\t")
            name = re.sub(r"\s+", " ", trailing).strip() if trailing else ""
            results.append((name, roll, current_company, current_date))

    return results


def main() -> None:
    if not EML_PATH.exists() and not PDF_PATH.exists():
        raise FileNotFoundError(f"Input placement file not found: {EML_PATH} or {PDF_PATH}")

    try:
        # Prefer EML: it preserves HTML table structure and yields better extraction quality.
        if EML_PATH.exists():
            print(f"Reading placement EML from: {EML_PATH}")
            html = extract_html_from_eml(EML_PATH)
            placements = parse_placements_from_html(html)
        else:
            print(f"Reading placement PDF from: {PDF_PATH}")
            pdf_lines = extract_lines_from_pdf(PDF_PATH)
            placements = parse_placements_from_pdf_lines(pdf_lines)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse placement source: {exc}") from exc

    if not placements:
        print("No M.Tech placements found using pattern MT#####. Nothing to ingest.")
        return

    # Export review CSV for manual validation.
    REVIEW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Keep all parsed occurrences in review CSV (no dedupe),
    # so multiple offers for the same roll are visible for manual checks.
    review_rows = sorted(placements, key=lambda x: (x[2], x[1], x[0]))
    with REVIEW_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        f.write("Name,Rolno.,company_name,Offer_Date\n")
        for name, roll, company, date in review_rows:
            safe_name = name.replace('"', '""')
            safe_roll = roll.replace('"', '""')
            safe_company = company.replace('"', '""')
            safe_date = date.replace('"', '""')
            f.write(f'"{safe_name}","{safe_roll}","{safe_company}","{safe_date}"\n')

    # Deduplicate for summary counts (optional, can be done downstream).
    unique_companies = set(company for _, _, company, _ in placements)
    per_company = Counter(company for _, _, company, _ in placements)

    print(
        f"Found {len(placements)} M.Tech placement records across "
        f"{len(unique_companies)} companies."
    )
    print(f"Review CSV written to: {REVIEW_CSV_PATH}")
    print("\nM.Tech placements by company:")
    for company_name in sorted(per_company):
        print(f"- {company_name}: {per_company[company_name]}")
    print(f"\nPlacement extraction completed successfully. Total records extracted: {len(placements)}")


if __name__ == "__main__":
    main()

