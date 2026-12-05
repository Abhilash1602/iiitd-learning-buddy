"""Read a semester timetable (PDF or Excel, as IIITD publishes it) into the set of offered courses.

The college releases the next term's timetable before registration. Uploading it lets
the planner recommend only courses that are actually on offer, instead of relying on the
(older) Term column of the course directory.
"""

from __future__ import annotations

import io
import re
from typing import Any

COURSE_CODE_RE = re.compile(r"(?<![A-Z])([A-Z]{2,4})\s?-?(\d{3}[A-Z]?)(?!\d)")
TERMS = ("Winter", "Monsoon", "Summer")


def detect_term(*texts: str) -> str:
    for text in texts:
        lowered = (text or "").lower()
        for term in TERMS:
            if term.lower() in lowered:
                return term
    return ""


def _pdf_text(file_bytes: bytes, max_pages: int = 20) -> str:
    try:
        import fitz  # PyMuPDF

        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            return "\n".join(doc[i].get_text("text") for i in range(min(max_pages, len(doc))))
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages[:max_pages])


def _excel_text(file_bytes: bytes) -> str:
    import pandas as pd

    sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, header=None, dtype=str)
    parts = []
    for name, frame in sheets.items():
        parts.append(str(name))
        parts.extend(" ".join(str(v) for v in row if isinstance(v, str)) for row in frame.itertuples(index=False))
    return "\n".join(parts)


def extract_course_codes(text: str) -> list[str]:
    return sorted({f"{prefix}{number}" for prefix, number in COURSE_CODE_RE.findall((text or "").upper())})


def parse_timetable(file_bytes: bytes, filename: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return {"term", "offered": [codes in the course directory], "unknown_codes": [...], "method"}."""
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        text, method = _excel_text(file_bytes), "excel"
    elif name.endswith(".pdf"):
        text, method = _pdf_text(file_bytes), "pdf_text"
    elif name.endswith((".csv", ".txt")):
        text, method = file_bytes.decode("utf-8", errors="ignore"), "plain_text"
    else:
        raise ValueError("Timetable must be a PDF, Excel, CSV or text file.")

    codes = extract_course_codes(text)
    if catalog is None:
        from app.services.advisor_tools import course_catalog

        catalog = course_catalog()
    offered, unknown = [], []
    for code in codes:
        course = catalog.get(code)
        if course:
            offered.append(course["course_code"])  # primary code of a cross-listed course
        else:
            unknown.append(code)
    return {
        "term": detect_term(filename, text[:2000]),
        "offered": sorted(set(offered)),
        "unknown_codes": unknown,
        "method": method,
    }
