"""Deterministic parser for IIIT-Delhi grade transcripts (text-layer PDFs).

IIITD transcripts put one field per line:

    RESULT OF SEMESTER 1 (August-December 2024)
    Course Code / Course / Credit / Grade / Grade Points
    CSE525
      Introduction to Graduate Algorithms
    4
    A
    36

Some exports put a whole row on one line ("CSE525 Introduction ... 4 A 36"); both
layouts are handled. Names and roll numbers are never captured.
"""

from __future__ import annotations

import re
from typing import Any

COURSE_CODE_RE = re.compile(r"^(?:[A-Z]{2,4}\s?-?\d{3}[A-Za-z]?)(?:\s*/\s*[A-Z]{2,4}\s?-?\d{3}[A-Za-z]?)*$")
GRADE_RE = re.compile(r"^(A\+|A-|A|B-|B|C-|C|D|F|S|X|I|W|NP|P)$")
TERM_HEADER_RE = re.compile(r"RESULT OF\s+(.+?)(?:\((.*?)\))?\s*$", re.IGNORECASE)
INLINE_ROW_RE = re.compile(
    r"^(?P<code>[A-Z]{2,4}\s?-?\d{3}[A-Za-z]?)\s+(?P<name>.+?)\s+(?P<credits>\d{1,2})\s+"
    r"(?P<grade>A\+|A-|A|B-|B|C-|C|D|F|S|X|I|W|NP|P)(?:\s+(?P<points>\d{1,3}(?:\.\d+)?))?\s*$"
)
SGPA_RE = re.compile(r"SGPA\s*:\s*([\d.]+)", re.IGNORECASE)
CGPA_RE = re.compile(r"CGPA\s*:\s*([\d.]+)", re.IGNORECASE)
PROGRAMME_RE = re.compile(r"Programme\s*:\s*(.*)", re.IGNORECASE)
# ERP "Assessment details" export: rows wrap across lines and credits are glued to
# the course type, e.g. "2RFM202z-Advanced Algorithms-Lecture-Mandatory (Core)2 A 8".
FLAT_ROW_RE = re.compile(
    r"(?<![A-Z])(?P<code>[A-Z]{2,4}\d{3}[a-z]?)\s*-\s*(?P<name>.+?)\s*(?P<credits>\d{1,2})\s*"
    r"(?P<grade>A\+|A-|A|B-|B|C-|C|D|F|S|X|I|W)\s+(?P<points>\d{1,3})(?!\d)"
)
_COURSE_TYPE_TAIL_RE = re.compile(
    r"(-?\s*\b(Lecture|Lab|Tutorial|Seminar|Project|Thesis|Independent Study)\b.*)$", re.IGNORECASE
)
ERP_PROGRAMME_RE = re.compile(r"M\.?\s?Tech\.?\s*\(?\s*(CSE|ECE|CB)\s*\)?\s*/\s*([A-Za-z]+)", re.IGNORECASE)
_PERSONAL_RE = re.compile(r"^\s*(name|roll\s*no|father|mother|dob|date of birth)\b", re.IGNORECASE)

GRADE_POINTS = {"A+": 10, "A": 10, "A-": 9, "B": 8, "B-": 7, "C": 6, "C-": 5, "D": 4, "F": 0}


def _clean_code(code: str) -> str:
    return re.sub(r"[\s\-]+", "", code.strip().upper())


def _term_label(header: str) -> str:
    match = TERM_HEADER_RE.search(header)
    if not match:
        return header.strip()
    label = match.group(1).strip().title()
    return label.replace("Semester ", "Sem ")


def _parse_flat_layout(lines: list[str]) -> list[dict[str, Any]]:
    courses: list[dict[str, Any]] = []
    term = ""
    buffer: list[str] = []

    def flush() -> None:
        flat = " ".join(buffer)
        for match in FLAT_ROW_RE.finditer(flat):
            name = _COURSE_TYPE_TAIL_RE.sub("", match["name"]).strip(" -")
            courses.append(_course(match["code"], name, match["credits"], match["grade"], term))
        buffer.clear()

    for line in lines:
        if _PERSONAL_RE.match(line) or line.lower().startswith("assessment details"):
            continue
        term_match = re.search(r"/\s*(Foundation Term|Semester\s*\d|Summer Term\s*\d?|Monsoon|Winter)\s*$", line, re.I)
        if term_match:
            flush()
            term = term_match.group(1).title().replace("Semester ", "Sem ")
            continue
        buffer.append(line)
    flush()
    return courses


def detect_program_scope(programme_text: str) -> str:
    """Map the transcript's programme line to a rule-registry scope ('' if unknown)."""
    text = (programme_text or "").lower()
    if not text:
        return ""
    if "research" in text:
        return "MTECH_RESEARCH_CSE"
    if re.search(r"\b(ai|artificial intelligence)\b", text):
        return "CSE_AI"
    if "cse" in text or "computer science" in text:
        return "CSE_GEN"
    return ""


def parse_transcript_text(text: str) -> dict[str, Any]:
    """Return {"courses": [...], "programme": str, "program_scope": str, "cgpa": float|None, "terms": [...]}."""
    lines = [line.strip() for line in (text or "").splitlines()]
    lines = [line for line in lines if line and not set(line) <= {"_", "-", " "}]

    courses: list[dict[str, Any]] = []
    terms: list[dict[str, Any]] = []
    programme = ""
    current_term = ""
    cgpa = None

    i = 0
    while i < len(lines):
        line = lines[i]

        if _PERSONAL_RE.match(line):
            i += 1
            continue

        programme_match = PROGRAMME_RE.match(line)
        if programme_match:
            value = programme_match.group(1).strip()
            if not value and i + 1 < len(lines) and ":" not in lines[i + 1]:
                value = lines[i + 1]
            programme = programme or value
            i += 1
            continue

        if line.upper().startswith("RESULT OF"):
            current_term = _term_label(line)
            terms.append({"term": current_term, "sgpa": None, "cgpa": None})
            i += 1
            continue

        sgpa = SGPA_RE.search(line)
        cg = CGPA_RE.search(line)
        if sgpa or cg:
            if terms:
                if sgpa:
                    terms[-1]["sgpa"] = float(sgpa.group(1))
                if cg:
                    terms[-1]["cgpa"] = float(cg.group(1))
            if cg:
                cgpa = float(cg.group(1))
            i += 1
            continue

        inline = INLINE_ROW_RE.match(line)
        if inline:
            courses.append(_course(inline["code"], inline["name"], inline["credits"], inline["grade"], current_term))
            i += 1
            continue

        if COURSE_CODE_RE.match(line):
            # Vertical layout: code, name (may wrap), credits, grade, [points].
            j = i + 1
            name_parts: list[str] = []
            while j < len(lines) and not re.fullmatch(r"\d{1,2}", lines[j]) and len(name_parts) < 3:
                if COURSE_CODE_RE.match(lines[j]):
                    break
                name_parts.append(lines[j])
                j += 1
            if j + 1 < len(lines) and re.fullmatch(r"\d{1,2}", lines[j]) and GRADE_RE.match(lines[j + 1]):
                courses.append(_course(line, " ".join(name_parts), lines[j], lines[j + 1], current_term))
                i = j + 2
                if i < len(lines) and re.fullmatch(r"\d{1,3}(?:\.\d+)?", lines[i]):
                    i += 1
                continue
        i += 1

    if not courses:
        courses = _parse_flat_layout(lines)
    if not programme:
        erp = ERP_PROGRAMME_RE.search(" ".join(lines))
        if erp:
            programme = f"M.Tech ({erp.group(1).upper()}) {erp.group(2).title()}"

    terms, estimated_cgpa = fill_missing_gpa(courses, terms)
    return {
        "courses": courses,
        "programme": programme,
        "program_scope": detect_program_scope(programme),
        "cgpa": cgpa if cgpa is not None else estimated_cgpa,
        "cgpa_estimated": cgpa is None and estimated_cgpa is not None,
        "terms": terms,
    }


# Foundation-term refresher courses do not count towards the degree CGPA.
_NON_GPA_PREFIXES = ("RFM",)


def _gpa(courses: list[dict[str, Any]]) -> float | None:
    graded = [
        c for c in courses
        if c.get("grade_points") is not None and c.get("credits")
        and not str(c.get("course_code", "")).startswith(_NON_GPA_PREFIXES)
    ]
    credits = sum(int(c["credits"]) for c in graded)
    if not credits:
        return None
    return round(sum(int(c["credits"]) * c["grade_points"] for c in graded) / credits, 2)


def fill_missing_gpa(
    courses: list[dict[str, Any]], terms: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float | None]:
    """Compute SGPA/CGPA from grade points x credits wherever the transcript omits them.

    Terms that come from the transcript keep their printed values; computed values are
    marked ``estimated`` so the UI can say so. Returns (terms, overall estimated CGPA).
    """
    order: list[str] = []
    for course in courses:
        term = course.get("semester") or ""
        if term and term not in order:
            order.append(term)
    by_label = {t["term"]: dict(t) for t in terms}
    for label in order:
        by_label.setdefault(label, {"term": label, "sgpa": None, "cgpa": None})
    ordered = [by_label[label] for label in order] + [t for k, t in by_label.items() if k not in order]

    seen: list[dict[str, Any]] = []
    for term in ordered:
        term_courses = [c for c in courses if (c.get("semester") or "") == term["term"]]
        seen.extend(term_courses)
        if term.get("sgpa") is None:
            sgpa = _gpa(term_courses)
            if sgpa is not None:
                term["sgpa"], term["estimated"] = sgpa, True
        if term.get("cgpa") is None:
            cumulative = _gpa(seen)
            if cumulative is not None:
                term["cgpa"], term["estimated"] = cumulative, True
    return ordered, _gpa(courses)


def _course(code: str, name: str, credits: str, grade: str, term: str) -> dict[str, Any]:
    grade = grade.strip().upper()
    return {
        "course_code": _clean_code(code),
        "course_name": re.sub(r"\s+", " ", name).strip(),
        "credits": int(credits),
        "grade": grade,
        "grade_points": GRADE_POINTS.get(grade),
        "semester": term,
        "passed": grade not in {"F", "X", "I", "W", "NP"},
    }
