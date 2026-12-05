"""Text and structure extraction for uploaded resumes, transcripts and regulations.

Pipeline
--------
1. Text: pypdf text layer -> PyMuPDF text layer -> Tesseract OCR (scans only).
2. Routing: the declared upload slot (``expected_document_type``) decides the
   document type; filename/keyword heuristics are only used when it is missing.
3. Transcripts: deterministic parser (app/services/transcript_parser.py). If a
   scanned transcript yields no rows and ``VISION_MODEL`` is set, pages are sent to
   an Ollama vision model. Failures never fail the request.
4. Resumes: one JSON-mode LLM call, plus deterministic skill extraction so
   matching works even when the model misses a skill.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from io import BytesIO
from typing import Any, Dict, List, Optional

import requests
from fastapi import UploadFile

from app.core.config import settings
from app.services.json_utils import extract_json
from app.services.skill_normalizer import extract_skills
from app.services.transcript_parser import GRADE_POINTS, fill_missing_gpa, parse_transcript_text

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from docx import Document
except ImportError:  # pragma: no cover
    Document = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def _pypdf_text(file_bytes: bytes) -> str:
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(BytesIO(file_bytes))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    except Exception as error:
        logger.info("pypdf could not read PDF: %s", error)
        return ""


def _pymupdf_text(file_bytes: bytes) -> str:
    if fitz is None:
        return ""
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as document:
            return "\n\n".join(page.get_text().strip() for page in document).strip()
    except Exception as error:
        logger.info("PyMuPDF could not read PDF: %s", error)
        return ""


def is_text_bad(extracted_text: str) -> bool:
    return not extracted_text or len(extracted_text.strip()) < 100


def extract_pdf_text(file_bytes: bytes) -> str:
    """Text layer of a PDF (pypdf first, PyMuPDF as a second opinion)."""
    text = _pypdf_text(file_bytes)
    if is_text_bad(text):
        alternative = _pymupdf_text(file_bytes)
        if len(alternative.strip()) > len(text.strip()):
            text = alternative
    return text


def _pdf_page_images(file_bytes: bytes, dpi: int = 150, max_side: int = 1600) -> List[Any]:
    if fitz is None or Image is None:
        return []
    images = []
    with fitz.open(stream=file_bytes, filetype="pdf") as document:
        for page in document:
            pix = page.get_pixmap(dpi=dpi)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            image.thumbnail((max_side, max_side))
            images.append(image)
    return images


def extract_pdf_text_with_ocr(file_bytes: bytes) -> str:
    """OCR for scanned PDFs. Returns "" when Tesseract is unavailable."""
    if pytesseract is None:
        return ""
    try:
        parts = [pytesseract.image_to_string(image).strip() for image in _pdf_page_images(file_bytes, dpi=200)]
    except Exception as error:  # missing tesseract binary, bad PDF, ...
        logger.info("OCR unavailable: %s", error)
        return ""
    return "\n\n".join(part for part in parts if part).strip()


def extract_docx_text(file_bytes: bytes) -> str:
    if Document is None:
        return ""
    document = Document(BytesIO(file_bytes))
    parts = [para.text.strip() for para in document.paragraphs if para.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


# --------------------------------------------------------------------------- #
# Heuristics (only when the upload slot does not say what the file is)
# --------------------------------------------------------------------------- #
def is_likely_transcript(text: str, filename: str) -> bool:
    filename = (filename or "").lower()
    if "transcript" in filename or "grade" in filename:
        return True
    text_lower = (text or "").lower()
    keywords = ["course code", "grade points", "sgpa", "cgpa", "result of semester", "assessment details"]
    return sum(1 for kw in keywords if kw in text_lower) >= 2


def is_likely_resume(text: str, filename: str) -> bool:
    filename = (filename or "").lower()
    if "resume" in filename or filename.startswith("cv") or "_cv" in filename:
        return True
    text_lower = (text or "").lower()
    keywords = ["education", "skills", "experience", "projects", "internship", "achievements"]
    return sum(1 for kw in keywords if kw in text_lower) >= 3


# --------------------------------------------------------------------------- #
# Resumes
# --------------------------------------------------------------------------- #
# Only fields the advisor uses. Hometown and school names are deliberately not
# extracted; 10th/12th marks stay because company eligibility depends on them.
RESUME_JSON_TEMPLATE: Dict[str, Any] = {
    "skills": [],
    "work_experience": [],
    "projects": [],
    "10th": {"marks": "N/A"},
    "12th": {"marks": "N/A"},
    "bachelors_cgpa": "N/A",
    "interests": [],
}

RESUME_PROMPT_EXAMPLE = {
    "skills": ["Python", "PyTorch", "SQL"],
    "work_experience": [{"company": "Acme", "role": "ML Intern", "description": "Built a churn model"}],
    "projects": [{"name": "RAG chatbot", "description": "Course Q&A bot", "technologies": ["LangChain", "FAISS"]}],
    "10th": {"marks": "92%"},
    "12th": {"marks": "88%"},
    "bachelors_cgpa": "8.1",
    "interests": ["NLP", "Recommender systems"],
}


def _str(value: Any, default: str = "N/A") -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


def normalize_resume_json(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        data = {}
    normalized: Dict[str, Any] = json.loads(json.dumps(RESUME_JSON_TEMPLATE))

    skills = data.get("skills", [])
    if isinstance(skills, str):
        skills = [part.strip() for part in skills.split(",")]
    normalized["skills"] = [str(s).strip() for s in skills if str(s).strip()] if isinstance(skills, list) else []

    interests = data.get("interests", [])
    normalized["interests"] = [str(s).strip() for s in interests if str(s).strip()] if isinstance(interests, list) else []

    for key in ("10th", "12th"):
        value = data.get(key, {})
        marks = value.get("marks") if isinstance(value, dict) else value
        normalized[key] = {"marks": _str(marks)}
    normalized["bachelors_cgpa"] = _str(data.get("bachelors_cgpa"))

    normalized["work_experience"] = [
        {
            "company": _str(item.get("company")),
            "role": _str(item.get("role")),
            "description": _str(item.get("description"), ""),
        }
        for item in data.get("work_experience", []) or []
        if isinstance(item, dict)
    ]
    normalized["projects"] = [
        {
            "name": _str(item.get("name") or item.get("title")),
            "description": _str(item.get("description"), ""),
            "technologies": item.get("technologies", []) if isinstance(item.get("technologies"), list) else [],
        }
        for item in data.get("projects", []) or []
        if isinstance(item, dict)
    ]
    return normalized


def clean_resume_json_response(raw_text: str) -> Dict[str, Any]:
    return normalize_resume_json(extract_json(raw_text))


def build_resume_prompt(raw_text: str) -> str:
    return f"""
Extract these fields from the resume below. Return ONLY one JSON object with exactly these keys.

Example of the format (values are illustrative):
{json.dumps(RESUME_PROMPT_EXAMPLE, indent=2)}

Rules:
1. Use only information written in the resume. Never invent values.
2. "skills": every technical skill, language, framework and tool mentioned anywhere.
3. Missing strings are "N/A"; missing lists are [].
4. Project and work descriptions: one short sentence each.
5. Do not include names, addresses, phone numbers, e-mails or school names.

Resume text:
{raw_text[:12000]}
""".strip()


def extract_resume_structured_data_from_text(raw_text: str) -> Dict[str, Any]:
    if not raw_text or not raw_text.strip():
        return normalize_resume_json({})

    from app.services.llm_service import LLMError, call_llm_json

    try:
        parsed = call_llm_json(
            build_resume_prompt(raw_text),
            system_prompt="You extract structured fields from resumes and return only valid JSON.",
            role="planner",
        )
    except (LLMError, requests.RequestException) as error:
        logger.warning("Resume LLM extraction failed (%s); using skill extraction only", error)
        parsed = {}

    resume = normalize_resume_json(parsed)
    # Deterministic safety net: canonical skills found in the raw text.
    detected = extract_skills(raw_text)
    resume["canonical_skills"] = extract_skills([*resume["skills"], *detected])
    for skill in detected:
        if skill not in resume["skills"]:
            resume["skills"].append(skill)
    return resume


# --------------------------------------------------------------------------- #
# Transcripts
# --------------------------------------------------------------------------- #
TRANSCRIPT_VISION_PROMPT = (
    "Extract every course row from this transcript page. Return ONLY JSON: "
    '{"courses": [{"course_code": "CSE543", "course_name": "Machine Learning", '
    '"credits": 4, "grade": "A", "semester": "Sem 1"}]}. '
    "Copy values exactly as printed. Do not include the student's name or roll number. "
    'If the page has no courses return {"courses": []}.'
)


def _vision_transcript_rows(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Optional: read scanned transcripts with an Ollama vision model."""
    if not settings.VISION_MODEL:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        for image in _pdf_page_images(file_bytes):
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            response = requests.post(
                f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                json={
                    "model": settings.VISION_MODEL,
                    "stream": False,
                    "format": "json",
                    "think": False,
                    "messages": [{
                        "role": "user",
                        "content": TRANSCRIPT_VISION_PROMPT,
                        "images": [base64.b64encode(buffer.getvalue()).decode("ascii")],
                    }],
                    "options": {"temperature": 0},
                },
                timeout=settings.REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            content = (response.json().get("message") or {}).get("content", "")
            courses = extract_json(content).get("courses", [])
            rows.extend(row for row in courses if isinstance(row, dict) and row.get("course_code"))
    except Exception as error:
        logger.warning("Vision transcript extraction failed: %s", error)
    return rows


def _normalize_vision_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    code = re.sub(r"[\s\-]+", "", str(row.get("course_code") or "")).upper()
    grade = str(row.get("grade") or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{2,4}\d{3}[A-Z]?", code):
        return None
    try:
        credits = int(float(row.get("credits")))
    except (TypeError, ValueError):
        credits = None
    return {
        "course_code": code,
        "course_name": str(row.get("course_name") or "").strip(),
        "credits": credits,
        "grade": grade,
        "grade_points": GRADE_POINTS.get(grade),
        "semester": str(row.get("semester") or "").strip(),
        "passed": grade not in {"F", "X", "I", "W", "NP"},
    }


def extract_transcript_data(raw_text: str, file_bytes: Optional[bytes]) -> Dict[str, Any]:
    parsed = parse_transcript_text(raw_text)
    rows = parsed["courses"]
    terms, cgpa, cgpa_estimated = parsed["terms"], parsed["cgpa"], parsed.get("cgpa_estimated", False)
    method = "transcript_parser"
    if not rows and file_bytes:
        rows = [_normalize_vision_row(row) for row in _vision_transcript_rows(file_bytes)]
        rows = [row for row in rows if row]
        method = "vision_model" if rows else "transcript_parser_empty"
        if rows:
            terms, estimated = fill_missing_gpa(rows, terms)
            if cgpa is None:
                cgpa, cgpa_estimated = estimated, estimated is not None
    return {
        "structured_data": rows,
        "transcript_meta": {
            "programme": parsed["programme"],
            "program_scope": parsed["program_scope"],
            "cgpa": cgpa,
            "cgpa_estimated": cgpa_estimated,
            "terms": terms,
            "course_count": len(rows),
        },
        "extraction_method": method,
    }


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _empty(method: str = "none") -> Dict[str, Any]:
    return {"raw_text": "", "structured_data": [], "document_type": "unknown", "extraction_method": method}


async def extract_upload_file_data(
    upload_file: Optional[UploadFile],
    expected_document_type: Optional[str] = None,
) -> Dict[str, Any]:
    if upload_file is None:
        return _empty()

    file_bytes = await upload_file.read()
    if not file_bytes:
        return _empty()

    filename = (getattr(upload_file, "filename", None) or "").lower()
    file_bytes_for_vision: Optional[bytes] = None

    if filename.endswith(".docx"):
        raw_text = extract_docx_text(file_bytes)
        text_method = "docx"
    elif filename.endswith(".pdf"):
        raw_text = extract_pdf_text(file_bytes)
        text_method = "pdf_text"
        if is_text_bad(raw_text):
            ocr_text = extract_pdf_text_with_ocr(file_bytes)
            if len(ocr_text) > len(raw_text):
                raw_text, text_method = ocr_text, "ocr"
        file_bytes_for_vision = file_bytes
    elif filename.endswith((".txt", ".md")):
        raw_text = file_bytes.decode("utf-8", errors="ignore")
        text_method = "plain_text"
    else:
        return _empty("unsupported")

    document_type = (expected_document_type or "").lower()
    if not document_type:
        if is_likely_transcript(raw_text, filename):
            document_type = "transcript"
        elif is_likely_resume(raw_text, filename):
            document_type = "resume"
        else:
            document_type = "unknown"

    if document_type == "resume":
        return {
            "raw_text": raw_text,
            "structured_data": extract_resume_structured_data_from_text(raw_text),
            "document_type": "resume",
            "extraction_method": f"{text_method}+resume_json",
        }

    if document_type == "transcript":
        transcript = extract_transcript_data(raw_text, file_bytes_for_vision)
        return {
            "raw_text": raw_text,
            "structured_data": transcript["structured_data"],
            "transcript_meta": transcript["transcript_meta"],
            "document_type": "transcript",
            "extraction_method": f"{text_method}+{transcript['extraction_method']}",
        }

    return {
        "raw_text": raw_text,
        "structured_data": [],
        "document_type": document_type,
        "extraction_method": text_method,
    }
