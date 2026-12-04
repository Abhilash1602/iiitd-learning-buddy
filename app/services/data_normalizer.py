import hashlib
import hmac
import json
import os
import re
from typing import Any


def is_missing(value: Any) -> bool:
    if value is None:
        return True

    text = str(value).strip()
    return text == "" or text.lower() in {"na", "n/a", "none", "null", "nan"}


def normalize_student_roll_number(value: Any) -> str:
    if is_missing(value):
        return ""
    return str(value).strip().upper()


def hash_student_id(value: Any, salt: str | None = None) -> str:
    """Return a stable pseudonymous student id: ``Student_<16 hex>``.

    This is the single hashing scheme for every private-data script. It uses
    HMAC-SHA256 keyed with ``SECRET_SALT`` from the environment, so ids cannot be
    reversed by hashing the small space of possible roll numbers without the salt.
    Pseudonymous ids are still personal data: they must never leave the private
    pipeline (see scripts/build_knowledge_pack.py).
    """
    roll = normalize_student_roll_number(value)
    if not roll:
        return ""
    key = salt if salt is not None else os.getenv("SECRET_SALT", "")
    if not key:
        raise ValueError("SECRET_SALT is not set. Add it to .env before hashing student ids.")
    digest = hmac.new(key.encode("utf-8"), roll.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"Student_{digest[:16].upper()}"


def normalize_course_code(value: Any) -> str:
    if is_missing(value):
        return ""

    text = str(value).strip().upper()
    text = re.sub(r"[\s\-]+", "", text)
    return text


def normalize_company_name(value: Any) -> str:
    if is_missing(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def normalize_professor_name(value: Any) -> str:
    if is_missing(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def safe_float(value: Any) -> float | None:
    if is_missing(value):
        return None

    try:
        return float(str(value).strip())
    except Exception:
        return None


def safe_int(value: Any) -> int | None:
    if is_missing(value):
        return None

    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def split_multi_value_text(value: Any) -> list[str]:
    if is_missing(value):
        return []

    text = str(value).strip()
    parts = re.split(r"[,;/\n&]+|\band\b", text, flags=re.IGNORECASE)

    cleaned: list[str] = []
    seen = set()

    for part in parts:
        item = re.sub(r"\s+", " ", part).strip()
        if not item:
            continue

        key = item.lower()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(item)

    return cleaned


def parse_skill_list(value: Any) -> list[str]:
    skills: list[str] = []
    seen = set()

    for item in split_multi_value_text(value):
        skill = item.lower().strip()
        if not skill:
            continue
        if skill in seen:
            continue

        seen.add(skill)
        skills.append(skill)

    return skills


def parse_professor_list(value: Any) -> list[str]:
    professors: list[str] = []
    seen = set()

    for item in split_multi_value_text(value):
        name = normalize_professor_name(item)
        if not name:
            continue
        if name.lower() in seen:
            continue

        seen.add(name.lower())
        professors.append(name)

    return professors


def extract_course_codes(value: Any) -> list[str]:
    if is_missing(value):
        return []

    text = str(value)
    matches = re.findall(r"[A-Za-z]{2,}\s*-?\s*\d{2,}[A-Za-z0-9]*", text)

    codes: list[str] = []
    seen = set()

    for match in matches:
        code = normalize_course_code(match)
        if not code:
            continue
        if code in seen:
            continue

        seen.add(code)
        codes.append(code)

    return codes


def parse_grade_distribution(value: Any) -> dict[str, int]:
    if is_missing(value):
        return {}

    raw = str(value).strip()

    try:
        parsed = json.loads(raw)
    except Exception:
        return {}

    if not isinstance(parsed, dict):
        return {}

    normalized: dict[str, int] = {}

    for key, item in parsed.items():
        grade = str(key).strip().upper()
        count = safe_int(item)
        if not grade or count is None:
            continue
        normalized[grade] = count

    return normalized


def extract_numeric_ctc(value: Any) -> float | None:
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


def has_word(text: Any, word: str) -> bool:
    """Whole-word, case-insensitive match ("ai" matches "AI track", not "explain")."""
    return re.search(rf"(?<![a-z0-9]){re.escape(word.lower())}(?![a-z0-9])", str(text or "").lower()) is not None
