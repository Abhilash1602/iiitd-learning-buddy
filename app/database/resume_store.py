import json
import re
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MASTER_RESUMES_PATH = PROCESSED_DIR / "master_resumes.json"


def build_resume_key(student_roll_number: str | None, filename: str | None) -> str:
    if student_roll_number and student_roll_number.strip():
        return student_roll_number.strip().upper()

    stem = Path(filename or "uploaded_resume").stem
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return cleaned or "uploaded_resume"


def load_resume_database() -> Dict[str, Any]:
    if not MASTER_RESUMES_PATH.exists():
        return {}

    try:
        with MASTER_RESUMES_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def upsert_resume_record(
    student_roll_number: str | None,
    filename: str | None,
    extracted_resume: Dict[str, Any],
) -> Dict[str, Any]:
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        db = load_resume_database()
        record_key = build_resume_key(student_roll_number, filename)
        db[record_key] = extracted_resume

        with MASTER_RESUMES_PATH.open("w", encoding="utf-8") as file:
            json.dump(db, file, indent=4)

        return {
            "resume_stored": True,
            "record_key": record_key,
            "stored_path": str(MASTER_RESUMES_PATH),
        }

    except Exception as e:
        return {
            "resume_stored": False,
            "record_key": None,
            "stored_path": str(MASTER_RESUMES_PATH),
            "message": str(e),
        }
