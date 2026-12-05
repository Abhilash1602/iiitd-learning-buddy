"""Local student profile: create, upload-and-extract, edit, delete.

Uploads here run extraction only (no agent graph), so the student sees and corrects what
was read before any advice is given. Everything is stored in the local SQLite file.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.core.config import SPECIALIZATIONS
from app.memory import profile_store
from app.services import profile_service
from app.services.document_extractor import extract_upload_file_data
from app.services.timetable_parser import parse_timetable
from app.services.transcript_parser import GRADE_POINTS, fill_missing_gpa

router = APIRouter(prefix="/profile", tags=["profile"])

UploadKind = Literal["marksheet", "resume", "timetable"]


class ProfileCreate(BaseModel):
    track: str = ""
    goal: str = ""


class CourseRow(BaseModel):
    course_code: str
    course_name: str = ""
    credits: Optional[int] = None
    grade: str = ""
    semester: str = ""


class ProfileUpdate(BaseModel):
    track: Optional[str] = None
    goal: Optional[str] = None
    courses: Optional[list[CourseRow]] = None
    skills: Optional[list[str]] = None
    interests: Optional[list[str]] = None
    cgpa: Optional[float] = None


def _require(profile_id: str) -> dict[str, Any]:
    profile = profile_store.get_profile(profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found on this machine.")
    return profile


def _view(profile_id: str) -> dict[str, Any]:
    profile = _require(profile_id)
    return {**profile, "completeness": profile_service.completeness(profile)}


@router.post("")
def create_profile(body: ProfileCreate):
    if body.track and body.track not in SPECIALIZATIONS:
        raise HTTPException(status_code=422, detail=f"Unknown track {body.track!r}.")
    return _view(profile_store.create_profile(body.track, body.goal))


@router.get("/{profile_id}")
def get_profile(profile_id: str):
    return _view(profile_id)


@router.put("/{profile_id}")
def update_profile(profile_id: str, body: ProfileUpdate):
    profile = _require(profile_id)
    if body.track is not None and body.track and body.track not in SPECIALIZATIONS:
        raise HTTPException(status_code=422, detail=f"Unknown track {body.track!r}.")
    meta: dict[str, Any] = {}
    if body.courses is not None:
        rows = []
        for row in body.courses:
            grade = row.grade.strip().upper()
            rows.append({**row.model_dump(), "grade": grade, "grade_points": GRADE_POINTS.get(grade),
                         "source": "user"})
        profile_store.replace_courses(profile_id, rows, source="user")
        # Recompute term GPAs from the edited rows (printed values are no longer authoritative).
        terms, cgpa = fill_missing_gpa(rows, [])
        profile_store.replace_terms(profile_id, terms)
        meta.update({"cgpa": cgpa, "cgpa_estimated": True})
    if body.cgpa is not None:
        meta.update({"cgpa": body.cgpa, "cgpa_estimated": False})
    if body.interests is not None:
        meta["interests"] = [i.strip() for i in body.interests if i.strip()]
    if body.skills is not None:
        profile_store.set_skills(profile_id, body.skills, source="user")
        resume_skills = {s["skill"] for s in profile["skills"] if s["source"] == "resume"}
        removed = resume_skills - set(body.skills)
        if removed:  # the student un-ticked skills the resume parser found
            kept = [s for s in resume_skills if s not in removed]
            profile_store.set_skills(profile_id, kept, source="resume")
    profile_store.update_profile(profile_id, track=body.track, goal=body.goal, meta=meta)
    return _view(profile_id)


@router.delete("/{profile_id}")
def delete_profile(profile_id: str):
    deleted = profile_store.delete_profile(profile_id)
    if not any(deleted.values()):
        raise HTTPException(status_code=404, detail="Profile not found on this machine.")
    return {"profile_id": profile_id, "deleted": deleted}


@router.get("/{profile_id}/completeness")
def get_completeness(profile_id: str):
    return profile_service.completeness(_require(profile_id))


@router.post("/{profile_id}/upload")
async def upload(profile_id: str, kind: UploadKind = Form(...), file: UploadFile = File(...)):
    _require(profile_id)
    if kind == "timetable":
        data = await file.read()
        try:
            parsed = parse_timetable(data, file.filename or "")
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        result = profile_service.apply_timetable(profile_id, parsed)
    else:
        expected = "transcript" if kind == "marksheet" else "resume"
        extracted = await extract_upload_file_data(file, expected_document_type=expected)
        if extracted.get("extraction_method") == "unsupported":
            raise HTTPException(status_code=422, detail="Upload a PDF, DOCX or TXT file.")
        if kind == "marksheet":
            result = profile_service.apply_marksheet(profile_id, extracted)
        else:
            result = profile_service.apply_resume(profile_id, extracted)
        result["extraction_method"] = extracted.get("extraction_method")
    return {"kind": kind, "result": result, "profile": _view(profile_id)}
