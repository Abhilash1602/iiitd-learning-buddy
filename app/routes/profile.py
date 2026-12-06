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


# --------------------------------------------------------------------------- #
# Semester plan and regulation rules
# --------------------------------------------------------------------------- #
class PlanRequest(BaseModel):
    option: Optional[str] = None
    ta_semesters: list[int] | bool = []
    allow_overload: Optional[bool] = None
    prefer_grade_safe: Optional[bool] = None


def plan_for_profile(profile: dict[str, Any], body: PlanRequest | None = None) -> dict[str, Any]:
    from app.services.semester_planner import plan_to_completion

    body = body or PlanRequest()
    context = profile_service.profile_context(profile)
    answers = context["answers"]
    ta = body.ta_semesters
    if ta == [] and answers.get("will_ta") == "yes":
        ta = True
    offered = {context["offered_term"]: context["offered_courses"]} if context["offered_term"] else None
    return plan_to_completion(
        context["track"] or "CSE_GEN", context["completed_courses"], cgpa=context["cgpa"], option=body.option,
        ta_semesters=ta, allow_overload=body.allow_overload, interests=context["interests"],
        prefer_grade_safe=body.prefer_grade_safe if body.prefer_grade_safe is not None
        else answers.get("grade_safe_electives") == "yes",
        offered=offered, custom_rules=profile.get("rules"),
    )


@router.post("/{profile_id}/plan")
def semester_plan(profile_id: str, body: PlanRequest):
    return plan_for_profile(_require(profile_id), body)


@router.post("/{profile_id}/regulation")
async def upload_regulation(profile_id: str, file: UploadFile = File(...)):
    """Extract rules from a regulation PDF. They are stored as pending until the student accepts them."""
    from starlette.concurrency import run_in_threadpool

    from app.services.regulation_extractor import extract_program_rules

    profile = _require(profile_id)
    data = await file.read()
    extraction = await run_in_threadpool(extract_program_rules, data, file.filename or "regulation.pdf",
                                         scope=profile.get("track") or "")
    profile_store.update_profile(profile_id, meta={"pending_rules": extraction})
    return extraction


class AcceptRules(BaseModel):
    accepted_keys: Optional[list[str]] = None  # None = every found-and-confirmed rule
    include_buckets: bool = False  # buckets read from prose are often incomplete; opt in


@router.put("/{profile_id}/rules")
def accept_rules(profile_id: str, body: AcceptRules):
    from app.services.regulation_extractor import accepted_overrides

    profile = _require(profile_id)
    pending = (profile.get("meta") or {}).get("pending_rules")
    if not pending:
        raise HTTPException(status_code=409, detail="Upload a regulation PDF first.")
    overrides = accepted_overrides(pending, body.accepted_keys, include_buckets=body.include_buckets)
    profile_store.save_rules(profile_id, overrides)
    return _view(profile_id)


@router.delete("/{profile_id}/rules")
def reset_rules(profile_id: str):
    _require(profile_id)
    profile_store.save_rules(profile_id, None)
    return _view(profile_id)


@router.get("/{profile_id}/trajectory")
def trajectory(profile_id: str):
    from app.services.trajectory import build_trajectory_tree

    profile = _require(profile_id)
    return build_trajectory_tree(profile_service.profile_context(profile)).model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Yes/no interview (decision agent)
# --------------------------------------------------------------------------- #
@router.get("/{profile_id}/interview/next")
def interview_next(profile_id: str, infer: bool = True):
    from app.services import interview

    _require(profile_id)
    return interview.next_question(profile_id, infer=infer)


class InterviewAnswer(BaseModel):
    question_id: str
    answer: str


@router.post("/{profile_id}/interview/answer")
def interview_answer(profile_id: str, body: InterviewAnswer):
    from app.services import interview

    _require(profile_id)
    try:
        interview.answer(profile_id, body.question_id, body.answer)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Unknown question {body.question_id!r}.") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _view(profile_id)


@router.delete("/{profile_id}/interview/{question_id}")
def interview_reset(profile_id: str, question_id: str):
    _require(profile_id)
    profile_store.clear_answer(profile_id, question_id)
    return _view(profile_id)
