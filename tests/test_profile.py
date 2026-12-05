"""Local student profile: storage, GPA computation, timetable parsing and the /profile API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.memory import profile_store
from app.routes.main import app
from app.services import profile_service
from app.services.timetable_parser import parse_timetable
from app.services.transcript_parser import fill_missing_gpa, parse_transcript_text

FIXTURES = Path(__file__).resolve().parents[1] / "eval" / "fixtures"


def test_gpa_is_computed_when_marksheet_omits_it():
    courses = [
        {"course_code": "CSE525", "credits": 4, "grade_points": 10, "semester": "Sem 1"},
        {"course_code": "CSE542", "credits": 4, "grade_points": 8, "semester": "Sem 1"},
        {"course_code": "RFM202", "credits": 2, "grade_points": 4, "semester": "Foundation Term"},
        {"course_code": "CSE543", "credits": 4, "grade_points": 7, "semester": "Sem 2"},
    ]
    terms, cgpa = fill_missing_gpa(courses, [])
    by_term = {t["term"]: t for t in terms}
    assert by_term["Sem 1"]["sgpa"] == 9.0 and by_term["Sem 1"]["estimated"]
    assert by_term["Sem 2"]["cgpa"] == 8.33  # (40 + 32 + 28) / 12; refresher excluded
    assert by_term["Foundation Term"]["sgpa"] is None
    assert cgpa == 8.33


def test_printed_gpa_is_kept():
    parsed = parse_transcript_text((FIXTURES / "transcript_ai_sem2.txt").read_text())
    assert parsed["cgpa"] == 8.8 and not parsed["cgpa_estimated"]
    assert not any(t.get("estimated") for t in parsed["terms"])


def test_timetable_parser_maps_to_catalog_codes():
    text = "Winter Semester 2026 timetable\nMon 9:30 CSE 543 ML  C101\nTue CSE-546 RL\nXYZ999 Unknown"
    parsed = parse_timetable(text.encode(), "TT_Winter_2026.txt")
    assert parsed["term"] == "Winter"
    # Cross-listed: the primary code is whichever the course directory lists first (AI501 since 2026).
    assert {"AI501", "ECE363", "CSE543"} & set(parsed["offered"])
    assert "XYZ999" in parsed["unknown_codes"]
    with pytest.raises(ValueError):
        parse_timetable(b"", "timetable.png")


def test_profile_store_roundtrip_and_delete():
    pid = profile_store.create_profile("CSE_AI", "Placement")
    profile_store.replace_courses(pid, [{"course_code": "cse 525", "credits": 4, "grade": "a", "semester": "Sem 1"}])
    profile_store.set_skills(pid, ["Python", "PyTorch"], source="resume")
    profile_store.set_answer(pid, "goal_research", "no", source="inferred", confidence=0.9)
    profile = profile_store.get_profile(pid)
    assert profile["courses"][0]["course_code"] == "CSE525"
    assert profile_store.skill_names(profile) == ["PyTorch", "Python"]
    assert profile["answers"]["goal_research"] == {"answer": "no", "source": "inferred", "confidence": 0.9}
    deleted = profile_store.delete_profile(pid)
    assert deleted["profiles"] == 1 and deleted["profile_courses"] == 1
    assert profile_store.get_profile(pid) is None


def test_resume_highlights_lean_and_interests():
    highlights = profile_service.resume_highlights({
        "skills": ["Python", "PyTorch", "NLP", "Docker"],
        "projects": [{"name": "Chatbot", "description": "RAG with LangChain", "technologies": ["Python"]}],
        "interests": [],
    })
    assert highlights["skill_lean"]["lean"] == "AI/ML"
    assert "deep learning" in highlights["interests"]
    assert highlights["projects"][0]["skills"]


@pytest.fixture
def client(monkeypatch):
    from app.services import llm_service

    def no_llm(*_, **__):
        raise llm_service.LLMError("no model in unit tests")

    monkeypatch.setattr(llm_service, "call_llm_json", no_llm)
    return TestClient(app)


def test_profile_api_upload_edit_delete(client):
    profile = client.post("/profile", json={"track": "CSE_AI"}).json()
    pid = profile["profile_id"]
    assert profile["completeness"]["score"] == 10

    marksheet = (FIXTURES / "transcript_ai_sem2.txt").read_bytes()
    body = client.post(f"/profile/{pid}/upload", data={"kind": "marksheet"},
                       files={"file": ("marksheet.txt", marksheet, "text/plain")}).json()
    assert body["result"]["courses"] == 5 and body["result"]["cgpa"] == 8.8

    resume = (FIXTURES / "resume_ml.txt").read_bytes()
    body = client.post(f"/profile/{pid}/upload", data={"kind": "resume"},
                       files={"file": ("resume.txt", resume, "text/plain")}).json()
    assert "Python" in body["result"]["highlights"]["top_skills"]
    assert body["profile"]["completeness"]["score"] >= 60

    edited = client.put(f"/profile/{pid}", json={
        "courses": [{"course_code": "CSE525", "grade": "B", "credits": 4, "semester": "Sem 1"}],
        "interests": ["computer vision"],
    }).json()
    assert edited["cgpa"] == 8.0 and edited["cgpa_estimated"]
    assert edited["meta"]["interests"] == ["computer vision"]

    assert client.put(f"/profile/{pid}", json={"track": "NOPE"}).status_code == 422
    assert client.delete(f"/profile/{pid}").status_code == 200
    assert client.get(f"/profile/{pid}").status_code == 404
    assert client.delete(f"/profile/{pid}").status_code == 404
