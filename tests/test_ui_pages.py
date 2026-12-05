"""Smoke tests: every Streamlit page renders against a fake backend (no server, no LLM)."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.services.semester_planner import plan_to_completion  # noqa: E402
from app.services.trajectory import build_trajectory_tree  # noqa: E402
from app.ui import common  # noqa: E402

COURSES = [
    {"course_code": "CSE525", "course_name": "Course A", "credits": 4, "grade": "A", "grade_points": 10,
     "semester": "Sem 1"},
    {"course_code": "CSE543", "course_name": "Course B", "credits": 4, "grade": "B", "grade_points": 8,
     "semester": "Sem 1"},
]
PROFILE = {
    "profile_id": "p-test", "track": "CSE_AI", "goal": "placement", "cgpa": 8.2, "cgpa_estimated": False,
    "meta": {"interests": ["machine learning"]}, "courses": COURSES,
    "terms": [{"term": "Sem 1", "sgpa": 8.2, "cgpa": 8.2, "estimated": False}],
    "skills": [{"skill": "Python", "source": "resume"}], "answers": {}, "rules": None,
    "created_at": "2026-12-01", "updated_at": "2026-12-01",
}
QUESTION = {"id": "career_goal", "text": "Placement or research?", "effect": "Prunes a branch.",
            "options": ["placement", "research", "undecided"], "inferred": None}


def fake_api(method: str, path: str, *, timeout=None, **kwargs):
    if path == "/profile/p-test" and method == "GET":
        return PROFILE
    if path.endswith("/completeness"):
        return {"score": 50, "missing": [{"action": "Upload a recent resume", "improves": "company fit"}]}
    if path.endswith("/trajectory"):
        context = {"track": "CSE_AI", "cgpa": 8.2, "completed_courses": COURSES, "skills": ["Python"],
                   "interests": ["machine learning"], "answers": {}, "terms": PROFILE["terms"]}
        return build_trajectory_tree(context).model_dump()
    if path.endswith("/interview/next"):
        return {"answered": 0, "total": 8, "inferred": [], "question": QUESTION}
    if path.endswith("/plan"):
        return plan_to_completion("CSE_AI", COURSES, cgpa=8.2)
    if path == "/tracks":
        return {"tracks": common.FALLBACK_TRACKS}
    return {}


def _page(name: str) -> None:
    import streamlit as st

    from app.ui import common, courses_page, profile_page, trajectory_page

    common.init_state()
    st.session_state.pages = {}
    {"profile": profile_page.page, "trajectory": trajectory_page.page, "plan": courses_page.page}[name]()


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch):
    monkeypatch.setattr(common, "api", fake_api)


@pytest.mark.parametrize("name", ["profile", "trajectory", "plan"])
def test_page_renders_without_errors(name):
    at = AppTest.from_function(_page, args=(name,), default_timeout=120)
    at.query_params["profile_id"] = "p-test"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_trajectory_page_shows_interview_question():
    at = AppTest.from_function(_page, args=("trajectory",), default_timeout=120)
    at.query_params["profile_id"] = "p-test"
    at.run()
    labels = [b.label for b in at.button]
    assert {"Placement", "Research", "Undecided", "Skip"} <= set(labels)


def test_plan_page_without_profile_points_to_profile():
    at = AppTest.from_function(_page, args=("plan",), default_timeout=60)
    at.run()
    assert any("Upload your marksheet" in i.value for i in at.info)
