from pathlib import Path

from app.prompts.tool_answers import build_tool_academic_answer, drop_completed_courses
from app.services import advisor_tools
from app.services.transcript_parser import parse_transcript_text

FIXTURE = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "transcript_ai_sem2.txt"


def _rows():
    return parse_transcript_text(FIXTURE.read_text())["courses"]


def test_drop_completed_courses_handles_cross_listing():
    analysis = {"eligible_next_courses": [{"course_code": "CSE643"}, {"course_code": "ECE563"},
                                          {"course_code": "CSE564"}]}
    cleaned = drop_completed_courses(analysis, _rows())  # CSE543 on transcript == ECE563
    assert [c["course_code"] for c in cleaned["eligible_next_courses"]] == ["CSE564"]


def test_tool_answer_never_recommends_completed_courses():
    rows = _rows()
    results = {
        "program_name": "M.Tech CSE (AI Specialization)",
        "transcript_courses": len(rows),
        "degree_audit": advisor_tools.degree_audit("CSE_AI", rows),
        "course_recommendations": advisor_tools.recommend_courses("CSE_AI", rows),
    }
    payload = build_tool_academic_answer(results)
    answer = payload["final_answer"]
    assert "48 credits" in answer and "20 remain" in answer
    recommended = answer.split("Good next courses:")[1]
    for code in ("CSE643", "CSE525", "CSE543", "CSE641", "CSE508"):
        assert code not in recommended
    assert build_tool_academic_answer({}) is None
