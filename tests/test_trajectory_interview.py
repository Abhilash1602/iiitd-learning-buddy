"""Trajectory tree (from pack aggregates) and the yes/no interview (decision agent mocked)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.memory import profile_store
from app.routes.main import app
from app.services import decision_service, interview, knowledge_pack, trajectory
from app.services.privacy_checks import LEAK_PATTERNS
from app.services.transcript_parser import parse_transcript_text

FIXTURES = Path(__file__).resolve().parents[1] / "eval" / "fixtures"


def _context(**overrides):
    parsed = parse_transcript_text((FIXTURES / "transcript_gen_sem1.txt").read_text())
    base = {"track": "CSE_AI", "cgpa": 8.2, "completed_courses": parsed["courses"],
            "skills": ["Python", "PyTorch", "NLP", "SQL"], "interests": [], "answers": {},
            "skill_lean": {"lean": "AI/ML"}}
    return {**base, **overrides}


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def test_pack_trajectory_stats_are_aggregate_only():
    stats = knowledge_pack.read_json("trajectory_stats.json")
    assert stats["k_anonymity"] >= 5 and stats["min_band_size"] >= 10
    text = json.dumps(stats)
    assert not any(pattern.search(text) for pattern in LEAK_PATTERNS.values())
    for band in stats["cgpa_bands"] + list(stats["split_7_5"].values()):
        if "rate" in band:
            assert 0.1 <= band["rate"] <= 0.9  # clipped: no band reads "everyone" or "no one"
            assert band["n_band"] in ("10-24", "25+")
        for share in ((band.get("role_mix") or {}).get("shares") or {}).values():
            assert share == "<5" or 0 <= share <= 1


def test_tree_shape_highlight_and_split():
    tree = trajectory.build_trajectory_tree(_context(cgpa=8.2))
    scenarios = tree.root.children
    assert [s.label for s in scenarios] == ["Sem-2 CGPA >= 7.5", "Sem-2 CGPA < 7.5"]
    assert scenarios[0].highlighted and not scenarios[1].highlighted
    assert [g.label for g in scenarios[0].children] == ["AI/ML placement", "SDE placement", "Research / thesis"]
    assert scenarios[0].children[0].highlighted  # AI/ML lean from skills
    # The low-CGPA branch recommends grade-friendly courses.
    assert scenarios[1].children[0].children[0].label.endswith("(grade-friendly)")
    # Historical rates stay within [0, 1]; personal fit is kept separate.
    for node in _walk(tree.root):
        assert node.rate is None or 0 <= node.rate <= 1
    assert tree.summary["likely_scenario"] == "Sem-2 CGPA >= 7.5"


def test_answers_prune_and_highlight_branches():
    tree = trajectory.build_trajectory_tree(_context(answers={"career_goal": "placement", "open_to_thesis": "no",
                                                              "prefer_ai_over_sde": "no"}))
    goals = {g.label: g for g in tree.root.children[0].children}
    assert goals["Research / thesis"].pruned
    assert goals["SDE placement"].highlighted and not goals["AI/ML placement"].highlighted


def test_missing_inputs_listed_without_profile_data():
    tree = trajectory.build_trajectory_tree({"track": "CSE_GEN", "cgpa": None, "completed_courses": [], "skills": []})
    assert len(tree.missing_inputs) == 4
    assert tree.root.label == "You: CGPA unknown"


@pytest.fixture
def profile_id():
    pid = profile_store.create_profile("CSE_AI", "")
    parsed = parse_transcript_text((FIXTURES / "transcript_ai_sem2.txt").read_text())
    profile_store.replace_courses(pid, parsed["courses"])
    profile_store.set_skills(pid, ["Python", "PyTorch"], source="resume")
    yield pid
    profile_store.delete_profile(pid)


def test_interview_infers_confident_answers_and_asks_the_rest(monkeypatch, profile_id):
    def fake_decide(question, options, context=None, backend=None):
        confident = "lean towards AI/ML" in question
        choice = options[0]
        return decision_service.Decision(choice, {o: (0.95 if o == choice else 0.05 / (len(options) - 1)) for o in options},
                                         0.9 if confident else 0.2, "test", 1, list(options))

    monkeypatch.setattr(interview.decision_service, "decide", fake_decide)
    out = interview.next_question(profile_id)
    assert out["question"]["id"] == "career_goal" and out["question"]["inferred"]["confidence"] == 0.2
    interview.answer(profile_id, "career_goal", "placement")
    out = interview.next_question(profile_id)
    assert [i["id"] for i in out["inferred"]] == ["prefer_ai_over_sde"]
    answers = profile_store.get_profile(profile_id)["answers"]
    assert answers["prefer_ai_over_sde"]["source"] == "inferred"
    with pytest.raises(ValueError):
        interview.answer(profile_id, "will_ta", "maybe")


def test_profile_trajectory_plan_and_interview_routes(monkeypatch, profile_id):
    monkeypatch.setattr(interview.decision_service, "decide", lambda q, o, c=None, backend=None: decision_service.Decision(
        o[0], {x: 1 / len(o) for x in o}, 0.0, "test", 1, list(o)))
    client = TestClient(app)
    tree = client.get(f"/profile/{profile_id}/trajectory").json()
    assert tree["root"]["children"][0]["label"].startswith("Sem-2 CGPA")
    plan = client.post(f"/profile/{profile_id}/plan", json={"ta_semesters": True}).json()
    assert all(s["ta_credits"] == 4 for s in plan["semesters"])
    nxt = client.get(f"/profile/{profile_id}/interview/next").json()
    assert nxt["question"]["id"] == "career_goal"
    body = client.post(f"/profile/{profile_id}/interview/answer",
                       json={"question_id": "will_ta", "answer": "yes"}).json()
    assert body["answers"]["will_ta"]["answer"] == "yes"
    assert client.post(f"/profile/{profile_id}/interview/answer",
                       json={"question_id": "nope", "answer": "yes"}).status_code == 404
