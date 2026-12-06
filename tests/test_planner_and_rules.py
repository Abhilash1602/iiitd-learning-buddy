"""Semester planner, decision service and regulation-rule extraction (LLM mocked)."""

from pathlib import Path

import pytest

from app.services import decision_service, regulation_extractor
from app.services.semester_planner import plan_to_completion, semesters_completed
from app.services.transcript_parser import parse_transcript_text

FIXTURES = Path(__file__).resolve().parents[1] / "eval" / "fixtures"


@pytest.fixture(scope="module")
def sem1_courses():
    return parse_transcript_text((FIXTURES / "transcript_gen_sem1.txt").read_text())["courses"]


# ---------------------------------------------------------------- planner
def test_plan_covers_every_requirement_by_semester_4(sem1_courses):
    plan = plan_to_completion("CSE_AI", sem1_courses, cgpa=8.2)
    assert semesters_completed(sem1_courses) == 1
    assert [s["semester"] for s in plan["semesters"]] == [2, 3, 4]
    assert [s["term"] for s in plan["semesters"]] == ["Winter", "Monsoon", "Winter"]
    assert plan["feasible"] and plan["requirements_after_plan"] == []
    planned = [c["course_code"] for s in plan["semesters"] for c in s["courses"]]
    assert len(planned) == len(set(planned))
    assert all(s["load_total"] <= s["max_allowed"] for s in plan["semesters"])


def test_ta_duty_uses_load_and_reduces_courses(sem1_courses):
    with_ta = plan_to_completion("CSE_AI", sem1_courses, cgpa=7.0, ta_semesters=True)
    for sem in with_ta["semesters"]:
        assert sem["ta_credits"] == 4
        assert sem["course_credits"] + sem["project_credits"] + 4 <= 16


def test_overload_refused_below_threshold_and_allowed_above(sem1_courses):
    # 16-credit cap with TA in every semester cannot hold 28 coursework credits + 8 capstone.
    low = plan_to_completion("CSE_AI", sem1_courses, cgpa=7.9, ta_semesters=True,
                             load_overrides={"normal_max_credits": 12})
    assert not low["overload_permitted"] and not low["overload_used"]
    assert not low["feasible"]
    assert any("Overload is not allowed: CGPA 7.9 < 8.0" in r for r in low["risks"])

    high = plan_to_completion("CSE_AI", sem1_courses, cgpa=8.0, ta_semesters=True,
                              load_overrides={"normal_max_credits": 12})
    assert high["overload_permitted"] and high["overload_used"]
    assert high["feasible"]
    assert any(s["overload"] for s in high["semesters"])
    assert all(s["load_total"] <= 20 for s in high["semesters"])


def test_plan_never_schedules_two_variants_of_one_course():
    from app.services.advisor_tools import _variant_base
    assert _variant_base("CSE587A") == "CSE587" and _variant_base("CSE587") == "CSE587"
    rows = [{"course_code": c, "credits": 4, "grade": "A", "semester": "Sem 1"} for c in ("CSE525", "CSE543")]
    plan = plan_to_completion("CSE_GEN", rows, cgpa=8.6, interests=["networks", "machine learning"])
    bases = [_variant_base(c["course_code"]) for s in plan["semesters"] for c in s["courses"]]
    assert len(bases) == len(set(bases))


def test_custom_rules_change_load_and_mark_verified(sem1_courses):
    rules = {"source": "my.pdf", "load": {"overload_min_cgpa": 9.0, "verified": True, "source": "my.pdf"},
             "program": {}, "buckets": []}
    plan = plan_to_completion("CSE_AI", sem1_courses, cgpa=8.5, custom_rules=rules)
    assert not plan["overload_permitted"]
    assert plan["load_rules"]["verified"]


# ---------------------------------------------------------------- decision service
def test_probabilities_from_top_logprobs():
    top = [{"token": "A", "logprob": -0.1}, {"token": "a", "logprob": -3.0}, {"token": "B", "logprob": -2.5}]
    probs = decision_service.probabilities_from_top_logprobs(top, ["yes", "no"])
    assert probs["yes"] > 0.85 and abs(sum(probs.values()) - 1) < 1e-3
    assert decision_service.probabilities_from_top_logprobs([{"token": "<think>", "logprob": 0}], ["yes", "no"]) is None


def test_decide_falls_back_to_sampling_and_never_raises(monkeypatch):
    monkeypatch.setattr(decision_service, "_local_logprobs", lambda *a, **k: None)
    monkeypatch.setattr(decision_service.llm_service, "call_llm_json", lambda *a, **k: {"answer": "B"})
    d = decision_service.decide("Q?", ["yes", "no"], backend="local_logprobs", samples=4)
    assert d.backend == "local_sampling" and d.choice == "no"
    assert d.probabilities["no"] == pytest.approx(4.5 / 5)

    def boom(*_, **__):
        raise RuntimeError("server down")

    monkeypatch.setattr(decision_service, "_local_logprobs", boom)
    d = decision_service.decide("Q?", ["yes", "no"], backend="local_logprobs")
    assert d.confidence == 0 and d.error.startswith("RuntimeError")


def test_jev_backend_parses_noul_and_choice(monkeypatch):
    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(json)
        if json["questions"]["q"]["type"] == "noul":
            return Response({"answers": {"q": {"type": "noul", "noul": 0.9}}})
        return Response({"answers": {"q": {"type": "choice", "choice": "SDE",
                                            "probabilities": {"AI": 0.2, "SDE": 0.8}}}})

    monkeypatch.setattr(decision_service.requests, "post", fake_post)
    monkeypatch.setattr(decision_service.settings, "JEV_API_KEY", "test-key")
    d = decision_service.decide("Q?", ["yes", "no"], {"skills": ["Python"]}, backend="jev")
    assert d.choice == "yes" and d.probabilities["yes"] == 0.9
    assert sent["questions"]["q"] == {"type": "noul", "instructions": "Q?"}
    d = decision_service.decide("Lean?", ["AI", "SDE"], backend="jev")
    assert d.choice == "SDE"


# ---------------------------------------------------------------- regulation extraction
PAGE = ("3. Credit requirements\nThe overall credit requirement for the M.Tech is 48 credits.\n"
        "A student with a CGPA of 8.0 or above may register for up to 20 credits in a semester.\n"
        "Core AI courses: a student must complete 12 credits from Artificial Intelligence, Machine Learning.\n")


def test_extraction_keeps_only_quoted_numbers_and_flags_unconfirmed(monkeypatch):
    proposal = {
        "rules": [
            {"key": "total_credits", "value": 48, "quote": "The overall credit requirement for the M.Tech is 48 credits."},
            {"key": "overload_min_cgpa", "value": 8.0,
             "quote": "A student with a CGPA of 8.0 or above may register for up to 20 credits in a semester."},
            {"key": "overload_max_credits", "value": 20,
             "quote": "A student with a CGPA of 8.0 or above may register for up to 20 credits in a semester."},
            {"key": "ta_credits", "value": 4, "quote": "TA duty counts as 4 credits."},  # not on the page
            {"key": "min_cgpa_graduate", "value": 6, "quote": "The overall credit requirement for the M.Tech is 48 credits."},
        ],
        "buckets": [{"name": "Core AI courses", "min_credits": 12, "courses": ["Artificial Intelligence", "Machine Learning"],
                     "quote": "Core AI courses: a student must complete 12 credits from Artificial Intelligence, Machine Learning."}],
    }
    monkeypatch.setattr(regulation_extractor, "call_llm_json", lambda *a, **k: proposal)

    def fake_decide(question, options, context=None, backend=None):
        yes = "overload" not in question or "20" in question  # pretend the CGPA rule is not confirmed
        return decision_service.Decision("yes" if yes else "no", {"yes": 0.9 if yes else 0.2, "no": 0.1 if yes else 0.8},
                                         0.8 if yes else 0.6, "test", 1, ["yes", "no"])

    monkeypatch.setattr(regulation_extractor.decision_service, "decide", fake_decide)
    result = regulation_extractor.extract_program_rules(PAGE.encode(), "regs.txt", scope="CSE_AI")
    rules = result["rules"]
    assert rules["total_credits"]["status"] == "found" and rules["total_credits"]["page"] == 1
    assert rules["overload_max_credits"]["value"] == 20 and rules["overload_max_credits"]["status"] == "found"
    assert rules["overload_min_cgpa"]["status"] == "unconfirmed"
    assert rules["ta_credits"]["status"] == "not_found"  # quote not on the page
    assert rules["min_cgpa_graduate"]["status"] == "not_found"  # number not in the quote
    assert result["rejected_proposals"] == 2
    diff = {d["key"]: d for d in result["diff"]}
    assert diff["total_credits"]["change"] == "same" and diff["overload_max_credits"]["change"] == "same"
    assert result["buckets"][0]["course_codes"]

    overrides = regulation_extractor.accepted_overrides(result)
    assert overrides["load"] == {"overload_max_credits": 20, "verified": True,
                                 "source": "From your regulation PDF: regs.txt"}
    assert overrides["buckets"] == []  # buckets apply only when the student opts in
    assert regulation_extractor.accepted_overrides(result, include_buckets=True)["buckets"]
