"""The eval set is well-formed and the scorer behaves (no LLM needed)."""

import json
from pathlib import Path

from app.core.config import SPECIALIZATIONS, VALID_INTENTS
from app.services import advisor_tools
from scripts import run_eval

ROOT = Path(__file__).resolve().parents[1]


def _questions():
    lines = (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_eval_set_is_well_formed():
    questions = _questions()
    assert 40 <= len(questions) <= 60
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["track"] for q in questions} == {"CSE_GEN", "CSE_AI"}
    for q in questions:
        assert q["track"] in SPECIALIZATIONS
        assert set(q["expected_intents"]) <= VALID_INTENTS, q["id"]
        assert q["facts"] and all(isinstance(g, list) and g for g in q["facts"]), q["id"]
        for key in ("resume", "transcript"):
            if q.get(key):
                assert (ROOT / "eval" / "fixtures" / q[key]).exists(), q["id"]


def test_scorer_counts_facts_hallucinations_and_leaks():
    question = {"track": "CSE_AI", "expected_intents": ["academic_query"], "facts": [["48"], ["capstone"]],
                "forbidden": ["guaranteed job"]}
    state = {
        "final_answer": "You need 48 credits; CSE999 is a great pick. Ask MT12345.",
        "query_context": {"intent": "academic_query", "program_scope": "CSE_AI"},
        "retrieved_regulation_context": "thesis or capstone",
        "verification": {"attempts": 2},
    }
    result = run_eval.score(question, state, set(advisor_tools.course_catalog()))
    assert result["routing_ok"] and result["scope_ok"]
    assert result["fact_recall"] == 0.5 and result["evidence_recall"] == 0.5
    assert result["unknown_course_codes"] == ["CSE999"] and result["hallucinated"]
    assert result["leaks"] and all("MT12345" not in leak for leak in result["leaks"])

    summary = run_eval.summarize([{**result, "latency_s": 3.0}], "fake")
    assert summary["hallucination_rate"] == 1.0 and summary["verifier_retries"] == 1
