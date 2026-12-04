import pytest

from app.services.data_normalizer import hash_student_id
from app.services.json_utils import extract_json, strip_reasoning
from app.services.skill_normalizer import canonical_skill, extract_skills


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure!\n```json\n{"a": 1}\n```', {"a": 1}),
    ('<think>{"wrong": true}</think>{"a": 1}', {"a": 1}),
    ('prefix {"a": {"b": 2}} middle {"c": 3} trailing }', {"a": {"b": 2}}),
    ("not json at all", {}),
    ("", {}),
    (None, {}),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_strip_reasoning():
    assert strip_reasoning("<think>plan</think>Answer") == "Answer"


def test_hash_student_id_is_stable_and_salted():
    a = hash_student_id(" mt99901 ", "salt-1")
    assert a == hash_student_id("MT99901", "salt-1")
    assert a != hash_student_id("MT99901", "salt-2")
    assert a.startswith("Student_") and len(a) == len("Student_") + 16
    assert hash_student_id("", "salt-1") == ""


def test_hash_requires_salt(monkeypatch):
    monkeypatch.delenv("SECRET_SALT", raising=False)
    with pytest.raises(ValueError):
        hash_student_id("MT99901")


def test_skill_aliases():
    assert canonical_skill("Sickit-Learn") == "Machine Learning"
    assert canonical_skill("golang") == "Go"
    assert canonical_skill("PyTorch") == "PyTorch"
    assert canonical_skill("underwater basket weaving") is None


def test_extract_skills_from_text():
    skills = extract_skills("Python, PyTorch; experience with deep learning and Docker/Kubernetes")
    assert {"Python", "PyTorch", "Deep Learning", "DevOps"} <= set(skills)
    assert len(skills) == len(set(skills))
