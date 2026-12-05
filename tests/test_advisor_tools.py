"""Deterministic advisor tools on the committed knowledge pack (no LLM, no Neo4j)."""

import pytest

from app.services import advisor_tools as tools
from app.services.knowledge_pack import pack_path

pytestmark = pytest.mark.skipif(not pack_path("course_directory.csv").exists(), reason="no knowledge pack")

FIRST_YEAR = [
    {"course_code": "RFM201Z", "credits": 2, "grade": "A"},  # refresher: never counts
    {"course_code": "CSE525", "credits": 4, "grade": "A"},
    {"course_code": "CSE543", "credits": 4, "grade": "B"},
    {"course_code": "CSE556", "credits": 4, "grade": "A-"},
    {"course_code": "CSE600", "credits": 4, "grade": "F"},  # failed: never counts
]


def test_expand_course_codes():
    assert tools.expand_course_codes("ECE363/ECE563/CSE343/543") == ["ECE363", "ECE563", "CSE343", "CSE543"]
    assert tools.expand_course_codes("CSE102DataStructures&Algorithms") == ["CSE102"]
    assert tools.expand_course_codes("CSE665A") == ["CSE665A"]
    assert tools.expand_course_codes("") == []


def test_general_audit_counts_core_buckets():
    audit = tools.degree_audit("CSE_GEN", FIRST_YEAR)
    buckets = {b["bucket_code"]: b for b in audit["buckets"]}
    assert buckets["CSE_CORE_ALGO"]["satisfied"]
    assert buckets["CSE_CORE_ML"]["satisfied"]
    assert not buckets["CSE_CORE_SYSTEMS"]["satisfied"]
    assert "CSE638" in buckets["CSE_CORE_SYSTEMS"]["eligible_course_codes"]
    assert audit["coursework_earned"] == 12  # refresher and failed course excluded
    assert audit["total_credits_required"] == 48


def test_ai_audit_uses_capstone_minimums():
    audit = tools.degree_audit("CSE_AI", FIRST_YEAR)
    assert audit["completion_option"] == "capstone"
    electives = next(b for b in audit["buckets"] if b["bucket_code"] == "AI_CORE_ELECTIVE")
    assert electives["required_credits"] == 12
    thesis = tools.degree_audit("CSE_AI", FIRST_YEAR, option="thesis")
    assert next(b for b in thesis["buckets"] if b["bucket_code"] == "AI_CORE_ELECTIVE")["required_credits"] == 8
    assert "Core AI: Artificial Intelligence" in audit["unsatisfied_buckets"]


def test_compare_tracks():
    comparison = tools.compare_tracks(FIRST_YEAR)
    assert comparison["summary"]["CSE_AI_bucket_credits_remaining"] > comparison["summary"]["CSE_GEN_bucket_credits_remaining"]


def test_eligibility_statuses():
    assert tools.check_eligibility("CSE525", FIRST_YEAR)["status"] == "already_completed"
    assert tools.check_eligibility("NOPE999", FIRST_YEAR)["status"] == "unknown_course"
    assert tools.check_eligibility("CSE643", FIRST_YEAR)["status"] in {"eligible", "eligible_with_background"}


def test_recommendations_fill_open_buckets_and_skip_completed():
    result = tools.recommend_courses("CSE_GEN", FIRST_YEAR, interests=["systems"])
    codes = [r["course_code"] for r in result["recommendations"]]
    assert codes and codes[0] == "CSE638"
    assert not {"CSE525", "CSE543", "CSE556"} & set(codes)
    assert all(r["reasons"] for r in result["recommendations"])


def test_recommendations_respect_term_filter():
    result = tools.recommend_courses("CSE_AI", FIRST_YEAR, term="Winter", interests=["deep learning"])
    for rec in result["recommendations"]:
        assert not rec["terms_offered"] or "Winter" in rec["terms_offered"]


def test_company_matching_explains_matches():
    result = tools.match_companies(["Python", "PyTorch", "SQL", "Docker"], mtech_cgpa=6.0)
    assert result["matches"]
    top = result["matches"][0]
    assert top["matched_skills"] and 0 < top["match_score"] <= 1.2
    assert any(m["eligibility_blockers"] for m in result["matches"]) or all(
        (m["min_mtech_cgpa"] or 0) <= 6.0 for m in result["matches"])


def test_company_key_joins_names():
    assert tools.company_key("HCL Technologies Pvt. Ltd.") == tools.company_key("HCL")


def test_project_matching_dedupes():
    result = tools.match_projects(["Python", "NLP", "PyTorch"], FIRST_YEAR, interests=["nlp"])
    titles = [m["project_title"].lower() for m in result["matches"]]
    assert titles and len(titles) == len(set(titles))


def test_cross_listed_course_shows_the_regulation_code():
    from app.services.advisor_tools import course_catalog
    catalog = course_catalog()
    for alias, expected in (("AI501", "CSE543"), ("AI502", "CSE641"), ("ECE564", "CSE564")):
        if alias in catalog:
            assert catalog[alias]["course_code"] == expected
