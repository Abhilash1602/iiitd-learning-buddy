"""Public-data refresh (techtree, faculty pages): parsing, merging and matching, all offline."""

from pathlib import Path

import pandas as pd
import pytest

from app.services.advisor_tools import match_faculty
from scripts.refresh_public_data import (
    FACULTY_COLUMNS,
    leak_findings,
    merge_course_directory,
    parse_faculty_listing,
    parse_faculty_profile,
    parse_techtree,
)

PACK = Path(__file__).resolve().parents[1] / "knowledge_pack"

LISTING = """
<div class="col-md-2 card facultycard" dept="1" type="regular"><div class="post-content">
  <h3 class="team-title"><a href="/alice">Alice Example</a></h3>
  <h2 class="team-subtitle">Assistant Professor (CSE, ECE)</h2>
  <div class="team-description"><p><a href="mailto:alice@example.org">alice@example.org</a></p></div>
</div></div>
<div class="col-md-2 card facultycard" dept="1" type="visiting"><div class="post-content">
  <h3 class="team-title"><a href="/bob">Bob Visitor</a></h3><h2 class="team-subtitle">Visiting (CSE)</h2>
</div></div>
"""
PROFILE = """
<h2 class="rit-titl">Profile</h2><div class="about">Long biography, mail alice@example.org</div>
<h2 class="rit-titl"><i class="fa"></i> Research Interests</h2>
<div class="work-exp"><div class="field-content"><p>Natural Language Processing</p><p>Speech</p></div></div>
<h2 class="rit-titl">Affiliated Centres &amp; Labs</h2><div><div class="field-content"><p>Example Lab</p></div></div>
"""


def test_faculty_listing_keeps_regular_staff_and_no_email():
    people = parse_faculty_listing(LISTING, "https://www.example.org/people/faculty")
    assert [p["professor"] for p in people] == ["Alice Example"]
    assert people[0]["departments"] == "CSE,ECE"
    assert people[0]["profile_url"] == "https://www.example.org/alice"
    assert "@" not in str(people)


def test_faculty_profile_sections():
    details = parse_faculty_profile(PROFILE)
    assert details == {"research_interests": ["Natural Language Processing", "Speech"], "labs": ["Example Lab"]}


def test_techtree_parse_and_merge_keeps_term_history():
    payload = {"data": [
        {"Course Name": "Networks for AI # /viewDescription/filename?=CSE587", "Course Code": " CSE587",
         "Prerequisites": '"CSE232"', "Professor": "New Prof", "Credits": "4", "Semester": "Winter",
         "Preferable_Prerequisites": "None", "Antirequisites": "None", "Cluster": "CSE"},
        {"Course Name": "Brand New", "Course Code": "CSE699", "Credits": "2", "Semester": "Monsoon"},
    ]}
    techtree = parse_techtree(payload)
    assert techtree.loc[techtree["Course Code"] == "CSE587", "Course Name"].item() == "Networks for AI"
    assert techtree.loc[techtree["Course Code"] == "CSE587", "Prerequisites"].item() == "CSE232"
    current = pd.DataFrame([
        {"Course Name": "Networks", "Course Code": "CSE587", "Term": "Monsoon", "Credits": "4",
         "Professors": "Old Prof", "Prerequisites": "CSE232"},
        {"Course Name": "Old elective", "Course Code": "CSE598", "Term": "Winter", "Credits": "4"},
        {"Course Name": "Cross-listed", "Course Code": "CSE517/ECE666", "Term": "Monsoon", "Credits": "4"},
    ])
    techtree = pd.concat([techtree, parse_techtree({"data": [
        {"Course Name": "Cross-listed", "Course Code": "ECE666/CSE517", "Credits": "4", "Semester": "Monsoon"}]})])
    merged, report = merge_course_directory(current, techtree)
    row = merged.set_index("Course Code").loc["CSE587"]
    assert row["Term"] == "Monsoon, Winter" and row["Latest Term"] == "Winter"
    assert row["Professors"] == "New Prof"
    assert "CSE598" in set(merged["Course Code"])           # not listed this semester, kept
    assert "CSE517/ECE666" not in set(merged["Course Code"])  # replaced by its re-ordered techtree code
    assert report["added"] == ["CSE699"]
    assert any(line.startswith("CSE587") for line in report["changed"])


def test_leak_scan_blocks_institutional_email():
    frame = pd.DataFrame([{"professor": "X", "research_interests": "contact x@iiitd.ac.in"}])
    assert leak_findings(frame)


@pytest.mark.skipif(not (PACK / "faculty_research.csv").exists(), reason="public data not refreshed")
def test_shipped_faculty_file_is_minimal_and_matches_interests():
    faculty = pd.read_csv(PACK / "faculty_research.csv").fillna("")
    assert list(faculty.columns) == FACULTY_COLUMNS
    assert not faculty.apply(lambda column: column.astype(str).str.contains("@")).any().any()
    security = match_faculty(["Security"], ["security"], limit=5)["matches"]
    assert security and all(any("ecurity" in a or "rivacy" in a for a in m["matched_areas"]) for m in security)
    # One shared generic word ("languages") must not match a multi-word interest.
    nlp = match_faculty([], ["natural language processing"], limit=10)["matches"]
    assert not any(a.lower().startswith("system security, safe languages") for m in nlp for a in m["matched_areas"])
    assert match_faculty([], [])["matches"] == []
