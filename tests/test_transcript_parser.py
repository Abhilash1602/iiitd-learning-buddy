"""Synthetic transcripts in both IIITD layouts (no real student data)."""

from app.services.transcript_parser import detect_program_scope, parse_transcript_text

RESULT_LAYOUT = """
RESULT OF SEMESTER 1 (August-December 2024)
Name: Test Student
Programme:
M.Tech CSE (Artificial Intelligence)
Roll No.: MT99999
Course Code
Course
Credit
Grade
Grade Points
CSE525
  Introduction to Graduate Algorithms
4
A
40
CSE543
  Machine Learning
4
B-
28
SGPA: 8.50
CGPA: 8.50
RESULT OF SUMMER TERM 1 (May-August 2025)
MIP590
  Independent Project
4
S
0
SGPA: 10.0
CGPA: 8.84
"""

ERP_LAYOUT = """
Assessment details for MT99999 Test Student / July 2024 / MTech (CSE) / Gen / Semester 4
July 2024/MTech (CSE)/Gen-IIITD/Foundation Term
Sl
No. Course Course
TypeCreditGradeGrade
Point
1
RFM201z-Data
Structures and
Algorithms-Lecture-
Mandatory
(Core)2 A 8
2RFM202z-Advanced
Algorithms-Lecture-Mandatory (Core)2 B 6
July 2024/MTech (CSE)/Gen-IIITD/Semester 1
1CSE543-Machine Learning-Lecture-Mandatory (Core)4 A- 36
"""


def test_result_layout():
    parsed = parse_transcript_text(RESULT_LAYOUT)
    codes = [(c["course_code"], c["grade"], c["credits"], c["semester"]) for c in parsed["courses"]]
    assert codes == [
        ("CSE525", "A", 4, "Sem 1"),
        ("CSE543", "B-", 4, "Sem 1"),
        ("MIP590", "S", 4, "Summer Term 1"),
    ]
    assert parsed["cgpa"] == 8.84
    assert parsed["program_scope"] == "CSE_AI"
    assert [t["sgpa"] for t in parsed["terms"]] == [8.5, 10.0]


def test_erp_layout():
    parsed = parse_transcript_text(ERP_LAYOUT)
    rows = {c["course_code"]: c for c in parsed["courses"]}
    assert set(rows) == {"RFM201Z", "RFM202Z", "CSE543"}
    assert rows["RFM201Z"]["course_name"] == "Data Structures and Algorithms"
    assert rows["CSE543"]["grade"] == "A-" and rows["CSE543"]["credits"] == 4
    assert rows["CSE543"]["semester"] == "Sem 1"
    assert parsed["program_scope"] == "CSE_GEN"


def test_never_captures_identity():
    flat = str(parse_transcript_text(RESULT_LAYOUT)) + str(parse_transcript_text(ERP_LAYOUT))
    assert "MT99999" not in flat and "Test Student" not in flat


def test_detect_program_scope():
    assert detect_program_scope("M.Tech (CSE) Gen") == "CSE_GEN"
    assert detect_program_scope("MTech CSE with AI specialization") == "CSE_AI"
    assert detect_program_scope("M.Tech (Research) CSE") == "MTECH_RESEARCH_CSE"
    assert detect_program_scope("M.Tech (ECE) VLSI") == ""
