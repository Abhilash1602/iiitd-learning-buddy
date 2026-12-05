"""Graduation rules for M.Tech CSE (General) and M.Tech CSE (AI), encoded as data.

Sources (shipped in knowledge_pack/regulations/):
* GEN: "2025-November-M.Tech.( CSE)-Regulations_updated.pdf", section 3
* AI : "2024-May-M.Tech.(CS & AI)-Regulation.pdf", section 3

Bucket membership (which course codes count for which bucket) comes from
knowledge_pack/CSE_course_regulation_structured.csv; this module holds the credit
arithmetic the regulations state in prose.
"""

from __future__ import annotations

from typing import Any

GEN_SOURCE = "2025-November-M.Tech.( CSE)-Regulations_updated.pdf"
AI_SOURCE = "2024-May-M.Tech.(CS & AI)-Regulation.pdf"

PROGRAM_RULES: dict[str, dict[str, Any]] = {
    "CSE_GEN": {
        "program_name": "M.Tech CSE (General)",
        "source": GEN_SOURCE,
        "total_credits": 48,
        "completion_options": {
            "thesis": {"label": "With thesis", "coursework": 32, "project_credits": 16,
                       "project_kind": "thesis", "max_300_400_credits": 4},
            "scholarly_paper": {"label": "Scholarly paper", "coursework": 40, "project_credits": 8,
                                "project_kind": "scholarly paper", "max_300_400_credits": 8,
                                "note": "Alternatively 44 credits of coursework + a 4-credit paper."},
            "coursework": {"label": "Coursework only", "coursework": 48, "project_credits": 0,
                           "project_kind": "", "max_300_400_credits": 8},
        },
        "default_option": "coursework",
        # Each bucket: one course (4 credits) from the bucket.
        "buckets": [
            {"code": "CSE_CORE_ALGO", "name": "Core: Graduate Algorithms", "min_credits": 4, "kind": "core"},
            {"code": "CSE_CORE_ML", "name": "Core: Machine Learning", "min_credits": 4, "kind": "core"},
            {"code": "CSE_CORE_SYSTEMS", "name": "Core: Graduate Systems", "min_credits": 4, "kind": "core"},
        ],
        "caps": [
            {"code": "NON_CSE_REGULAR", "label": "Regular courses without a CSE code", "max_credits": 8},
            {"code": "IP_IS", "label": "Independent Project + Independent Study", "max_credits": 8},
            {"code": "ONLINE", "label": "Online courses (2nd semester onwards)", "max_credits": 4},
            {"code": "INTERNSHIP", "label": "Internship credits (4th semester)", "max_credits": 4},
        ],
        "notes": [
            "A 6-credit summer refresher (foundation term) is required in addition to the 48 credits.",
            "The core is satisfied by one course from each of the three buckets.",
        ],
    },
    "CSE_AI": {
        "program_name": "M.Tech CSE (AI Specialization)",
        "source": AI_SOURCE,
        "total_credits": 48,
        "completion_options": {
            "thesis": {"label": "With thesis", "coursework": 32, "project_credits": 16,
                       "project_kind": "thesis", "max_300_400_credits": 4},
            "capstone": {"label": "Capstone project", "coursework": 40, "project_credits": 8,
                         "project_kind": "capstone", "max_300_400_credits": 8,
                         "note": "A 4-credit capstone with 44 credits of coursework may be permitted."},
        },
        "default_option": "capstone",
        "buckets": [
            {"code": "AI_CORE", "name": "Core AI: Artificial Intelligence", "min_credits": 4, "kind": "core"},
            {"code": "AI_CORE_ALGO", "name": "Core AI: Algorithms option", "min_credits": 4, "kind": "core"},
            {"code": "AI_CORE_ML", "name": "Core AI: ML or Statistical ML", "min_credits": 4, "kind": "core"},
            {"code": "AI_CORE_ELECTIVE", "name": "Core AI electives", "min_credits": 8, "kind": "elective",
             "min_credits_by_option": {"capstone": 12}},
            {"code": "AI_REGULAR_ELECTIVE", "name": "Regular AI electives", "min_credits": 4, "kind": "elective",
             "min_credits_by_option": {"capstone": 8}},
        ],
        "caps": [
            {"code": "OPEN_ELECTIVE", "label": "Open electives", "max_credits": 8},
            {"code": "IP_IS", "label": "Independent Project + Independent Study", "max_credits": 8},
        ],
        "notes": [
            "Industrial project, scholarly paper and coursework-only options are not allowed.",
            "If the AI requirements are not met, the student can graduate with M.Tech CSE (General);"
            " AI core courses then count as General bucket courses.",
        ],
    },
}

# Course-code prefixes that never count toward the 48 credits.
NON_DEGREE_PREFIXES = ("RFM",)  # summer refresher / foundation term
IP_IS_PREFIXES = ("MIP", "MIS")  # Independent Project, Independent Study (IIITD codes)
THESIS_PREFIXES = ("MTS", "MCP", "MSP")  # thesis / capstone / scholarly-paper codes


# Per-semester registration load. The shipped M.Tech regulation PDFs do not state these
# numbers (they live in the institute's general PG academic regulations), so they are
# defaults marked unverified: a regulation PDF uploaded by the student overrides them
# (see regulation_extractor) and the UI shows them as editable assumptions.
LOAD_RULES: dict[str, Any] = {
    "normal_max_credits": 16,
    "overload_max_credits": 20,
    "overload_min_cgpa": 8.0,
    "ta_credits": 4,
    "ta_counts_towards_load": True,
    "semesters": 4,
    "verified": False,
    "source": "Advisor defaults (overload needs CGPA >= 8; TA duty counts as 4 credits). "
              "Upload your PG academic regulations to confirm.",
}


def get_load_rules(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    rules = dict(LOAD_RULES)
    for key, value in (overrides or {}).items():
        if key in LOAD_RULES and value is not None:
            rules[key] = value
    return rules


def get_program_rules(scope: str) -> dict[str, Any]:
    return PROGRAM_RULES.get(scope) or PROGRAM_RULES["CSE_GEN"]


def bucket_min_credits(bucket: dict[str, Any], option: str) -> int:
    return int((bucket.get("min_credits_by_option") or {}).get(option, bucket["min_credits"]))
