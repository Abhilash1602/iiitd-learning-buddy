from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


from app.services.knowledge_pack import data_dir

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = data_dir()
RAW_RULES_CSV_PATH = DATA_PROCESSED_DIR / "CSE_course regulation.csv"
STRUCTURED_RULES_CSV_PATH = DATA_PROCESSED_DIR / "CSE_course_regulation_structured.csv"
COURSE_DIRECTORY_CSV_PATH = DATA_PROCESSED_DIR / "course_directory.csv"


PROGRAM_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "program_scope": "CSE_GEN",
        "program_code": "MTECH_CSE_GEN",
        "program_name": "M.Tech CSE General",
        "fallback_program_scope": None,
        "track_options": ["thesis", "scholarly_paper", "coursework"],
    },
    {
        "program_scope": "CSE_AI",
        "program_code": "MTECH_CSE_AI",
        "program_name": "M.Tech CSE AI Specialization",
        "fallback_program_scope": "CSE_GEN",
        "track_options": ["thesis", "capstone"],
    },
    {
        "program_scope": "MTECH_RESEARCH_CSE",
        "program_code": "MTECH_RESEARCH_CSE",
        "program_name": "M.Tech Research CSE",
        "fallback_program_scope": None,
        "track_options": ["collaborative_thesis", "thesis"],
    },
]


TRACK_OPTION_DEFINITIONS: List[Dict[str, Any]] = [
    {"track_option": "thesis", "track_name": "Thesis", "notes": "Research-oriented completion path."},
    {"track_option": "capstone", "track_name": "Capstone", "notes": "Project-oriented completion path."},
    {
        "track_option": "scholarly_paper",
        "track_name": "Scholarly Paper",
        "notes": "Coursework pathway with a scholarly paper option where applicable.",
    },
    {
        "track_option": "collaborative_thesis",
        "track_name": "Collaborative Thesis",
        "notes": "Research track with collaborative thesis support.",
    },
]


BUCKET_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "AI_CORE": {
        "bucket_name": "AI Core Courses",
        "bucket_type": "mandatory_core",
        "minimum_credits": 12,
        "program_scope": "CSE_AI",
        "notes": "Core AI requirement from the AI specialization regulation.",
    },
    "AI_CORE_ALGO": {
        "bucket_name": "AI Core Algorithms Option",
        "bucket_type": "mandatory_option",
        "minimum_credits": 4,
        "program_scope": "CSE_AI",
        "notes": "Algorithm requirement options for AI specialization.",
    },
    "AI_CORE_ML": {
        "bucket_name": "AI Core Machine Learning Option",
        "bucket_type": "mandatory_option",
        "minimum_credits": 4,
        "program_scope": "CSE_AI",
        "notes": "Machine learning requirement options for AI specialization.",
    },
    "AI_CORE_ELECTIVE": {
        "bucket_name": "AI Core Electives",
        "bucket_type": "core_elective",
        "minimum_credits": 8,
        "program_scope": "CSE_AI",
        "notes": "Minimum 8 credits of core AI electives.",
    },
    "AI_REGULAR_ELECTIVE": {
        "bucket_name": "AI Regular Electives",
        "bucket_type": "regular_elective",
        "minimum_credits": 4,
        "program_scope": "CSE_AI",
        "notes": "Minimum 4 credits of regular AI electives.",
    },
    "OPEN_ELECTIVE": {
        "bucket_name": "Open Electives",
        "bucket_type": "open_elective",
        "minimum_credits": 0,
        "program_scope": "GLOBAL",
        "notes": "Open elective pool.",
    },
    "CSE_CORE_ALGO": {
        "bucket_name": "CSE Core Algorithms Bucket",
        "bucket_type": "mandatory_core",
        "minimum_credits": 4,
        "program_scope": "CSE_GEN",
        "notes": "One course from the algorithms core bucket.",
    },
    "CSE_CORE_ML": {
        "bucket_name": "CSE Core Machine Learning Bucket",
        "bucket_type": "mandatory_core",
        "minimum_credits": 4,
        "program_scope": "CSE_GEN",
        "notes": "One course from the machine learning core bucket.",
    },
    "CSE_CORE_SYSTEMS": {
        "bucket_name": "CSE Core Systems Bucket",
        "bucket_type": "mandatory_core",
        "minimum_credits": 4,
        "program_scope": "CSE_GEN",
        "notes": "One course from the systems core bucket.",
    },
}


POLICY_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "policy_code": "INTERNSHIP_CREDIT",
        "policy_name": "Internship with Credit",
        "document_type": "internship_policy",
        "policy_scope": "internship",
        "program_scope": "GLOBAL",
        "notes": "Use regulation evidence for eligibility and credit constraints.",
    },
    {
        "policy_code": "TA_POLICY_PG",
        "policy_name": "TA Policy PG",
        "document_type": "ta_policy",
        "policy_scope": "ta_policy",
        "program_scope": "GLOBAL",
        "notes": "Use TA policy evidence for attendance, performance, and constraints.",
    },
    {
        "policy_code": "TRAVEL_ASSISTANCE",
        "policy_name": "Research Travel Assistance",
        "document_type": "research_funding_policy",
        "policy_scope": "travel_assistance",
        "program_scope": "MTECH_RESEARCH_CSE",
        "notes": "Use research travel assistance evidence for funding support.",
    },
]


GENERAL_BUCKET_REQUIREMENTS: List[Dict[str, Any]] = [
    {
        "program_scope": "CSE_GEN",
        "bucket_code": "CSE_CORE_ALGO",
        "course_code": "CSE525",
        "course_name": "Introduction to Graduate Algorithms",
        "requirement_label": "mandatory_cse_general_core",
        "is_mandatory": True,
        "counts_for_cse_gen_bucket": True,
        "counts_for_ai_bucket": False,
        "source_regulation": "2025-November-M.Tech.( CSE)-Regulations_updated.pdf",
        "notes": "General CSE regulation core algorithms bucket.",
    },
    {
        "program_scope": "CSE_GEN",
        "bucket_code": "CSE_CORE_ML",
        "course_code": "CSE543/ECE563",
        "course_name": "Machine Learning",
        "requirement_label": "mandatory_cse_general_core",
        "is_mandatory": True,
        "counts_for_cse_gen_bucket": True,
        "counts_for_ai_bucket": False,
        "source_regulation": "2025-November-M.Tech.( CSE)-Regulations_updated.pdf",
        "notes": "General CSE regulation machine learning bucket.",
    },
    {
        "program_scope": "CSE_GEN",
        "bucket_code": "CSE_CORE_SYSTEMS",
        "course_code": "CSE638",
        "course_name": "Graduate Systems",
        "requirement_label": "mandatory_cse_general_core",
        "is_mandatory": True,
        "counts_for_cse_gen_bucket": True,
        "counts_for_ai_bucket": False,
        "source_regulation": "2025-November-M.Tech.( CSE)-Regulations_updated.pdf",
        "notes": "General CSE regulation systems bucket.",
    },
]


_STRUCTURED_RULE_ROWS_CACHE: List[Dict[str, Any]] | None = None


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return default


def _normalize_course_code(value: Any) -> str:
    text = _normalize_text(value).upper()
    if not text:
        return ""
    return re.sub(r"\s+", "", text)


def _normalize_term(value: Any) -> str:
    lowered = _normalize_text(value).lower()
    if "monsoon" in lowered:
        return "Monsoon"
    if "winter" in lowered:
        return "Winter"
    if "summer" in lowered:
        return "Summer"
    if "/" in lowered:
        parts = []
        for token in ["monsoon", "winter", "summer"]:
            if token in lowered:
                parts.append(token.title())
        if parts:
            return "/".join(parts)
    return _normalize_text(value)


def _normalize_title_key(value: Any) -> str:
    text = _normalize_text(value).lower()
    text = re.sub(r"\(.*?\)", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path).fillna("")
    except Exception:
        return pd.DataFrame()


def _split_course_codes(value: Any) -> List[str]:
    text = _normalize_text(value)
    if not text:
        return []
    raw_parts = re.split(r"[/,;]+", text)
    codes: List[str] = []
    for part in raw_parts:
        normalized = _normalize_course_code(part)
        if normalized and normalized not in codes:
            codes.append(normalized)
    return codes


def _build_course_lookup(course_df: pd.DataFrame) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_code: Dict[str, Dict[str, Any]] = {}
    by_title: Dict[str, Dict[str, Any]] = {}

    for _, row in course_df.iterrows():
        course_name = _normalize_text(row.get("Course Name", row.get("course_name", "")))
        course_code = _normalize_course_code(
            row.get("Course Code", row.get("course_code", ""))
        )
        acronym = _normalize_text(
            row.get("Course Acronym", row.get("course_acronym", ""))
        )
        term = _normalize_term(row.get("Semester", row.get("Term", row.get("term", ""))))
        record = {
            "course_name": course_name,
            "course_code": course_code,
            "course_acronym": acronym,
            "term": term,
            "offered_by": _normalize_text(row.get("Offered By", row.get("offered_by", ""))),
        }

        for code_variant in _split_course_codes(course_code):
            by_code[code_variant] = record

        title_key = _normalize_title_key(course_name)
        if title_key and title_key not in by_title:
            by_title[title_key] = record

    return by_code, by_title


def _resolve_course_record(
    course_code: str,
    course_name: str,
    by_code: Dict[str, Dict[str, Any]],
    by_title: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    for code_variant in _split_course_codes(course_code):
        if code_variant in by_code:
            return dict(by_code[code_variant])

    title_key = _normalize_title_key(course_name)
    if title_key in by_title:
        return dict(by_title[title_key])

    for known_title, record in by_title.items():
        if title_key and (title_key in known_title or known_title in title_key):
            return dict(record)

    return {
        "course_name": course_name,
        "course_code": course_code,
        "course_acronym": "",
        "term": "",
        "offered_by": "",
    }


def _raw_requirement_to_bucket(requirement_type: str) -> Dict[str, Any]:
    lowered = requirement_type.lower()

    if "mandatory - core ai" in lowered:
        return {
            "bucket_code": "AI_CORE",
            "bucket_type": "mandatory_core",
            "is_mandatory": True,
            "counts_for_ai_bucket": True,
            "counts_for_cse_gen_bucket": False,
        }
    if "mandatory - algorithms option" in lowered:
        return {
            "bucket_code": "AI_CORE_ALGO",
            "bucket_type": "mandatory_option",
            "is_mandatory": True,
            "counts_for_ai_bucket": True,
            "counts_for_cse_gen_bucket": True,
        }
    if "mandatory - machine learning option" in lowered:
        return {
            "bucket_code": "AI_CORE_ML",
            "bucket_type": "mandatory_option",
            "is_mandatory": True,
            "counts_for_ai_bucket": True,
            "counts_for_cse_gen_bucket": True,
        }
    if "core elective" in lowered:
        return {
            "bucket_code": "AI_CORE_ELECTIVE",
            "bucket_type": "core_elective",
            "is_mandatory": False,
            "counts_for_ai_bucket": True,
            "counts_for_cse_gen_bucket": False,
        }
    if "regular ai elective" in lowered:
        return {
            "bucket_code": "AI_REGULAR_ELECTIVE",
            "bucket_type": "regular_elective",
            "is_mandatory": False,
            "counts_for_ai_bucket": True,
            "counts_for_cse_gen_bucket": False,
        }
    if "general elective" in lowered:
        return {
            "bucket_code": "OPEN_ELECTIVE",
            "bucket_type": "open_elective",
            "is_mandatory": False,
            "counts_for_ai_bucket": False,
            "counts_for_cse_gen_bucket": False,
        }
    return {
        "bucket_code": "OPEN_ELECTIVE",
        "bucket_type": "open_elective",
        "is_mandatory": False,
        "counts_for_ai_bucket": False,
        "counts_for_cse_gen_bucket": False,
    }


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "program_scope": _normalize_text(row.get("program_scope")),
        "bucket_code": _normalize_text(row.get("bucket_code")),
        "course_code": _normalize_text(row.get("course_code")),
        "course_name": _normalize_text(row.get("course_name")),
        "course_acronym": _normalize_text(row.get("course_acronym")),
        "term": _normalize_text(row.get("term")),
        "bucket_type": _normalize_text(row.get("bucket_type")),
        "requirement_label": _normalize_text(row.get("requirement_label")),
        "is_mandatory": _normalize_bool(row.get("is_mandatory"), False),
        "allowed_for_thesis": _normalize_bool(row.get("allowed_for_thesis"), True),
        "allowed_for_capstone": _normalize_bool(row.get("allowed_for_capstone"), True),
        "counts_for_cse_gen_bucket": _normalize_bool(
            row.get("counts_for_cse_gen_bucket"), False
        ),
        "counts_for_ai_bucket": _normalize_bool(
            row.get("counts_for_ai_bucket"), False
        ),
        "source_regulation": _normalize_text(row.get("source_regulation")),
        "notes": _normalize_text(row.get("notes")),
        "offered_by": _normalize_text(row.get("offered_by")),
        "registry_source": _normalize_text(row.get("registry_source")),
    }


def _dedupe_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for row in rows:
        normalized_row = _normalize_row(row)
        key = (
            normalized_row["program_scope"],
            normalized_row["bucket_code"],
            normalized_row["course_code"],
            normalized_row["term"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized_row)
    return sorted(
        deduped,
        key=lambda row: (
            row["program_scope"],
            row["bucket_code"],
            row["term"],
            row["course_code"],
        ),
    )


def build_structured_rule_rows(
    raw_rules_df: pd.DataFrame | None = None,
    course_df: pd.DataFrame | None = None,
) -> List[Dict[str, Any]]:
    raw_rules_df = raw_rules_df if raw_rules_df is not None else _read_csv(RAW_RULES_CSV_PATH)
    course_df = course_df if course_df is not None else _read_csv(COURSE_DIRECTORY_CSV_PATH)
    by_code, by_title = _build_course_lookup(course_df)

    rows: List[Dict[str, Any]] = []

    for _, raw_row in raw_rules_df.iterrows():
        requirement_type = _normalize_text(raw_row.get("Requirement Type"))
        bucket_metadata = _raw_requirement_to_bucket(requirement_type)
        resolved = _resolve_course_record(
            course_code=_normalize_text(raw_row.get("Course Code")),
            course_name=_normalize_text(raw_row.get("Course Name")),
            by_code=by_code,
            by_title=by_title,
        )
        rows.append(
            {
                "program_scope": "CSE_AI",
                "bucket_code": bucket_metadata["bucket_code"],
                "course_code": resolved.get("course_code")
                or _normalize_text(raw_row.get("Course Code")),
                "course_name": resolved.get("course_name")
                or _normalize_text(raw_row.get("Course Name")),
                "course_acronym": resolved.get("course_acronym")
                or _normalize_text(raw_row.get("Course Acronym")),
                "term": resolved.get("term")
                or _normalize_term(raw_row.get("Semester")),
                "bucket_type": bucket_metadata["bucket_type"],
                "requirement_label": requirement_type,
                "is_mandatory": bucket_metadata["is_mandatory"],
                "allowed_for_thesis": True,
                "allowed_for_capstone": bucket_metadata["bucket_code"] != "AI_CORE_ELECTIVE"
                or True,
                "counts_for_cse_gen_bucket": bucket_metadata["counts_for_cse_gen_bucket"],
                "counts_for_ai_bucket": bucket_metadata["counts_for_ai_bucket"],
                "source_regulation": "2024-May-M.Tech.(CS & AI)-Regulation.pdf",
                "notes": _normalize_text(raw_row.get("Offered By")),
                "offered_by": _normalize_text(raw_row.get("Offered By")),
                "registry_source": "raw_csv",
            }
        )

    for seed_row in GENERAL_BUCKET_REQUIREMENTS:
        resolved = _resolve_course_record(
            course_code=seed_row["course_code"],
            course_name=seed_row["course_name"],
            by_code=by_code,
            by_title=by_title,
        )
        rows.append(
            {
                **seed_row,
                "course_code": resolved.get("course_code") or seed_row["course_code"],
                "course_name": resolved.get("course_name") or seed_row["course_name"],
                "course_acronym": resolved.get("course_acronym", ""),
                "term": resolved.get("term", ""),
                "bucket_type": BUCKET_DEFINITIONS[seed_row["bucket_code"]]["bucket_type"],
                "allowed_for_thesis": True,
                "allowed_for_capstone": True,
                "offered_by": resolved.get("offered_by", ""),
                "registry_source": "regulation_seed",
            }
        )

    return _dedupe_rows(rows)


def materialize_structured_rule_csv(force_rebuild: bool = True) -> Path:
    global _STRUCTURED_RULE_ROWS_CACHE
    if force_rebuild or not STRUCTURED_RULES_CSV_PATH.exists():
        rows = build_structured_rule_rows()
        pd.DataFrame(rows).to_csv(STRUCTURED_RULES_CSV_PATH, index=False)
        _STRUCTURED_RULE_ROWS_CACHE = rows
    return STRUCTURED_RULES_CSV_PATH


def load_structured_rule_rows(force_rebuild: bool = False) -> List[Dict[str, Any]]:
    global _STRUCTURED_RULE_ROWS_CACHE
    if _STRUCTURED_RULE_ROWS_CACHE is not None and not force_rebuild:
        return [dict(row) for row in _STRUCTURED_RULE_ROWS_CACHE]

    if force_rebuild:
        materialize_structured_rule_csv(force_rebuild=True)
    elif not STRUCTURED_RULES_CSV_PATH.exists():
        materialize_structured_rule_csv(force_rebuild=True)

    structured_df = _read_csv(STRUCTURED_RULES_CSV_PATH)
    rows = [_normalize_row(dict(row)) for _, row in structured_df.iterrows()]
    _STRUCTURED_RULE_ROWS_CACHE = rows
    return [dict(row) for row in rows]


def get_rule_graph_payload() -> Dict[str, Any]:
    structured_rows = load_structured_rule_rows()
    programs = [dict(item) for item in PROGRAM_DEFINITIONS]
    tracks = [dict(item) for item in TRACK_OPTION_DEFINITIONS]
    buckets: List[Dict[str, Any]] = []
    for bucket_code, definition in BUCKET_DEFINITIONS.items():
        buckets.append({"bucket_code": bucket_code, **definition})
    policies = [dict(item) for item in POLICY_DEFINITIONS]
    return {
        "programs": programs,
        "tracks": tracks,
        "buckets": buckets,
        "policies": policies,
        "course_bucket_rows": structured_rows,
    }


def _filter_rows_for_program(
    rows: List[Dict[str, Any]],
    program_scope: str,
) -> List[Dict[str, Any]]:
    if not program_scope or program_scope == "UNKNOWN":
        return rows
    return [
        row
        for row in rows
        if row.get("program_scope") in {program_scope, "GLOBAL"}
    ]


def _filter_rows_for_term(
    rows: List[Dict[str, Any]],
    requested_term: str,
) -> List[Dict[str, Any]]:
    if not requested_term or requested_term == "unknown":
        return rows
    term_token = requested_term.lower()
    filtered: List[Dict[str, Any]] = []
    for row in rows:
        row_term = _normalize_text(row.get("term")).lower()
        if not row_term or term_token in row_term:
            filtered.append(row)
    return filtered


def get_academic_rule_context(
    query_context: Dict[str, Any],
    user_context: Dict[str, Any],
    course_catalog_subset: List[Dict[str, Any]],
    neo4j_rule_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    del user_context

    program_scope = _normalize_text(query_context.get("program_scope", "UNKNOWN")) or "UNKNOWN"
    requested_term = _normalize_text(query_context.get("requested_term", "unknown")).lower() or "unknown"
    track_option = _normalize_text(query_context.get("track_option", "unknown")).lower() or "unknown"
    structured_rows = load_structured_rule_rows()

    program_rows = _filter_rows_for_program(structured_rows, program_scope)
    term_rows = _filter_rows_for_term(program_rows, requested_term)

    mandatory_courses_for_term = [
        {
            "course_code": row["course_code"],
            "course_name": row["course_name"],
            "term": row["term"],
            "bucket_code": row["bucket_code"],
            "selection_reason": (
                f"CSV rule mapping marks this course for {row['bucket_code']} in {program_scope}."
            ),
            "source": "csv_rule_registry",
        }
        for row in term_rows
        if row.get("is_mandatory")
    ]

    bucket_requirements: List[Dict[str, Any]] = []
    for bucket_code, definition in BUCKET_DEFINITIONS.items():
        if definition.get("program_scope") not in {program_scope, "GLOBAL"}:
            continue
        bucket_rows = [
            row for row in program_rows if row.get("bucket_code") == bucket_code
        ]
        bucket_requirements.append(
            {
                "bucket_code": bucket_code,
                "bucket_name": definition.get("bucket_name"),
                "bucket_type": definition.get("bucket_type"),
                "minimum_credits": definition.get("minimum_credits"),
                "course_count": len(bucket_rows),
                "courses": [
                    {
                        "course_code": row.get("course_code"),
                        "course_name": row.get("course_name"),
                        "term": row.get("term"),
                        "is_mandatory": row.get("is_mandatory"),
                    }
                    for row in bucket_rows
                ],
                "notes": definition.get("notes", ""),
            }
        )

    track_options = []
    for program in PROGRAM_DEFINITIONS:
        if program.get("program_scope") != program_scope:
            continue
        for track_code in program.get("track_options", []):
            track_def = next(
                (
                    item
                    for item in TRACK_OPTION_DEFINITIONS
                    if item.get("track_option") == track_code
                ),
                None,
            )
            if track_def:
                track_options.append(dict(track_def))

    applicable_policies = [
        policy
        for policy in POLICY_DEFINITIONS
        if policy.get("program_scope") in {program_scope, "GLOBAL"}
    ]

    return {
        "program_scope": program_scope,
        "requested_term": requested_term,
        "track_option": track_option,
        "registry_source_path": str(STRUCTURED_RULES_CSV_PATH),
        "registry_row_count": len(program_rows),
        "mandatory_courses_for_term": mandatory_courses_for_term,
        "bucket_requirements": bucket_requirements,
        "bucket_course_matches": term_rows,
        "track_options": track_options,
        "policies": applicable_policies,
        "neo4j_rule_context": neo4j_rule_context or {},
        "course_catalog_available": bool(course_catalog_subset),
    }


def enrich_academic_analysis_with_rule_context(
    query_context: Dict[str, Any],
    academic_analysis: Dict[str, Any],
    institutional_context: Dict[str, Any],
) -> Dict[str, Any]:
    analysis = dict(academic_analysis)
    rule_context = {
        **(institutional_context.get("academic_rule_context", {}) or {}),
        "semantic_course_matches": institutional_context.get(
            "semantic_course_matches", []
        )
        or [],
    }

    mandatory_courses = rule_context.get("mandatory_courses_for_term", []) or []
    semantic_course_matches = rule_context.get("semantic_course_matches", []) or []
    if not mandatory_courses and not semantic_course_matches:
        return analysis

    existing_courses: List[Dict[str, Any]] = []
    seen_course_codes = set()
    for item in analysis.get("eligible_next_courses", []) or []:
        if not isinstance(item, dict):
            continue
        course_code = _normalize_course_code(item.get("course_code"))
        if not course_code or course_code in seen_course_codes:
            continue
        seen_course_codes.add(course_code)
        existing_courses.append(dict(item))

    for item in mandatory_courses:
        course_code = _normalize_course_code(item.get("course_code"))
        if not course_code or course_code in seen_course_codes:
            continue
        seen_course_codes.add(course_code)
        existing_courses.append(
            {
                "course_code": course_code,
                "course_name": _normalize_text(item.get("course_name")),
                "term": _normalize_text(item.get("term")),
                "selection_reason": _normalize_text(item.get("selection_reason")),
                "risk_note": "",
                "source": "csv_rule_registry",
            }
        )

    if len(existing_courses) < 4:
        for item in semantic_course_matches[:6]:
            course_code = _normalize_course_code(item.get("course_code"))
            if not course_code or course_code in seen_course_codes:
                continue
            seen_course_codes.add(course_code)
            existing_courses.append(
                {
                    "course_code": course_code,
                    "course_name": _normalize_text(item.get("course_name")),
                    "term": _normalize_text(item.get("term")),
                    "selection_reason": (
                        "Semantic course retrieval surfaced this as a relevant course "
                        "for the current query."
                    ),
                    "risk_note": "",
                    "source": _normalize_text(item.get("source")) or "course_faiss_retriever",
                }
            )
            if len(existing_courses) >= 4:
                break

    if existing_courses:
        analysis["eligible_next_courses"] = existing_courses

    existing_constraints = [
        _normalize_text(item)
        for item in analysis.get("regulation_constraints_used", []) or []
        if _normalize_text(item)
    ]
    for bucket in rule_context.get("bucket_requirements", [])[:4]:
        bucket_name = _normalize_text(bucket.get("bucket_name"))
        if bucket_name:
            note = f"Bucket rule: {bucket_name}"
            if note not in existing_constraints:
                existing_constraints.append(note)

    for policy in rule_context.get("policies", [])[:3]:
        policy_name = _normalize_text(policy.get("policy_name"))
        if policy_name:
            note = f"Policy available: {policy_name}"
            if note not in existing_constraints:
                existing_constraints.append(note)

    if existing_constraints:
        analysis["regulation_constraints_used"] = existing_constraints

    if not _normalize_text(analysis.get("academic_summary")) and mandatory_courses:
        requested_term = _normalize_text(query_context.get("requested_term")).title()
        labels = [
            f"{_normalize_text(item.get('course_code'))} ({_normalize_text(item.get('course_name'))})"
            for item in mandatory_courses[:4]
        ]
        analysis["academic_summary"] = (
            f"From the structured course-regulation registry, the clearest "
            f"{requested_term.lower() + ' ' if requested_term else ''}mandatory candidates are "
            + ", ".join(label for label in labels if label)
            + "."
        )

    return analysis
