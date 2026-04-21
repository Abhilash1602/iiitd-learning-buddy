from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from app.services.academic_rule_registry import (
    PROGRAM_DEFINITIONS,
    get_rule_graph_payload,
    materialize_structured_rule_csv,
)
from app.services.neo4j_service import neo4j_service


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = DATA_PROCESSED_DIR / "academic_rule_ingestion_report.json"


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _split_course_code_variants(value: Any) -> List[str]:
    variants: List[str] = []
    text = _normalize_text(value)
    if not text:
        return variants

    for part in re.split(r"[/,;]+", text):
        normalized = re.sub(r"[\s\-/]+", "", _normalize_text(part)).upper()
        if normalized and normalized not in variants:
            variants.append(normalized)
    return variants


def _write_report(report: Dict[str, Any]) -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def ingest_academic_rules() -> Dict[str, Any]:
    structured_csv_path = materialize_structured_rule_csv(force_rebuild=True)
    payload = get_rule_graph_payload()

    report: Dict[str, Any] = {
        "structured_csv_path": str(structured_csv_path),
        "program_count": len(payload.get("programs", [])),
        "track_count": len(payload.get("tracks", [])),
        "bucket_count": len(payload.get("buckets", [])),
        "policy_count": len(payload.get("policies", [])),
        "course_bucket_row_count": len(payload.get("course_bucket_rows", [])),
        "status": "started",
    }

    with neo4j_service.driver.session() as session:
        session.run(
            """
            UNWIND $rows AS row
            MERGE (p:Program {program_scope: row.program_scope})
            SET
                p.program_code = row.program_code,
                p.program_name = row.program_name,
                p.fallback_program_scope = row.fallback_program_scope
            """,
            rows=payload.get("programs", []),
        )

        session.run(
            """
            UNWIND $rows AS row
            MERGE (t:TrackOption {track_option: row.track_option})
            SET
                t.track_name = row.track_name,
                t.notes = row.notes
            """,
            rows=payload.get("tracks", []),
        )

        allows_track_rows: List[Dict[str, Any]] = []
        fallback_rows: List[Dict[str, Any]] = []
        for program in payload.get("programs", []):
            if not isinstance(program, dict):
                continue
            program_scope = _normalize_text(program.get("program_scope"))
            for track_option in program.get("track_options", []) or []:
                allows_track_rows.append(
                    {
                        "program_scope": program_scope,
                        "track_option": _normalize_text(track_option),
                    }
                )
            fallback_scope = _normalize_text(program.get("fallback_program_scope"))
            if fallback_scope:
                fallback_rows.append(
                    {
                        "program_scope": program_scope,
                        "fallback_program_scope": fallback_scope,
                    }
                )

        session.run(
            """
            UNWIND $rows AS row
            MATCH (p:Program {program_scope: row.program_scope})
            MATCH (t:TrackOption {track_option: row.track_option})
            MERGE (p)-[:ALLOWS_TRACK]->(t)
            """,
            rows=allows_track_rows,
        )

        session.run(
            """
            UNWIND $rows AS row
            MATCH (source:Program {program_scope: row.program_scope})
            MATCH (fallback:Program {program_scope: row.fallback_program_scope})
            MERGE (source)-[:CAN_FALLBACK_TO]->(fallback)
            """,
            rows=fallback_rows,
        )

        session.run(
            """
            UNWIND $rows AS row
            MERGE (b:RequirementBucket {bucket_code: row.bucket_code})
            SET
                b.bucket_name = row.bucket_name,
                b.bucket_type = row.bucket_type,
                b.minimum_credits = row.minimum_credits,
                b.program_scope = row.program_scope,
                b.notes = row.notes
            """,
            rows=payload.get("buckets", []),
        )

        program_bucket_rows = [
            {
                "program_scope": _normalize_text(bucket.get("program_scope")),
                "bucket_code": _normalize_text(bucket.get("bucket_code")),
            }
            for bucket in payload.get("buckets", [])
            if isinstance(bucket, dict)
            and _normalize_text(bucket.get("program_scope"))
            and _normalize_text(bucket.get("program_scope")) != "GLOBAL"
        ]
        session.run(
            """
            UNWIND $rows AS row
            MATCH (p:Program {program_scope: row.program_scope})
            MATCH (b:RequirementBucket {bucket_code: row.bucket_code})
            MERGE (p)-[:REQUIRES_BUCKET]->(b)
            """,
            rows=program_bucket_rows,
        )

        session.run(
            """
            UNWIND $rows AS row
            MERGE (pol:Policy {policy_code: row.policy_code})
            SET
                pol.policy_name = row.policy_name,
                pol.document_type = row.document_type,
                pol.policy_scope = row.policy_scope,
                pol.program_scope = row.program_scope,
                pol.notes = row.notes
            """,
            rows=payload.get("policies", []),
        )

        session.run(
            """
            UNWIND $rows AS row
            MATCH (pol:Policy {policy_code: row.policy_code})
            MATCH (p:Program {program_scope: row.program_scope})
            MERGE (pol)-[:APPLIES_TO_PROGRAM]->(p)
            """,
            rows=[
                {
                    "policy_code": _normalize_text(policy.get("policy_code")),
                    "program_scope": _normalize_text(policy.get("program_scope")),
                }
                for policy in payload.get("policies", [])
                if isinstance(policy, dict)
                and _normalize_text(policy.get("program_scope"))
                and _normalize_text(policy.get("program_scope")) != "GLOBAL"
            ],
        )

        course_bucket_rows: List[Dict[str, Any]] = []
        for row in payload.get("course_bucket_rows", []):
            if not isinstance(row, dict):
                continue
            course_bucket_rows.append(
                {
                    "program_scope": _normalize_text(row.get("program_scope")),
                    "bucket_code": _normalize_text(row.get("bucket_code")),
                    "course_code_variants": _split_course_code_variants(
                        row.get("course_code")
                    ),
                }
            )

        session.run(
            """
            UNWIND $rows AS row
            MATCH (p:Program {program_scope: row.program_scope})
            MATCH (b:RequirementBucket {bucket_code: row.bucket_code})
            MERGE (p)-[:REQUIRES_BUCKET]->(b)
            WITH row, b
            OPTIONAL MATCH (c:Course)
            WHERE any(code IN row.course_code_variants WHERE code IN [
                coalesce(properties(c)['course_code'], ''),
                coalesce(properties(c)['code'], '')
            ])
            FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END |
                MERGE (c)-[:SATISFIES_BUCKET]->(b)
            )
            """,
            rows=course_bucket_rows,
        )

    report["fallback_relationship_count"] = len(
        [
            program
            for program in PROGRAM_DEFINITIONS
            if _normalize_text(program.get("fallback_program_scope"))
        ]
    )
    report["status"] = "completed"
    _write_report(report)
    return report


if __name__ == "__main__":
    print(json.dumps(ingest_academic_rules(), indent=2))
