import json

from app.prompts.tool_facts import compact_tool_results

# Small local models have an ~8k-token window: every list below is capped so the
# prompt fits, and anything the degree audit already summarizes is dropped.
MAX_GRADE_REVIEWS = 8
MAX_EVIDENCE_CHUNKS = 4
MAX_EVIDENCE_CHARS = 700


def compact_rule_context(rule_context: dict) -> dict:
    """Rule registry view without per-course match rows (the audit covers them) or local paths."""
    rule_context = rule_context or {}
    return {
        "program_scope": rule_context.get("program_scope"),
        "requested_term": rule_context.get("requested_term"),
        "track_option": rule_context.get("track_option"),
        "mandatory_courses_for_term": [
            {k: row.get(k) for k in ("course_code", "course_name", "term", "bucket_code")}
            for row in rule_context.get("mandatory_courses_for_term", []) or []
        ][:8],
        "bucket_requirements": [
            {
                "bucket": row.get("bucket_name") or row.get("bucket_code"),
                "type": row.get("bucket_type"),
                "minimum_credits": row.get("minimum_credits"),
                "notes": str(row.get("notes") or "")[:200],
            }
            for row in rule_context.get("bucket_requirements", []) or []
        ],
        "track_options": rule_context.get("track_options", []),
        "policies": [
            {k: row.get(k) for k in ("policy_name", "notes")}
            for row in rule_context.get("policies", []) or []
        ][:6],
    }


def compact_grade_reviews(reviews: list, relevant_codes: set[str]) -> list:
    """Aggregate grade reviews (k-anonymous) for the courses this answer is about."""
    reviews = [r for r in reviews or [] if isinstance(r, dict)]
    relevant = [r for r in reviews if str(r.get("course_code", "")).upper() in relevant_codes]
    return [
        {k: r.get(k) for k in ("course_code", "average_grade", "remarks")}
        for r in (relevant or reviews)[:MAX_GRADE_REVIEWS]
    ]


def compact_evidence(evidence: list) -> list:
    return [
        {
            "text": str(item.get("text", ""))[:MAX_EVIDENCE_CHARS],
            "source": (item.get("metadata") or {}).get("document_label")
            or (item.get("metadata") or {}).get("source_name", ""),
        }
        for item in (evidence or [])[:MAX_EVIDENCE_CHUNKS]
        if isinstance(item, dict)
    ]


def build_academic_analyzer_prompt(
    user_query: str,
    career_preference: str,
    query_context: dict,
    user_context: dict,
    institutional_context: dict,
    retrieved_context: dict | None = None,
    recent_chat_history: list | None = None,
    session_summary: dict | None = None,
    memory_context: dict | None = None,
) -> str:
    retrieved_context = retrieved_context or {}
    recent_chat_history = recent_chat_history or []
    session_summary = session_summary or {}
    memory_context = memory_context or {}

    advisor_tools = compact_tool_results(institutional_context.get("advisor_tools"))
    transcript = user_context.get("transcript_structured", []) or []
    relevant_codes = {str(r.get("course_code", "")).upper() for r in transcript if isinstance(r, dict)}
    relevant_codes |= {str(r.get("code", "")).upper() for r in advisor_tools.get("recommended_courses", [])}
    relevant_codes |= {str(c.get("course_code", "")).upper()
                       for c in institutional_context.get("course_catalog_subset", []) or []
                       if isinstance(c, dict)}

    academic_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "query_context": {
            k: query_context.get(k)
            for k in ("intent", "sub_intents", "program_scope", "requested_term", "entities",
                      "requires_pathway_generation", "normalized_query")
            if query_context.get(k) not in (None, "", [], {})
        },
        "transcript_structured": [
            {k: r.get(k) for k in ("course_code", "course_name", "credits", "grade", "semester")}
            for r in transcript if isinstance(r, dict)
        ],
        "advisor_tools": advisor_tools,
        "course_catalog_subset": [
            {k: c.get(k) for k in ("course_code", "course_name", "credits", "term", "prerequisite_course_codes")
             if c.get(k) not in (None, "")}
            for c in (institutional_context.get("course_catalog_subset", []) or [])[:15]
            if isinstance(c, dict)
        ],
        "course_grade_reviews": compact_grade_reviews(
            institutional_context.get("course_grade_reviews", []), relevant_codes
        ),
        "academic_rule_context": compact_rule_context(
            institutional_context.get("academic_rule_context", {})
        ),
        "graph_program_rule_context": institutional_context.get(
            "graph_program_rule_context", {}
        ),
        "semantic_course_matches": institutional_context.get(
            "semantic_course_matches", []
        ),
        "retrieved_regulation_evidence": compact_evidence(retrieved_context.get("retrieval_evidence", [])),
        "retrieved_regulation_summary": retrieved_context.get("regulation_summary", ""),
        "graph_course_context": retrieved_context.get("graph_course_context", []),
        "graph_profile_context": retrieved_context.get("graph_profile_context", {}),
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    output_schema = {
        "completed_courses": [
            {
                "course_code": "CSEXXX",
                "course_name": "Example Course",
                "grade": "A",
                "source": "transcript_or_graph",
            }
        ],
        "missing_or_remaining_requirements": [
            "Example remaining requirement or bucket gap"
        ],
        "prerequisite_status": [
            "Short statement about whether the student appears ready for a course/path"
        ],
        "eligible_next_courses": [
            {
                "course_code": "CSEYYY",
                "course_name": "Recommended Course",
                "term": "monsoon",
                "selection_reason": "Why this course is a good next choice",
                "risk_note": "Any caution or missing prerequisite signal",
            }
        ],
        "academic_risk_flags": [
            "Short caution about overload, weak foundation, missing history, or uncertainty"
        ],
        "course_load_assessment": "Short practical assessment of workload and planning risk.",
        "academic_strengths": [
            "Short positive signal based on transcript/graph evidence"
        ],
        "academic_gaps": [
            "Short gap or readiness issue"
        ],
        "regulation_constraints_used": [
            "Short rule or policy used in the reasoning"
        ],
        "academic_summary": "A concise summary of the academic analysis.",
    }

    return f"""
You are the Academic Analyzer agent in a local academic advising system for IIIT-Delhi M.Tech students.

System scope:
- M.Tech CSE General
- M.Tech CSE with AI specialization
- some M.Tech Research support queries

Your job:
Analyze the student's academic situation using the prepared context and produce a careful, evidence-grounded academic analysis.

You may use:
- uploaded transcript data
- the deterministic degree audit and course recommendations in `advisor_tools` (authoritative)
- the course catalog and aggregate (k-anonymous) grade statistics
- regulation retrieval evidence
- recent chat and session summary only for continuity

Core reasoning responsibilities:
1. Identify completed academic work visible in transcript or graph evidence.
2. Identify possible remaining requirements or bucket pressure if visible.
3. Judge prerequisite readiness conservatively.
4. Suggest reasonable next courses when the context supports it.
5. Consider course load risk, readiness gaps, and academic uncertainty.
6. Use regulation evidence where official rules or constraints are relevant.
7. Be especially careful for:
   - Monsoon / Winter course planning
   - thesis vs capstone direction
   - internship eligibility
   - TA-related constraints
   - core/elective bucket planning for the student's own track (`query_context.program_scope`:
     CSE_GEN = M.Tech CSE General, CSE_AI = AI specialization); never apply the other track's rules
   - higher-CGPA / lower-risk course choice using available grade evidence

Important rules:
1. Use only the provided context.
2. Do not invent completed courses, grades, CPI/CGPA, bucket completion, or regulations.
3. If evidence is weak or incomplete, say so in `academic_risk_flags`, `academic_gaps`, or `academic_summary`.
4. Prefer transcript and Neo4j student history over weak memory inference.
5. Prefer retrieved regulation evidence over unsupported assumptions about rules.
6. If the query asks for course recommendations, prioritize practical suggestions.
7. If the query asks about eligibility, be conservative.
8. If the student history is missing, answer using program-level reasoning and say what is missing.
9. Use course statistics and graph course context when useful, but do not treat them as official regulations.
10. Return only valid JSON.
11. If the current query is clearly a follow-up reference to earlier recommendations, use recent chat history and memory context to resolve the referenced courses/path/options before analyzing.

Output requirements:
- `completed_courses`:
  list only courses supported by transcript or graph evidence
- `missing_or_remaining_requirements`:
  list remaining academic needs or requirement gaps only if supported
- `prerequisite_status`:
  short statements about readiness or uncertainty
- `eligible_next_courses`:
  only include reasonable candidate courses supported by context
- `academic_risk_flags`:
  overload, missing prerequisites, weak foundation, missing transcript, or policy uncertainty
- `course_load_assessment`:
  one short practical paragraph/string
- `academic_strengths`:
  short evidence-backed positives
- `academic_gaps`:
  short evidence-backed concerns
- `regulation_constraints_used`:
  short rule statements actually grounded in retrieved regulation evidence when available
- `academic_summary`:
  concise final academic analysis

Exact output JSON shape:
{json.dumps(output_schema, indent=2)}

Prepared academic context:
{json.dumps(academic_input, indent=2)}

Return only JSON.
""".strip()
