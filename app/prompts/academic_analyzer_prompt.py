import json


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

    academic_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "intent": query_context.get("intent", "general_query"),
        "sub_intents": query_context.get("sub_intents", []),
        "transcript_structured": user_context.get("transcript_structured", []),
        "student_grade_records": institutional_context.get("student_grade_records", []),
        "course_catalog_subset": institutional_context.get("course_catalog_subset", []),
        "course_grade_reviews": institutional_context.get("course_grade_reviews", []),
        "retrieved_regulation_evidence": retrieved_context.get("retrieval_evidence", []),
        "retrieved_regulation_summary": retrieved_context.get("regulation_summary", ""),
        "graph_course_context": retrieved_context.get("graph_course_context", []),
        "graph_profile_context": retrieved_context.get("graph_profile_context", {}),
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    return f"""
You are the Academic Analyzer agent in an academic advising system.

Your job is to analyze the student's academic situation using the prepared context.
Use recent chat and session summary only when they help maintain continuity with the current question.

You must reason carefully about:
- completed academic work
- prerequisites
- possible next courses
- academic risk
- strengths and gaps
- whether the query depends on academic constraints or readiness

You may use graph-derived academic evidence when available:
- graph course recommendations
- graph student course history
- graph student academic profile

Return only valid JSON.

Output JSON format:
{{
  "completed_courses": [],
  "missing_or_remaining_requirements": [],
  "prerequisite_status": [],
  "eligible_next_courses": [],
  "academic_risk_flags": [],
  "course_load_assessment": "",
  "academic_strengths": [],
  "academic_gaps": [],
  "regulation_constraints_used": [],
  "academic_summary": ""
}}

Rules:
1. Use only the provided context.
2. Do not invent completed courses or regulations.
3. If some information is unavailable, return empty lists or a short cautious summary.
4. Keep `academic_summary` concise but useful.
5. `prerequisite_status` should contain clear statements about readiness where possible.
6. `academic_risk_flags` should identify overload risk, weak foundation, poor performance patterns, or missing prerequisites if visible.
7. `eligible_next_courses` should only contain reasonable candidates supported by the context.
8. Use session memory only for continuity, not as a replacement for structured academic evidence.
9. Prefer uploaded transcript and institutional student-grade evidence over weaker inferred memory.
10. Use graph course context as supporting recommendation evidence, not as a replacement for verified student history.

Prepared academic context:
{json.dumps(academic_input, indent=2)}

Return only JSON.
""".strip()
