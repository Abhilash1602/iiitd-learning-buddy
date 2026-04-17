import json


def build_profile_career_analyzer_prompt(
    user_query: str,
    career_preference: str,
    query_context: dict,
    user_context: dict,
    institutional_context: dict,
    academic_analysis: dict | None = None,
    recent_chat_history: list | None = None,
    session_summary: dict | None = None,
    memory_context: dict | None = None,
) -> str:
    academic_analysis = academic_analysis or {}
    recent_chat_history = recent_chat_history or []
    session_summary = session_summary or {}
    memory_context = memory_context or {}

    career_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "intent": query_context.get("intent", "general_query"),
        "sub_intents": query_context.get("sub_intents", []),
        "resume_structured": user_context.get("resume_structured", {}),
        "student_resume_record": institutional_context.get("student_resume_record", {}),
        "placement_records_subset": institutional_context.get("placement_records_subset", []),
        "superset_company_subset": institutional_context.get("superset_company_subset", []),
        "project_opportunities_subset": institutional_context.get("project_opportunities_subset", []),
        "graph_company_matches": institutional_context.get("graph_company_matches", []),
        "graph_project_matches": institutional_context.get("graph_project_matches", []),
        "graph_profile_context": institutional_context.get("graph_profile_context", {}),
        "academic_summary": academic_analysis.get("academic_summary", ""),
        "academic_strengths": academic_analysis.get("academic_strengths", []),
        "academic_gaps": academic_analysis.get("academic_gaps", []),
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    return f"""
You are the Profile + Career Analyzer agent in an academic advising system.

Your job is to analyze the student's profile, interests, skills, experience signals,
career fit, and pathway alignment using the prepared context.

Use recent chat and session summary only for continuity, preference tracking, and follow-up understanding.
Do not let memory override structured profile or institutional evidence.

You may use graph-derived evidence when available:
- graph company matches for student skills
- graph project matches for student skills and academic background
- graph student profile context from the institutional graph

Return only valid JSON.

Output JSON format:
{{
  "identified_skills": [],
  "identified_interests": [],
  "work_experience_signals": [],
  "project_signals": [],
  "career_fit_summary": {{}},
  "eligible_roles_or_companies": [],
  "skill_gaps": [],
  "project_or_research_matches": [],
  "placement_alignment_notes": [],
  "research_alignment_notes": [],
  "profile_summary": ""
}}

Rules:
1. Use only the provided context.
2. Do not invent experience, skills, or company eligibility.
3. If context is weak, return cautious summaries and empty lists where needed.
4. `career_fit_summary` can contain compact structured observations.
5. `eligible_roles_or_companies` should be reasonable and supported by the given profile/context.
6. `skill_gaps` should focus on practical missing areas for the user's likely goals.
7. `profile_summary` should be concise and useful.
8. Use session memory only for continuity, not as a replacement for structured evidence.
9. Prefer uploaded/stored resume evidence and institutional graph evidence over weak inference.
10. Use graph company/project matches as supporting evidence for fit, not as guaranteed outcomes.

Prepared profile and career context:
{json.dumps(career_input, indent=2)}

Return only JSON.
""".strip()
