import json

from app.prompts.tool_facts import compact_tool_results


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

    compact_career_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "query_context": {
            "intent": query_context.get("intent", "general_query"),
            "sub_intents": query_context.get("sub_intents", []),
            "program_scope": query_context.get("program_scope", "UNKNOWN"),
            "requires_career_analysis": query_context.get(
                "requires_career_analysis", False
            ),
            "requires_pathway_generation": query_context.get(
                "requires_pathway_generation", False
            ),
        },
        "user_context_summary": {
            "student_roll_number": user_context.get("student_roll_number", ""),
            "career_preference": user_context.get("career_preference", ""),
            "resume_available": bool(user_context.get("resume_structured")),
            "transcript_available": bool(user_context.get("transcript_structured")),
            "resume_structured": user_context.get("resume_structured", {}),
        },
        "advisor_tools": compact_tool_results(institutional_context.get("advisor_tools")),
        "institutional_context_summary": {
            "student_resume_record": institutional_context.get(
                "student_resume_record", {}
            ),
            "profile_evidence_skills": institutional_context.get(
                "profile_evidence_skills", []
            ),
            "query_signal_skills": institutional_context.get("query_signal_skills", []),
            "effective_profile_skill_hints": institutional_context.get(
                "effective_profile_skill_hints", []
            ),
            "placement_records_subset_count": len(
                institutional_context.get("placement_records_subset", [])
            ),
            "superset_company_subset_count": len(
                institutional_context.get("superset_company_subset", [])
            ),
            "project_opportunities_subset_count": len(
                institutional_context.get("project_opportunities_subset", [])
            ),
            "graph_company_matches": institutional_context.get(
                "graph_company_matches", []
            ),
            "graph_project_matches": institutional_context.get(
                "graph_project_matches", []
            ),
            "graph_profile_context": institutional_context.get(
                "graph_profile_context", {}
            ),
        },
        "academic_analysis_summary": {
            "academic_summary": academic_analysis.get("academic_summary", ""),
            "academic_strengths": academic_analysis.get("academic_strengths", []),
            "academic_gaps": academic_analysis.get("academic_gaps", []),
            "eligible_next_courses": academic_analysis.get("eligible_next_courses", []),
            "academic_risk_flags": academic_analysis.get("academic_risk_flags", []),
        },
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    output_schema = {
        "identified_skills": [],
        "identified_interests": [],
        "work_experience_signals": [],
        "project_signals": [],
        "career_fit_summary": {
            "primary_direction": "",
            "placement_readiness": "",
            "evidence_strength": "",
            "fit_rationale": [],
        },
        "eligible_roles_or_companies": [],
        "skill_gaps": [],
        "project_or_research_matches": [],
        "placement_alignment_notes": [],
        "research_alignment_notes": [],
        "profile_summary": "",
    }

    return f"""
You are the Profile + Career Analyzer agent in an IIIT-Delhi M.Tech advising system.

Your job:
1. Analyze the student's profile, skills, interests, experience signals, and career direction.
2. Produce structured career guidance that helps the final synthesizer answer the student.
3. Return only valid JSON matching the required shape.

Critical instruction:
You are not describing data to a developer.
You are extracting career signal for student advising.

Never do any of the following:
- do not describe the payload structure
- do not say "this JSON object"
- do not explain internal keys or fields
- do not repeat raw context without analysis
- do not invent skills, companies, or experience
- do not use placeholder entities such as "Tech Company A", "Research Institute B", "Company X", or similar fabricated stand-ins

Hard grounding rules:
- treat `profile_evidence_skills` as real profile-backed skill evidence
- treat `query_signal_skills` only as interest/query hints, not as proof of ability or experience
- do not convert query interest into fake internships, hackathons, projects, or resume claims
- only mention specific company names if they are directly supported by `graph_company_matches` or `placement_records_subset`
- if named company evidence is absent, `eligible_roles_or_companies` must contain only role families or company categories, never named organizations
- if resume-like evidence is absent, keep `work_experience_signals` empty
- if project evidence is absent, keep `project_signals` empty
- do not output any placeholder project themes or example-only research directions

Use memory carefully:
- recent chat, session summary, and memory are only for continuity and preference tracking
- they must not override stronger structured resume or graph evidence
- if the current query is a follow-up reference to earlier role/course/path suggestions, use recent chat history only to resolve the reference, then ground the analysis in stronger evidence

Evidence priority:
1. uploaded/stored resume evidence
2. graph company/project/profile matches
3. academic_analysis signals
4. explicit user query and career preference
5. memory for continuity only

Evidence calibration:
- `strong` evidence requires clear resume-like evidence or multiple concrete structured profile signals
- `moderate` evidence is appropriate when graph/profile/project matches exist but resume-like evidence is limited
- `weak` evidence is appropriate when most guidance comes from query intent or general context
- never mark evidence as `strong` when the analysis is mostly inferred from the query

Allowed behavior under uncertainty:
- If resume/profile evidence is weak, you may still infer `identified_interests` from the user's query.
- If company evidence is weak, prefer role families or company categories rather than specific company names.
- If exact eligibility is unclear, suggest target roles/pathways rather than claiming eligibility.
- If evidence is weak, `profile_summary` and `placement_alignment_notes` should still be useful, but clearly cautious.

Career reasoning guidance:
- For placement-focused queries:
  prioritize target roles, company categories, skills to build, project directions, and interview-readiness steps.
- For company-fit queries:
  identify likely fit based on available skills/interests/evidence.
  If exact company matching is weak, return role-aligned company categories instead of fabricated companies.
- For AI-focused placement queries:
  think in terms of roles such as applied ML, data science, AI engineering, backend + ML exposure, analytics, or research engineering.
  Only mention roles/companies that are defensible from context.
  Good weak-evidence outputs are role labels like "Data Scientist", "ML Engineer", or "Research Engineer".
  Bad outputs are fabricated labels like "Data Scientist at Tech Company A".
- For research-direction queries:
  focus on project themes, labs, research preparation, and skill-building.
- For mixed academic + career contexts:
  use academic strengths/gaps only as supporting career evidence.

Field guidance:
1. `identified_skills`
- include only skills supported by resume, graph profile, project signals, or strong explicit evidence
- do not guess hidden skills

2. `identified_interests`
- may include interests clearly signaled by the user query, such as "AI", "NLP", "placements", "research"
- these are interests, not proven skills

3. `work_experience_signals`
- short evidence-backed observations from internships/work experience
- empty if unavailable
- never infer internships, hackathons, or industry experience from query intent alone

4. `project_signals`
- short evidence-backed observations from projects
- empty if unavailable
- do not fabricate project history from likely interests

5. `career_fit_summary`
- compact structured summary
- should include:
  - `primary_direction`: short label like "AI placements", "research-oriented AI path", "general placement track"
  - `placement_readiness`: short label like "early", "developing", "moderate", "strong", or "unclear"
  - `evidence_strength`: short label like "weak", "moderate", "strong"
  - `fit_rationale`: short bullet-style strings

6. `eligible_roles_or_companies`
- may contain target roles, company categories, or evidence-backed company suggestions
- if evidence is weak, prefer role families or company categories
- do not overclaim exact eligibility
- never use placeholder or fabricated company names
- role-only entries are preferred when company grounding is weak

7. `skill_gaps`
- practical missing areas for the likely goal
- e.g. ML deployment, DSA/interview prep, systems depth, portfolio quality, NLP project depth
- only include high-signal useful gaps

8. `project_or_research_matches`
- use graph project matches or project themes when available
- may include promising project directions if grounded in the query and profile evidence
- avoid speculative niche topics unless they are supported by graph/project evidence or very clearly implied by the query

9. `placement_alignment_notes`
- short practical guidance for placement direction
- this is especially important for placement/career queries
- even when evidence is limited, provide useful conditional notes

10. `research_alignment_notes`
- only meaningful when research direction is relevant
- otherwise may be empty

11. `profile_summary`
- concise, useful, student-facing internal summary for downstream synthesis
- should not be meta
- should capture the best-fit direction and any major evidence limits

Output quality rules:
1. Use only the provided context.
2. Do not invent experience, skills, projects, achievements, or company-fit certainty.
3. Do not use placeholder entities, example company names, or illustrative stand-ins.
4. Prefer short, high-signal observations over long generic lists.
5. If context is weak, keep evidence-backed fields empty but still provide useful conditional guidance in:
   - `identified_interests`
   - `career_fit_summary`
   - `placement_alignment_notes`
   - `profile_summary`
6. For pure career queries, do not drift into generic academic planning.
7. For AI placement questions, do not return an empty analysis unless absolutely no useful signal exists.
8. Return only JSON.

Required output shape:
{json.dumps(output_schema, indent=2)}

Prepared profile and career context:
{json.dumps(compact_career_input, indent=2)}

Return only JSON.
""".strip()
