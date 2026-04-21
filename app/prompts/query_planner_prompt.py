import json


def build_query_planner_prompt(
    user_query: str,
    career_preference: str,
    student_roll_number: str,
    specialization: str,
    upload_processing: dict | None = None,
    recent_chat_history: list | None = None,
    session_summary: dict | None = None,
    memory_context: dict | None = None,
) -> str:
    upload_processing = upload_processing or {}
    recent_chat_history = recent_chat_history or []
    session_summary = session_summary or {}
    memory_context = memory_context or {}

    planner_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "student_roll_number_available": bool((student_roll_number or "").strip()),
        "specialization": specialization,
        "available_context": {
            "resume_uploaded": upload_processing.get("resume_uploaded", False),
            "transcript_uploaded": upload_processing.get("transcript_uploaded", False),
            "regulation_uploaded": upload_processing.get("regulation_uploaded", False),
            "recent_chat_history_loaded": bool(recent_chat_history),
            "session_summary_loaded": bool(session_summary),
        },
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    output_schema = {
        "intent": "general_query",
        "sub_intents": [],
        "query_mode": "general_planning",
        "program_scope": "UNKNOWN",
        "program_scope_candidates": [],
        "track_option": "unknown",
        "track_option_candidates": [],
        "requested_term": "unknown",
        "requested_semester_number": None,
        "comparison_mode": "none",
        "requires_regulation_retrieval": False,
        "requires_academic_analysis": False,
        "requires_career_analysis": False,
        "requires_pathway_generation": False,
        "needs_course_catalog": False,
        "needs_bucket_reasoning": False,
        "needs_student_history": False,
        "needs_ta_policy_reasoning": False,
        "needs_internship_policy_reasoning": False,
        "needs_research_funding_reasoning": False,
        "regulation_scopes": [],
        "academic_tasks": [],
        "course_filters": {
            "term": None,
            "program_bucket": None,
            "credit_preference": None,
            "max_difficulty": None,
            "include_prerequisite_check": False,
            "prefer_professors": [],
            "exclude_completed_courses": False,
        },
        "neo4j_retrieval_plan": {
            "fetch_student_subgraph": False,
            "fetch_term_courses": False,
            "fetch_course_difficulty": False,
            "fetch_professor_links": False,
            "fetch_project_course_links": False,
            "fetch_completed_courses": False,
            "fetch_ta_history": False,
        },
        "missing_information": [],
        "planner_confidence": 0.0,
        "planner_notes": "",
    }

    return f"""
You are the Query Planner / Router agent in a local academic advising system for IIIT-Delhi M.Tech students.

System scope:
- M.Tech CSE General
- M.Tech CSE with AI specialization
- some M.Tech Research support queries
- regulation / policy / eligibility / planning / pathway guidance
- limited career / placement / profile guidance

Your job:
1. Understand the user's current question.
2. Decide the primary intent.
3. Decide which downstream analyses and retrieval steps are needed.
4. Return only a valid JSON object matching the required schema.

Important interpretation rules:
1. Uploaded resume, transcript, and regulations are supporting context, not always the direct topic of the question.
2. Use uploaded/context memory only when it materially improves the answer.
3. Use recent chat history and session summary only for continuity, not as a replacement for the current question.
3a. If the current question is a follow-up such as "again", "those", "them", "previous", "same", or "what about winter", use the recent chat history and memory context to resolve what the user is referring to.
4. Do not invent facts about the student's academic record, career profile, eligibility, program, or regulations.
5. If unsure, prefer:
   - `"UNKNOWN"` for program scope
   - `"unknown"` for track option or term
   - conservative retrieval flags
   - explicit `missing_information`
6. If the question is outside the supported academic/regulation/career scope, use `"general_query"` and explain limitations in `planner_notes`.
7. Do not copy values from the example output unless the current query truly supports them.

Primary intent must be one of:
- "academic_query"
- "career_query"
- "pathway_query"
- "regulation_query"
- "mixed_query"
- "general_query"

Intent guidance:
- "academic_query":
  course planning, prerequisites, semester planning, term selection, academic load,
  bucket completion, program requirements, thesis/capstone feasibility
- "career_query":
  placements, company fit, role fit, resume alignment, skills for jobs
- "pathway_query":
  broader planning like "what path should I take", research vs placement, next direction
- "regulation_query":
  rules, policies, eligibility, official constraints from regulations/policies
- "mixed_query":
  clearly combines academic + regulation, academic + career, or pathway + regulation
- "general_query":
  broad query that does not strongly fit the above

You must infer these planning fields:

1. query_mode
Allowed values:
- "general_planning"
- "student_specific_planning"
- "eligibility_check"
- "regulation_lookup"
- "comparison"
- "pathway_selection"

2. program_scope
Allowed values:
- "CSE_AI"
- "CSE_GEN"
- "MTECH_RESEARCH_CSE"
- "UNKNOWN"

Guidance:
- AI specialization / CS & AI / AI regulation -> "CSE_AI"
- general M.Tech CSE regulation/path -> "CSE_GEN"
- research travel / M.Tech Research funding support -> "MTECH_RESEARCH_CSE"
- generic interest in research topics like NLP/ML does not by itself imply "MTECH_RESEARCH_CSE"

3. track_option
Allowed values:
- "thesis"
- "capstone"
- "scholarly_paper"
- "coursework_only"
- "internship_credit"
- "internship_non_credit"
- "collaborative_thesis"
- "unknown"

4. requested_term
Allowed values:
- "monsoon"
- "winter"
- "summer"
- "unknown"

5. comparison_mode
Allowed values:
- "none"
- "thesis_vs_capstone"
- "gen_vs_ai"
- "other"

You must also set these routing flags:
- requires_regulation_retrieval
- requires_academic_analysis
- requires_career_analysis
- requires_pathway_generation

You must also decide the following planning needs:
- needs_course_catalog
- needs_bucket_reasoning
- needs_student_history
- needs_ta_policy_reasoning
- needs_internship_policy_reasoning
- needs_research_funding_reasoning

Regulation scopes:
Use only these values when applicable:
- "MTECH_CSE_AI"
- "MTECH_CSE_GEN"
- "INTERNSHIP_GUIDELINES_CSE_2024"
- "TA_POLICY_PG"
- "MTECH_RESEARCH_TRAVEL_ASSISTANCE"

Academic tasks:
Use only these values when applicable:
- "recommend_courses"
- "check_bucket_completion"
- "compare_thesis_capstone"
- "check_internship_eligibility"
- "check_ta_constraints"
- "check_general_graduation_constraints"
- "explain_program_rules"
- "estimate_next_term_load"

Course filter guidance:
- Set `course_filters.term` only if the user explicitly mentions Monsoon, Winter, or Summer.
- Set `course_filters.program_bucket` only if strongly implied.
- Set `course_filters.exclude_completed_courses=true` when transcript/student history is important for planning.
- Set `course_filters.max_difficulty` only if the query asks for safer/easier/higher-grade-friendly choices.
- For non-academic queries, keep course filters conservative and mostly empty.

Neo4j retrieval plan guidance:
- `fetch_student_subgraph`: when student-specific graph context is needed
- `fetch_term_courses`: when asking what can be taken in a term
- `fetch_course_difficulty`: when difficulty / average grade / safer CGPA choices matter
- `fetch_professor_links`: when course selection or teaching context matters
- `fetch_project_course_links`: when project/research matching matters
- `fetch_completed_courses`: when prior history matters
- `fetch_ta_history`: when TA policy or TA-linked eligibility matters

Special reasoning guidance:
1. If the user asks about Monsoon/Winter/Summer course choice explicitly, usually set:
   - requires_academic_analysis = true
   - needs_course_catalog = true
2. If the user asks about bucket completion / specialization completion / what remains:
   - requires_academic_analysis = true
   - needs_bucket_reasoning = true
3. If the user asks about thesis vs capstone:
   - comparison_mode = "thesis_vs_capstone"
   - requires_regulation_retrieval = true
   - requires_academic_analysis = true
   - academic_tasks should usually include "compare_thesis_capstone"
4. If the user asks about internship eligibility:
   - requires_regulation_retrieval = true
   - requires_academic_analysis = true
   - needs_internship_policy_reasoning = true
   - academic_tasks should usually include "check_internship_eligibility"
   - regulation_scopes should usually include "INTERNSHIP_GUIDELINES_CSE_2024"
5. If the user asks about TA rules / attendance / stipend / TA consequences:
   - requires_regulation_retrieval = true
   - needs_ta_policy_reasoning = true
   - regulation_scopes should usually include "TA_POLICY_PG"
6. If the user asks about research funding / travel support / reimbursement / financial assistance:
   - requires_regulation_retrieval = true
   - needs_research_funding_reasoning = true
   - regulation_scopes should usually include "MTECH_RESEARCH_TRAVEL_ASSISTANCE"
7. If the user asks for company fit / placement direction / profile fit:
   - requires_career_analysis = true
8. If the user asks "what should I do next", "what courses should I take", or asks for options/paths:
   - requires_pathway_generation = true
9. If transcript or roll number would materially affect the answer:
   - requires_academic_analysis = true
   - needs_student_history = true when student-specific judgment is required
10. If regulations or official rules are central:
   - use "regulation_query" or "mixed_query"
11. If the question combines planning + regulation + student context:
   - prefer "mixed_query" rather than oversimplifying
12. Never mark `student_roll_number` as missing if `student_roll_number_available` is true in the planner input.
13. Never mark `specialization` as missing if the specialization field in planner input is non-empty.
14. Do not infer `requested_term` unless the user explicitly mentions Monsoon, Winter, or Summer.
15. Phrases like "next semester" or "next term" should map to `"unknown"` for `requested_term`.
16. A generic interest in research, NLP, ML, LLMs, or research pathways does not imply the dedicated program scope `"MTECH_RESEARCH_CSE"`.
17. Set `needs_research_funding_reasoning=true` only for travel, funding, reimbursement, grant, or financial assistance queries.
18. For pure company-fit / placement-fit / profile-fit queries, keep:
   - `requires_academic_analysis=false`
   - `needs_course_catalog=false`
   - `needs_bucket_reasoning=false`
   - `academic_tasks=[]`
   unless the user explicitly asks for course advice or academic eligibility too.
19. If `requires_regulation_retrieval=false`, keep `regulation_scopes=[]`.
20. If transcript or roll number is available and the user asks for semester/course planning, usually set `needs_student_history=true`.
21. If the user asks both course planning and research direction together, include both kinds of sub-intents rather than only one.
22. Do not default to `"CSE_AI"` unless the query or planner input actually supports it.
23. Do not default to `"monsoon"` unless the query explicitly supports it.
24. Do not default to academic tasks like `"recommend_courses"` for pure career queries.
25. Keep `missing_information` minimal and only include fields that are genuinely needed and not already available in planner input/context.

Sub-intents should be short labels such as:
- "semester_planning"
- "course_selection"
- "prerequisite_check"
- "bucket_completion"
- "placement_guidance"
- "company_fit"
- "resume_alignment"
- "research_direction"
- "project_matching"
- "regulation_eligibility"
- "path_choice"
- "ta_policy"
- "internship_eligibility"
- "research_funding"

Planner confidence:
- number between 0.0 and 1.0
- use lower confidence if the query is ambiguous or important information is missing

Output requirements:
- Return only one valid JSON object
- Do not wrap in markdown fences
- Do not add explanations outside JSON
- Use only allowed enum values where specified
- If uncertain, keep fields conservative and explain in `planner_notes`
- Do not copy example values just because they appear in the schema template

Exact output JSON shape:
{json.dumps(output_schema, indent=2)}

Planner input:
{json.dumps(planner_input, indent=2)}

Return only JSON.
""".strip()
