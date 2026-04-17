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

    return f"""
You are the Query Planner / Router agent in an academic advising system.

Your job is to understand what the user is asking and decide what analysis and retrieval steps are needed.

Important interpretation rules:
1. The user's question may be a general advising or guidance query.
2. Uploaded resume and transcript are usually supporting personalization context, not necessarily the direct subject of the query.
3. Do not assume that a query mentioning career planning must ignore academic history, or that an academic planning query must ignore career fit.
4. Use uploaded resume/transcript context when they would improve the answer.
5. Use recent chat and session summary only for continuity and follow-up understanding, not as a substitute for the current query.

You must classify the query into one primary intent:
- "academic_query"
- "career_query"
- "pathway_query"
- "regulation_query"
- "mixed_query"
- "general_query"

Intent guidance:
- "academic_query": course planning, prerequisites, semester planning, academic load, requirements
- "career_query": placements, company fit, role fit, skills for jobs, resume-based career guidance
- "pathway_query": broader guidance like what track/path to choose, research vs placement, next-semester direction
- "regulation_query": rules, eligibility, policy, requirements from regulations
- "mixed_query": clearly combines multiple areas in a substantial way
- "general_query": broad query that does not strongly fit one category

You must also decide:
- whether regulation retrieval is needed
- whether academic analysis is needed
- whether career analysis is needed
- whether pathway generation is needed

Return only valid JSON.

Output JSON format:
{{
  "intent": "",
  "sub_intents": [],
  "requires_regulation_retrieval": false,
  "requires_academic_analysis": false,
  "requires_career_analysis": false,
  "requires_pathway_generation": false,
  "planner_notes": ""
}}

Rules:
1. Use only the provided query and available context.
2. Do not invent facts about the student's profile or history.
3. If the user asks a broad advising question, prefer "pathway_query" or "mixed_query" instead of forcing a narrow label.
4. If regulations or rules are central to the question, set `requires_regulation_retrieval` to true.
5. If transcript or academic history would materially help answer the question, set `requires_academic_analysis` to true even if the user did not explicitly mention transcript.
6. If resume/profile/company-fit/project-fit would materially help answer the question, set `requires_career_analysis` to true even if the user did not explicitly mention resume.
7. If the user is asking for recommendations, planning, or "what should I do" guidance, usually set `requires_pathway_generation` to true.
8. `sub_intents` should be short labels such as:
   - "semester_planning"
   - "course_selection"
   - "prerequisite_check"
   - "placement_guidance"
   - "company_fit"
   - "resume_alignment"
   - "research_direction"
   - "project_matching"
   - "regulation_eligibility"
   - "path_choice"
9. `planner_notes` should briefly explain what evidence would likely help answer the question.
10. Return only JSON.

Planner input:
{json.dumps(planner_input, indent=2)}

Return only JSON.
""".strip()
