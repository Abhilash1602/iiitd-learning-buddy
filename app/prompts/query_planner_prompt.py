import json


def build_query_planner_prompt(
    user_query: str,
    career_goal: str,
    student_id: str = "",
    specialization: str = "",
    upload_context: dict | None = None,
) -> str:
    upload_context = upload_context or {}

    available_inputs = {
        "student_id": student_id or "",
        "career_goal": career_goal or "",
        "specialization": specialization or "",
        "resume_uploaded": upload_context.get("resume_uploaded", False),
        "transcript_uploaded": upload_context.get("transcript_uploaded", False),
        "regulation_uploaded": upload_context.get("regulation_uploaded", False),
    }

    return f"""
You are the Query Planner / Router agent for an academic advising system.

Your job is to:
1. Understand the user's query.
2. Identify the main intent.
3. Decide what downstream analysis is required.
4. Return only valid JSON.

Possible high-level intents:
- course_query
- regulation_query
- pathway_query
- profile_query
- mixed_query
- general_query

Rules:
- Use course_query for course planning, semester planning, prerequisites, course load, and remaining requirements.
- Use regulation_query for thesis, capstone, academic rules, graduation rules, eligibility rules, and official constraints.
- Use pathway_query for broader advice such as placement path, research path, roadmap, next steps, and best direction.
- Use profile_query for questions focused mainly on the student profile, skills, resume, background, interests, or suitability.
- Use mixed_query when the query clearly needs more than one type of reasoning.
- Use general_query otherwise.

You must also decide these routing flags:
- requires_regulation_retrieval
- requires_academic_analysis
- requires_career_analysis
- requires_pathway_generation

Guidance for routing:
- Regulation retrieval is needed if the query depends on official rules, eligibility, thesis/capstone policy, course rules, or uploaded regulations.
- Academic analysis is needed if the query depends on courses taken, grades, prerequisites, course planning, academic standing, or transcript evidence.
- Career analysis is needed if the query depends on skills, resume, placements, company fit, interests, profile, or research/project alignment.
- Pathway generation is needed if the user asks for recommendations, options, planning, roadmap, suitability, or comparative guidance.

Return only JSON in exactly this structure:
{{
  "intent": "one_of_the_allowed_labels",
  "sub_intents": [],
  "requires_regulation_retrieval": true,
  "requires_academic_analysis": true,
  "requires_career_analysis": false,
  "requires_pathway_generation": true,
  "planner_notes": "short reasoning summary"
}}

Available input context:
{json.dumps(available_inputs, indent=2)}

User query:
{user_query}
""".strip()
