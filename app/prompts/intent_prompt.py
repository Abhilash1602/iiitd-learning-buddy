def build_intent_prompt(message: str) -> str:
    return f"""
Classify the user query into exactly one of these intents:

- course_query
- regulation_query
- pathway_query
- profile_query
- mixed_query
- general_query

Rules:
- Use course_query for courses, semester planning, prerequisites, academic load, and remaining requirements.
- Use regulation_query for thesis, capstone, academic rules, eligibility, and official requirements.
- Use pathway_query for placement planning, research direction, roadmap, and broader academic or career guidance.
- Use profile_query for questions focused mainly on the student's profile, background, skills, interests, or suitability.
- Use mixed_query if the query clearly combines more than one of the above.
- Use general_query otherwise.

Return only valid JSON in this format:
{{"intent": "one_label_here"}}

User query:
{message}
""".strip()
