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
- Use course_query for courses, subjects, semester planning
- Use regulation_query for thesis, capstone, academic rules, requirements
- Use pathway_query for placement path, research path, roadmap, career direction
- Use profile_query for user profile, CPI, background, interests
- Use mixed_query if the query clearly asks for more than one of the above
- Use general_query otherwise

select from only one of these intents

Return only valid JSON in this format:
{{"intent": "one_label_here"}}

User query:
{message}
"""