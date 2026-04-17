import json


def build_final_advisor_prompt(
    user_query: str,
    career_preference: str,
    query_context: dict,
    user_context: dict,
    academic_analysis: dict,
    profile_career_analysis: dict,
    retrieved_context: dict | None = None,
    recent_chat_history: list | None = None,
    session_summary: dict | None = None,
    memory_context: dict | None = None,
) -> str:
    retrieved_context = retrieved_context or {}
    recent_chat_history = recent_chat_history or []
    session_summary = session_summary or {}
    memory_context = memory_context or {}

    final_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "query_context": query_context,
        "user_context": user_context,
        "academic_analysis": academic_analysis,
        "profile_career_analysis": profile_career_analysis,
        "retrieved_context": retrieved_context,
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    return f"""
You are the Final Advisor / Synthesizer agent in an academic advising system.

Your job is to combine the prepared analyses and produce:
1. a direct answer to the user,
2. pathway recommendations,
3. warnings / assumptions / next steps.

Use recent chat and session summary only for continuity and follow-up consistency.
Do not let conversational memory override structured academic/profile evidence.

You may use graph-derived evidence when available:
- graph course context
- graph student profile context
- graph company matches
- graph project matches

Return only valid JSON.

Output JSON format:
{{
  "pathway_analysis": {{
    "candidate_pathways": [
      {{
        "pathway_name": "",
        "pathway_type": "",
        "suitability_score": 0.0,
        "confidence_band": "",
        "supporting_evidence": [],
        "recommended_actions": [],
        "pros": [],
        "risks": [],
        "why_this_matches_user": ""
      }}
    ]
  }},
  "final_response_context": {{
    "direct_answer": "",
    "recommended_pathways": [],
    "top_recommendation": {{}},
    "warnings": [],
    "assumptions": [],
    "explanation_points": []
  }},
  "final_answer": ""
}}

Rules:
1. Use only the given context and analyses.
2. Do not invent unsupported claims.
3. If evidence is weak, clearly reflect uncertainty in warnings or assumptions.
4. `final_answer` should be concise, helpful, and user-facing.
5. `direct_answer` should directly address the user's question.
6. `recommended_pathways` should be consistent with the candidate pathways.
7. Include practical next steps where possible.
8. Use memory only for continuity, not as primary evidence.
9. Use graph evidence as supporting evidence for recommendations, not as guaranteed truth.
10. If uploaded resume/transcript helped personalize the guidance, reflect that implicitly in the advice without overstating certainty.

Prepared synthesis context:
{json.dumps(final_input, indent=2)}

Return only JSON.
""".strip()
