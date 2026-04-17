import json


def build_session_summary_prompt(
    session_id: str,
    existing_summary: dict | None,
    older_chat_history: list | None,
) -> str:
    existing_summary = existing_summary or {}
    older_chat_history = older_chat_history or []

    summary_input = {
        "session_id": session_id,
        "existing_summary": existing_summary,
        "older_chat_history": older_chat_history,
    }

    return f"""
You are a session memory summarization agent for an academic advising assistant.

Your job is to summarize older conversation history into a compact structured memory object.

Return only valid JSON.

Output JSON format:
{{
  "student_info": {{
    "student_roll_number": "",
    "specialization": "",
    "career_preference": ""
  }},
  "known_academic_context": [],
  "known_profile_context": [],
  "important_prior_discussions": [],
  "resolved_decisions": [],
  "open_questions": [],
  "stable_preferences": [],
  "important_regulation_conclusions": []
}}

Rules:
1. Preserve stable facts, preferences, unresolved questions, and important decisions.
2. Do not invent facts not supported by the conversation.
3. If something is uncertain, either omit it or keep it cautiously.
4. Keep the summary compact and structured.
5. Do not include unnecessary repetition.
6. Focus only on information useful for future conversation continuity.

Conversation material to summarize:
{json.dumps(summary_input, indent=2)}

Return only JSON.
""".strip()
