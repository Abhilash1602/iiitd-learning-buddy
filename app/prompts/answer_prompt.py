def build_regulation_answer_prompt(user_query: str, retrieved_regulation_context: str, neo4j_context: str = "") -> str:
    return f"""
User question:
{user_query}

Retrieved regulation context:
{retrieved_regulation_context}

Knowledge Graph Context (If available):
{neo4j_context}

Answer the question using the context above. Keep the answer clear and concise.
""".strip()

def build_general_answer_prompt(
    user_query: str,
    intent: str,
    resume_text: str,
    transcript_text: str,
    neo4j_context: str
) -> str:
    return f"""
User question:
{user_query}

Detected intent:
{intent}

Knowledge Graph Student Profile:
{neo4j_context}

Resume text:
{resume_text}

Transcript text:
{transcript_text}

Answer the user's question clearly and helpfully.
Use the Knowledge Graph profile, transcript, and resume to provide a highly personalized answer. 
If the provided information is insufficient, say so clearly. Keep the answer concise.
""".strip()

REGULATION_SYSTEM_PROMPT = "You are a helpful IIIT-Delhi academic regulations advisor."
GENERAL_SYSTEM_PROMPT = "You are a helpful IIIT-Delhi academic advisor."