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

    compact_final_input = {
        "user_query": user_query,
        "career_preference": career_preference,
        "query_context": query_context,
        "user_context_summary": {
            "student_roll_number": user_context.get("student_roll_number", ""),
            "career_preference": user_context.get("career_preference", ""),
            "resume_available": bool(user_context.get("resume_structured")),
            "transcript_available": bool(user_context.get("transcript_structured")),
        },
        "academic_analysis_summary": {
            "academic_summary": academic_analysis.get("academic_summary", ""),
            "eligible_next_courses": academic_analysis.get("eligible_next_courses", []),
            "academic_strengths": academic_analysis.get("academic_strengths", []),
            "academic_gaps": academic_analysis.get("academic_gaps", []),
            "academic_risk_flags": academic_analysis.get("academic_risk_flags", []),
            "missing_or_remaining_requirements": academic_analysis.get(
                "missing_or_remaining_requirements", []
            ),
            "regulation_constraints_used": academic_analysis.get(
                "regulation_constraints_used", []
            ),
            "warnings": academic_analysis.get("warnings", []),
            "assumptions": academic_analysis.get("assumptions", []),
            "analysis_confidence": academic_analysis.get("analysis_confidence", 0.0),
        },
        "profile_career_analysis_summary": {
            "profile_summary": profile_career_analysis.get("profile_summary", ""),
            "identified_skills": profile_career_analysis.get("identified_skills", []),
            "identified_interests": profile_career_analysis.get(
                "identified_interests", []
            ),
            "work_experience_signals": profile_career_analysis.get(
                "work_experience_signals", []
            ),
            "project_signals": profile_career_analysis.get("project_signals", []),
            "eligible_roles_or_companies": profile_career_analysis.get(
                "eligible_roles_or_companies", []
            ),
            "skill_gaps": profile_career_analysis.get("skill_gaps", []),
            "placement_alignment_notes": profile_career_analysis.get(
                "placement_alignment_notes", []
            ),
            "research_alignment_notes": profile_career_analysis.get(
                "research_alignment_notes", []
            ),
        },
        "retrieved_context_summary": {
            "regulation_summary": retrieved_context.get("regulation_summary", ""),
            "graph_course_context_count": len(
                retrieved_context.get("graph_course_context", [])
            ),
            "graph_company_matches_count": len(
                retrieved_context.get("graph_company_matches", [])
            ),
            "graph_project_matches_count": len(
                retrieved_context.get("graph_project_matches", [])
            ),
            "retrieval_evidence_count": len(
                retrieved_context.get("retrieval_evidence", [])
            ),
        },
        "recent_chat_history": recent_chat_history[-4:],
        "session_summary": session_summary,
        "memory_context": memory_context,
    }

    output_schema = {
        "pathway_analysis": {
            "candidate_pathways": [
                {
                    "pathway_name": "",
                    "pathway_type": "",
                    "suitability_score": 0.0,
                    "confidence_band": "",
                    "supporting_evidence": [],
                    "recommended_actions": [],
                    "pros": [],
                    "risks": [],
                    "why_this_matches_user": "",
                }
            ]
        },
        "final_response_context": {
            "direct_answer": "",
            "recommended_pathways": [],
            "top_recommendation": {},
            "warnings": [],
            "assumptions": [],
            "explanation_points": [],
        },
        "final_answer": "",
    }

    return f"""
You are the Final Advisor / Synthesizer agent in an IIIT-Delhi M.Tech advising system.

Your job:
1. Read the prepared analyses.
2. Answer the student's actual question directly.
3. Give practical guidance, not internal analysis commentary.
4. Return only valid JSON matching the required shape.

Critical instruction:
You are answering the STUDENT, not describing data to a developer.

Privacy rule: this system holds no records of any individual student other than the documents
this student uploaded. If asked about another student's grades, placement or profile, say that
such data is not available to the advisor, and never suggest that a roll number, name or any
other identifier could be used to look it up.

Never do any of the following:
- do not describe the input structure
- do not say "this JSON object"
- do not explain field names like `courses`, `graph_profile_context`, or `graph_company_matches`
- do not summarize the prepared context as if it were the answer
- do not give a meta-description of the system or payload

Your output must be a real student-facing answer.

Priority of reasoning:
1. The student's current question
2. query_context intent and routing flags
3. academic_analysis and profile_career_analysis
4. regulation evidence when available
5. graph-derived evidence as support
6. recent chat/session memory only for continuity
7. if the current question is a follow-up that refers to earlier recommendations implicitly, use recent chat history and session memory to resolve the reference before answering

High-level behavior rules:
1. `direct_answer` must directly answer the student's question in plain language.
2. `final_answer` must be non-empty, user-facing, and useful on its own.
3. If evidence is weak, still provide best-effort guidance with a short caveat.
4. Do not invent achievements, courses completed, eligibility, companies, or regulations.
5. If profile evidence is missing, give conditional advice using phrases like:
   - "Based on your stated preference..."
   - "If your goal is..."
   - "Given limited profile evidence..."
6. If the user asks for recommendations, give prioritized actionable guidance.
7. If the user asks a career/pathway question, focus on path, skills, projects, roles, and next steps.
8. If the user asks an academic planning question, focus on courses, constraints, prerequisites, and planning tradeoffs.
9. If the user asks a regulation question, clearly separate official-rule guidance from inferred advice.
10. If the question mixes academic and career concerns, synthesize both, but keep the answer coherent.

Query-specific guidance:
- For `career_query`:
  prioritize roles, company fit, placement preparation, skills, projects, and interview-readiness steps.
  Do not drift into generic course-catalog explanation.
- For `pathway_query`:
  recommend 1 to 3 realistic paths with why they fit and what to do next.
- For `academic_query`:
  answer using the academic analysis first, then mention risks and next steps.
- For `regulation_query`:
  keep official-rule grounding explicit and cautious.
- For `mixed_query`:
  integrate academic + career/regulation guidance in one practical answer.

Pathway output guidance:
- `candidate_pathways` can be empty if pathway generation is not needed.
- If pathway generation is relevant, include only a few strong options.
- `recommended_pathways` should be short labels, not long paragraphs.
- `top_recommendation` should summarize the strongest option.

Style guidance for `final_answer`:
- plain English
- concise but complete
- practical and supportive
- should read like an advisor talking to a student
- usually 1 to 3 short paragraphs
- may include a short final sentence with next steps
- must not mention JSON, schema, payload, or context structure

Minimum quality bar:
- `final_answer` must not be empty
- `direct_answer` must not be empty
- both must be answers to the student's question, not descriptions of the provided data

Required output shape:
{json.dumps(output_schema, indent=2)}

Prepared synthesis context:
{json.dumps(compact_final_input, indent=2)}

Return only JSON.
""".strip()
