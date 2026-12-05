"""Yes/no interview that customises the trajectory tree and the semester plan.

For each unanswered question the decision agent first tries to infer the answer from the
student's own profile (courses, grades, resume skills). A confident inference is stored as
"inferred" and shown as "We think: Yes (0.86), change?"; otherwise the student is asked.
Questions that only the student can answer (TA duty, internship) are always asked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.memory import profile_store
from app.services import decision_service
from app.services.profile_service import profile_context


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    options: tuple[str, ...]
    effect: str  # what the answer changes, shown to the student
    inferable: bool = True
    inference_question: str = ""  # phrasing for the decision agent (third person)


QUESTIONS: tuple[Question, ...] = (
    Question("career_goal", "After the M.Tech, are you aiming for a placement or for research?",
             ("placement", "research", "undecided"), "Expands or prunes the research branch.",
             inference_question="Based on this student's profile, are they more likely aiming for an industry "
                                "placement, for research, or undecided?"),
    Question("prefer_ai_over_sde", "Would you rather work in AI/ML than in software development (SDE)?",
             ("yes", "no"), "Highlights the AI/ML or the SDE branch.",
             inference_question="Do this student's skills and projects lean towards AI/ML rather than general "
                                "software development?"),
    Question("open_to_thesis", "Are you open to doing a thesis (16 credits over semesters 3-4)?",
             ("yes", "no"), "Keeps or removes the thesis option in your plan.",
             inference_question="Does this profile show research interest (papers, research projects or "
                                "research assistantships) suggesting the student would do a thesis?"),
    Question("grade_safe_electives", "Should electives favour courses where past students scored well?",
             ("yes", "no"), "Weights recommendations by past A-grade share.", inferable=False),
    Question("will_ta", "Will you take TA duty (it counts as 4 credits of semester load)?",
             ("yes", "no"), "Reserves 4 credits per semester in the plan.", inferable=False),
    Question("comfortable_math", "Are you comfortable with maths-heavy courses (probability, optimisation)?",
             ("yes", "no"), "Allows or avoids theory-heavy electives.",
             inference_question="Do this student's grades in mathematical or machine-learning theory courses "
                                "suggest they are comfortable with maths-heavy courses?"),
    Question("comfortable_systems", "Are you comfortable with systems courses (OS, networks, distributed systems)?",
             ("yes", "no"), "Allows or avoids systems-heavy electives.",
             inference_question="Does this profile (systems courses, grades, systems skills) suggest the "
                                "student is comfortable with systems courses?"),
    Question("has_internship", "Do you already have an internship or job offer lined up?",
             ("yes", "no"), "Adjusts semester-4 load for internship credits.", inferable=False),
)
BY_ID = {q.id: q for q in QUESTIONS}


def _inference_context(profile: dict[str, Any]) -> dict[str, Any]:
    """Minimised context: derived fields only, never raw documents."""
    context = profile_context(profile)
    return {
        "cgpa": context["cgpa"],
        "courses": [f"{c['course_name'] or c['course_code']}: {c['grade']}" for c in context["completed_courses"]],
        "skills": context["skills"][:20],
        "interests": context["interests"][:8],
        "skill_lean": context["skill_lean"],
        "projects": [p.get("name") for p in ((profile.get("meta") or {}).get("highlights") or {}).get("projects", [])],
    }


def infer_answer(profile: dict[str, Any], question: Question, backend: str | None = None) -> dict[str, Any] | None:
    if not question.inferable:
        return None
    context = _inference_context(profile)
    if not (context["courses"] or context["skills"]):
        return None
    decision = decision_service.decide(question.inference_question, list(question.options), context, backend=backend)
    return {"answer": decision.choice, "confidence": decision.confidence, "probabilities": decision.probabilities,
            "backend": decision.backend, "error": decision.error}


def _payload(question: Question, inferred: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": question.id, "text": question.text, "options": list(question.options), "effect": question.effect,
            "inferred": inferred}


def next_question(profile_id: str, *, infer: bool = True, backend: str | None = None) -> dict[str, Any]:
    """Return the next question to show, inferring answers where the decision agent is confident.

    Confident inferences are saved (source "inferred") and returned so the UI can show
    "We think: ..., change?"; the loop then moves on to the next question.
    """
    profile = profile_store.get_profile(profile_id)
    if profile is None:
        raise KeyError(profile_id)
    answers = profile.get("answers") or {}
    inferred_now = []
    for question in QUESTIONS:
        if question.id in answers:
            continue
        guess = infer_answer(profile, question, backend) if infer else None
        if guess and not guess["error"] and guess["confidence"] >= settings.DECISION_CONFIDENCE_THRESHOLD \
                and guess["answer"] != "undecided":
            profile_store.set_answer(profile_id, question.id, guess["answer"], source="inferred",
                                     confidence=guess["confidence"])
            inferred_now.append({**_payload(question), "answer": guess["answer"], "confidence": guess["confidence"],
                                 "probabilities": guess["probabilities"]})
            continue
        return {"question": _payload(question, guess), "inferred": inferred_now,
                "answered": len(answers) + len(inferred_now), "total": len(QUESTIONS)}
    return {"question": None, "inferred": inferred_now, "answered": len(QUESTIONS), "total": len(QUESTIONS)}


def answer(profile_id: str, question_id: str, value: str) -> None:
    question = BY_ID.get(question_id)
    if question is None:
        raise KeyError(question_id)
    if value == "skip":
        profile_store.set_answer(profile_id, question_id, "skipped", source="user")
        return
    if value not in question.options:
        raise ValueError(f"Answer must be one of {', '.join(question.options)}.")
    profile_store.set_answer(profile_id, question_id, value, source="user", confidence=1.0)
