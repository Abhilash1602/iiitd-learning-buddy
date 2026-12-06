"""Turn extracted uploads into the local student profile, and describe what is still missing."""

from __future__ import annotations

from typing import Any

from app.memory import profile_store
from app.services.skill_normalizer import extract_skills

# Skill -> broad interest area, used to infer interests from a resume.
_INTEREST_BY_SKILL = {
    "Machine Learning": "machine learning", "Deep Learning": "deep learning", "PyTorch": "deep learning",
    "TensorFlow": "deep learning", "NLP": "natural language processing", "LLMs / GenAI": "generative ai",
    "Computer Vision": "computer vision", "Reinforcement Learning": "reinforcement learning",
    "Statistics": "statistics", "Data Analysis": "data science", "Big Data": "data engineering",
    "Cloud": "cloud computing", "DevOps": "systems", "Distributed Systems": "distributed systems",
    "Operating Systems": "systems", "Computer Networks": "networks", "Databases": "databases",
    "Security": "security", "Web Development": "software engineering",
    "Data Structures & Algorithms": "algorithms", "Embedded / Hardware": "embedded systems",
    "MLOps": "mlops", "Graph Databases": "databases",
}
AI_SKILLS = {"Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "NLP", "LLMs / GenAI",
             "Computer Vision", "Reinforcement Learning", "Statistics", "MLOps"}
SDE_SKILLS = {"C++", "Java", "Go", "Rust", "JavaScript", "TypeScript", "Web Development", "Databases", "SQL",
              "NoSQL", "Distributed Systems", "Operating Systems", "Computer Networks", "Cloud", "DevOps",
              "Data Structures & Algorithms", "Linux"}


def resume_highlights(resume: dict[str, Any]) -> dict[str, Any]:
    """The few resume facts the advisor actually uses, in a form the UI can show and the student can edit."""
    skills = resume.get("canonical_skills") or extract_skills(resume.get("skills") or [])
    projects = []
    for project in resume.get("projects") or []:
        tech = extract_skills([*(project.get("technologies") or []), project.get("description") or "",
                               project.get("name") or ""])
        projects.append({"name": project.get("name"), "summary": project.get("description"), "skills": tech})
    projects.sort(key=lambda p: -len(p["skills"]))
    experience = [
        {"role": w.get("role"), "company": w.get("company"), "summary": w.get("description")}
        for w in resume.get("work_experience") or []
        if (w.get("role") or "N/A") != "N/A" or (w.get("company") or "N/A") != "N/A"
    ]
    inferred = []
    for skill in skills:
        area = _INTEREST_BY_SKILL.get(skill)
        if area and area not in inferred:
            inferred.append(area)
    stated = [i for i in resume.get("interests") or [] if i and i != "N/A"]
    ai_score = len(AI_SKILLS & set(skills))
    sde_score = len(SDE_SKILLS & set(skills))
    lean = "AI/ML" if ai_score > sde_score else "SDE" if sde_score > ai_score else "balanced"
    return {
        "top_skills": skills[:12],
        "projects": projects[:3],
        "experience": experience[:3],
        "interests": list(dict.fromkeys([*stated, *inferred]))[:8],
        "skill_lean": {"lean": lean, "ai_skills": ai_score, "sde_skills": sde_score},
    }


def apply_marksheet(profile_id: str, extracted: dict[str, Any]) -> dict[str, Any]:
    courses = extracted.get("structured_data") or []
    meta = extracted.get("transcript_meta") or {}
    stored = profile_store.replace_courses(profile_id, courses, source="marksheet")
    profile_store.replace_terms(profile_id, meta.get("terms") or [])
    update: dict[str, Any] = {"cgpa": meta.get("cgpa"), "cgpa_estimated": bool(meta.get("cgpa_estimated")),
                              "marksheet_method": extracted.get("extraction_method")}
    # The marksheet's programme line only fills an empty track; the student's own choice wins
    # (a General transcript does not say whether the student is heading for the AI specialisation).
    current = profile_store.get_profile(profile_id) or {}
    track = None if current.get("track") else (meta.get("program_scope") or None)
    profile_store.update_profile(profile_id, track=track, meta=update)
    warnings = []
    if not stored:
        warnings.append("No course rows could be read. If the PDF is a scan, enable VISION_MODEL or "
                        "type your courses in the table.")
    if meta.get("cgpa_estimated"):
        warnings.append("SGPA/CGPA were computed from grade points x credits because the marksheet did not "
                        "print them. Check them against your marksheet.")
    return {"courses": stored, "terms": meta.get("terms") or [], "cgpa": meta.get("cgpa"),
            "program_scope": meta.get("program_scope"), "warnings": warnings}


def apply_resume(profile_id: str, extracted: dict[str, Any]) -> dict[str, Any]:
    resume = extracted.get("structured_data") or {}
    highlights = resume_highlights(resume)
    profile_store.set_skills(profile_id, highlights["top_skills"] + [
        s for s in (resume.get("canonical_skills") or []) if s not in highlights["top_skills"]], source="resume")
    tenth = (resume.get("10th") or {}).get("marks")
    twelfth = (resume.get("12th") or {}).get("marks")
    profile_store.update_profile(profile_id, meta={
        "highlights": highlights,
        "interests": highlights["interests"],
        "tenth_marks": tenth if tenth not in (None, "N/A") else None,
        "twelfth_marks": twelfth if twelfth not in (None, "N/A") else None,
    })
    warnings = [] if highlights["top_skills"] else ["No skills were recognised in the resume."]
    return {"highlights": highlights, "warnings": warnings}


def apply_timetable(profile_id: str, parsed: dict[str, Any]) -> dict[str, Any]:
    profile_store.update_profile(profile_id, meta={"offered_term": parsed.get("term"),
                                                   "offered_courses": parsed.get("offered")})
    warnings = [] if parsed.get("offered") else ["No known course codes were found in the timetable."]
    return {**parsed, "warnings": warnings}


def completeness(profile: dict[str, Any]) -> dict[str, Any]:
    """Score 0-100 plus concrete 'add X to sharpen Y' suggestions."""
    meta = profile.get("meta") or {}
    checks = [
        (bool(profile.get("courses")), 30, "Upload your semester marksheet",
         "degree audit, CGPA scenario and course plan"),
        (bool(profile.get("skills")), 20, "Upload a recent resume", "company fit and AI-vs-SDE lean"),
        (bool(profile.get("track")), 10, "Pick your track (General or AI)", "which rules apply"),
        (len(profile.get("answers") or {}) >= 3, 20, "Answer a few yes/no questions",
         "which trajectory branches to expand"),
        (bool(meta.get("offered_courses")), 10, "Upload next term's timetable",
         "recommendations limited to courses actually offered"),
        (bool(meta.get("interests")), 10, "Add your interests", "course and lab matching"),
    ]
    score = sum(weight for done, weight, *_ in checks if done)
    missing = [{"action": action, "improves": improves} for done, _, action, improves in checks if not done]
    return {"score": score, "missing": missing}


def profile_context(profile: dict[str, Any]) -> dict[str, Any]:
    """Compact profile summary for agent prompts and tools (no raw documents)."""
    meta = profile.get("meta") or {}
    return {
        "track": profile.get("track"),
        "goal": profile.get("goal"),
        "cgpa": profile.get("cgpa"),
        "cgpa_estimated": profile.get("cgpa_estimated"),
        "terms": profile.get("terms"),
        "completed_courses": profile_store.completed_rows(profile),
        "skills": profile_store.skill_names(profile),
        "interests": meta.get("interests") or [],
        "skill_lean": (meta.get("highlights") or {}).get("skill_lean"),
        "answers": {k: v["answer"] for k, v in (profile.get("answers") or {}).items()},
        "offered_term": meta.get("offered_term"),
        "offered_courses": meta.get("offered_courses") or [],
        "rules": profile.get("rules"),
    }
