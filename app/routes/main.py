import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.core.config import DEFAULT_PROGRAM_SCOPE, SPECIALIZATIONS
from app.memory.session_store import purge_expired_sessions
from app.routes.chat import router as chat_router
from app.routes.profile import router as profile_router
from app.services import advisor_tools, decision_service, knowledge_pack
from app.services.llm_service import describe_active_model
from app.services.neo4j_service import neo4j_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        purged = purge_expired_sessions()
        if purged:
            logger.info("Purged %d expired session(s)", purged)
    except Exception as exc:
        logger.warning("Session purge skipped: %s", exc)
    yield


app = FastAPI(title="IIITD Learning Pathway Advisor", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(profile_router)


@app.get("/health")
def health():
    manifest = knowledge_pack.manifest()
    return {
        "status": "ok",
        "llm": {role: describe_active_model(role) for role in ("planner", "analyzer", "synthesizer")},
        "neo4j_available": neo4j_service.is_available(),
        "decision_backend": decision_service.active_backend(),
        "knowledge_pack": {
            "version": manifest.get("pack_version"),
            "built_at": manifest.get("built_at"),
            "k_anonymity": manifest.get("k_anonymity"),
            "files": len(manifest.get("files") or []),
            "data_source": knowledge_pack.data_source(),
        },
    }


@app.get("/meta")
def meta():
    """Options a UI needs: tracks and the default track."""
    return {
        "specializations": [{"scope": scope, "name": name} for scope, name in SPECIALIZATIONS.items()],
        "default_program_scope": DEFAULT_PROGRAM_SCOPE,
    }


@app.get("/courses")
def search_courses(q: str = "", limit: int = 20):
    """Search the public course directory by code, name or acronym."""
    needle = q.strip().lower()
    rows = []
    for code, course in advisor_tools.course_catalog().items():
        if code != course["course_code"]:
            continue  # cross-listed alias of a course already listed
        haystack = f"{code} {course['course_name']} {course['acronym']}".lower()
        if not needle or needle in haystack:
            rows.append({k: course[k] for k in ("course_code", "all_codes", "course_name", "credits", "terms",
                                                 "prerequisite_text")})
        if len(rows) >= min(limit, 100):
            break
    return {"query": q, "results": rows}


@app.get("/courses/{course_code}")
def get_course(course_code: str):
    course = advisor_tools.course_catalog().get(course_code.replace(" ", "").upper())
    if not course:
        raise HTTPException(status_code=404, detail="Course not in the IIITD course directory.")
    return course
