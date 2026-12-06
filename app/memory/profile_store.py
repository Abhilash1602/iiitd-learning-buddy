"""Persistent student profile, stored only in the local SQLite file on the student's machine.

A profile outlives chat sessions (no TTL) and holds what the student uploaded or typed:
courses and grades, per-term SGPA/CGPA, skills, interview answers, and any programme
rules accepted from an uploaded regulation PDF. ``delete_profile`` removes all of it.
Nothing here is ever sent to the knowledge pack or to a remote service.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Iterable

from app.memory import session_store

PROFILE_TABLES = ("profile_courses", "profile_terms", "profile_skills", "profile_answers",
                  "profile_rules", "profiles")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS profiles (
        profile_id TEXT PRIMARY KEY,
        track TEXT NOT NULL DEFAULT '',
        goal TEXT NOT NULL DEFAULT '',
        meta_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS profile_courses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        profile_id TEXT NOT NULL,
        course_code TEXT NOT NULL,
        course_name TEXT NOT NULL DEFAULT '',
        credits INTEGER,
        grade TEXT NOT NULL DEFAULT '',
        grade_points REAL,
        semester TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT 'user'
    )""",
    """CREATE TABLE IF NOT EXISTS profile_terms (
        profile_id TEXT NOT NULL,
        term TEXT NOT NULL,
        sgpa REAL,
        cgpa REAL,
        estimated INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (profile_id, term)
    )""",
    """CREATE TABLE IF NOT EXISTS profile_skills (
        profile_id TEXT NOT NULL,
        skill TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'user',
        PRIMARY KEY (profile_id, skill)
    )""",
    """CREATE TABLE IF NOT EXISTS profile_answers (
        profile_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        answer TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'user',
        confidence REAL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (profile_id, question_id)
    )""",
    """CREATE TABLE IF NOT EXISTS profile_rules (
        profile_id TEXT PRIMARY KEY,
        rules_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
)

_initialized: set[str] = set()


def _now() -> str:
    return datetime.utcnow().isoformat()


def _conn():
    key = str(session_store.DB_PATH)
    conn = session_store.get_connection()
    if key not in _initialized or not session_store.DB_PATH.exists():
        for statement in _SCHEMA:
            conn.execute(statement)
        conn.commit()
        _initialized.add(key)
    return conn


def _touch(conn, profile_id: str) -> None:
    conn.execute("UPDATE profiles SET updated_at = ? WHERE profile_id = ?", (_now(), profile_id))


def create_profile(track: str = "", goal: str = "") -> str:
    profile_id = uuid.uuid4().hex
    now = _now()
    with _conn() as conn:
        conn.execute(
            "INSERT INTO profiles (profile_id, track, goal, meta_json, created_at, updated_at) VALUES (?, ?, ?, '{}', ?, ?)",
            (profile_id, track, goal, now, now),
        )
    return profile_id


def profile_exists(profile_id: str) -> bool:
    with _conn() as conn:
        return conn.execute("SELECT 1 FROM profiles WHERE profile_id = ?", (profile_id,)).fetchone() is not None


def get_profile(profile_id: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE profile_id = ?", (profile_id,)).fetchone()
        if row is None:
            return None
        courses = [dict(r) for r in conn.execute(
            "SELECT course_code, course_name, credits, grade, grade_points, semester, source "
            "FROM profile_courses WHERE profile_id = ? ORDER BY id", (profile_id,))]
        terms = [
            {**dict(r), "estimated": bool(r["estimated"])}
            for r in conn.execute("SELECT term, sgpa, cgpa, estimated FROM profile_terms WHERE profile_id = ?",
                                  (profile_id,))
        ]
        skills = [dict(r) for r in conn.execute(
            "SELECT skill, source FROM profile_skills WHERE profile_id = ? ORDER BY skill", (profile_id,))]
        answers = {
            r["question_id"]: {"answer": r["answer"], "source": r["source"], "confidence": r["confidence"]}
            for r in conn.execute(
                "SELECT question_id, answer, source, confidence FROM profile_answers WHERE profile_id = ?",
                (profile_id,))
        }
        rules_row = conn.execute("SELECT rules_json FROM profile_rules WHERE profile_id = ?", (profile_id,)).fetchone()

    meta = json.loads(row["meta_json"] or "{}")
    cgpa = meta.get("cgpa")
    cgpa_estimated = bool(meta.get("cgpa_estimated"))
    if cgpa is None and terms:
        latest = [t for t in terms if t.get("cgpa") is not None]
        if latest:
            cgpa, cgpa_estimated = latest[-1]["cgpa"], latest[-1]["estimated"]
    return {
        "profile_id": profile_id,
        "track": row["track"],
        "goal": row["goal"],
        "cgpa": cgpa,
        "cgpa_estimated": cgpa_estimated,
        "meta": meta,
        "courses": courses,
        "terms": terms,
        "skills": skills,
        "answers": answers,
        "rules": json.loads(rules_row["rules_json"]) if rules_row else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def update_profile(profile_id: str, *, track: str | None = None, goal: str | None = None,
                   meta: dict[str, Any] | None = None) -> None:
    """Set track/goal and merge keys into the profile's meta (cgpa, interests, highlights, ...)."""
    with _conn() as conn:
        row = conn.execute("SELECT meta_json FROM profiles WHERE profile_id = ?", (profile_id,)).fetchone()
        if row is None:
            raise KeyError(profile_id)
        merged = {**json.loads(row["meta_json"] or "{}"), **(meta or {})}
        merged = {k: v for k, v in merged.items() if v is not None}
        if track is not None:
            conn.execute("UPDATE profiles SET track = ? WHERE profile_id = ?", (track, profile_id))
        if goal is not None:
            conn.execute("UPDATE profiles SET goal = ? WHERE profile_id = ?", (goal, profile_id))
        conn.execute("UPDATE profiles SET meta_json = ? WHERE profile_id = ?", (json.dumps(merged), profile_id))
        _touch(conn, profile_id)


def replace_courses(profile_id: str, courses: Iterable[dict[str, Any]], source: str = "user") -> int:
    rows = [
        (
            profile_id,
            str(c.get("course_code") or "").replace(" ", "").upper(),
            str(c.get("course_name") or ""),
            int(c["credits"]) if str(c.get("credits") or "").strip().isdigit() else None,
            str(c.get("grade") or "").upper(),
            c.get("grade_points"),
            str(c.get("semester") or ""),
            str(c.get("source") or source),
        )
        for c in courses
        if str(c.get("course_code") or "").strip()
    ]
    with _conn() as conn:
        conn.execute("DELETE FROM profile_courses WHERE profile_id = ?", (profile_id,))
        conn.executemany(
            "INSERT INTO profile_courses (profile_id, course_code, course_name, credits, grade, grade_points, "
            "semester, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        _touch(conn, profile_id)
    return len(rows)


def replace_terms(profile_id: str, terms: Iterable[dict[str, Any]]) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM profile_terms WHERE profile_id = ?", (profile_id,))
        conn.executemany(
            "INSERT OR REPLACE INTO profile_terms (profile_id, term, sgpa, cgpa, estimated) VALUES (?, ?, ?, ?, ?)",
            [(profile_id, t["term"], t.get("sgpa"), t.get("cgpa"), int(bool(t.get("estimated"))))
             for t in terms if t.get("term")],
        )
        _touch(conn, profile_id)


def set_skills(profile_id: str, skills: Iterable[str], source: str = "user", replace_source: bool = True) -> None:
    """Store skills; by default replaces earlier skills from the same source."""
    cleaned = sorted({s.strip() for s in skills if s and s.strip()})
    with _conn() as conn:
        if replace_source:
            conn.execute("DELETE FROM profile_skills WHERE profile_id = ? AND source = ?", (profile_id, source))
        conn.executemany(
            "INSERT OR IGNORE INTO profile_skills (profile_id, skill, source) VALUES (?, ?, ?)",
            [(profile_id, s, source) for s in cleaned],
        )
        _touch(conn, profile_id)


def set_answer(profile_id: str, question_id: str, answer: str, source: str = "user",
               confidence: float | None = None) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO profile_answers (profile_id, question_id, answer, source, confidence, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", (profile_id, question_id, answer, source, confidence, _now()))
        _touch(conn, profile_id)


def clear_answer(profile_id: str, question_id: str) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM profile_answers WHERE profile_id = ? AND question_id = ?", (profile_id, question_id))


def save_rules(profile_id: str, rules: dict[str, Any] | None) -> None:
    with _conn() as conn:
        if rules is None:
            conn.execute("DELETE FROM profile_rules WHERE profile_id = ?", (profile_id,))
        else:
            conn.execute("INSERT OR REPLACE INTO profile_rules (profile_id, rules_json, updated_at) VALUES (?, ?, ?)",
                         (profile_id, json.dumps(rules), _now()))
        _touch(conn, profile_id)


def delete_profile(profile_id: str) -> dict[str, int]:
    deleted: dict[str, int] = {}
    with _conn() as conn:
        for table in PROFILE_TABLES:
            deleted[table] = conn.execute(f"DELETE FROM {table} WHERE profile_id = ?", (profile_id,)).rowcount
    return deleted


def completed_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Profile courses in the row shape advisor_tools expects."""
    return [
        {"course_code": c["course_code"], "course_name": c["course_name"], "credits": c["credits"],
         "grade": c["grade"], "semester": c["semester"]}
        for c in profile.get("courses") or []
    ]


def skill_names(profile: dict[str, Any]) -> list[str]:
    return [s["skill"] for s in profile.get("skills") or []]
