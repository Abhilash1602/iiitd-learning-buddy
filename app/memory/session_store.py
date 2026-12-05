import json
import sqlite3
from datetime import datetime
from pathlib import Path
from datetime import timedelta
from typing import Any, Dict, List, Optional

from app.core.config import settings

DB_PATH = Path(settings.SESSION_DB_PATH)
MEMORY_DIR = DB_PATH.parent
_INITIALIZED_PATHS: set[str] = set()


def get_connection() -> sqlite3.Connection:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_session_store() -> None:
    if str(DB_PATH) in _INITIALIZED_PATHS and DB_PATH.exists():
        return
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                message_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                last_updated TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                user_message TEXT NOT NULL,
                assistant_message TEXT NOT NULL,
                intent TEXT,
                metadata_json TEXT,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_summaries (
                session_id TEXT PRIMARY KEY,
                summary_json TEXT NOT NULL,
                summary_last_updated TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                artifact_key TEXT NOT NULL,
                artifact_data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(session_id, artifact_type, artifact_key),
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)
        conn.commit()
    _INITIALIZED_PATHS.add(str(DB_PATH))


def ensure_session_exists(session_id: str) -> None:
    now = datetime.utcnow().isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO sessions (session_id, message_count, created_at, last_updated)
            VALUES (?, 0, ?, ?)
        """, (session_id, now, now))
        conn.commit()


def append_session_turn(
    session_id: str,
    user_message: str,
    assistant_message: str,
    intent: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    now = datetime.utcnow().isoformat()
    metadata_json = json.dumps(metadata or {})

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO chat_turns (
                session_id, timestamp, user_message, assistant_message, intent, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (session_id, now, user_message, assistant_message, intent, metadata_json))

        conn.execute("""
            UPDATE sessions
            SET message_count = message_count + 1,
                last_updated = ?
            WHERE session_id = ?
        """, (now, session_id))

        row = conn.execute("""
            SELECT message_count, last_updated
            FROM sessions
            WHERE session_id = ?
        """, (session_id,)).fetchone()

        conn.commit()

    return {
        "session_id": session_id,
        "message_count": row["message_count"],
        "last_updated": row["last_updated"],
    }


def load_session_history(session_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    initialize_session_store()
    ensure_session_exists(session_id)

    query = """
        SELECT timestamp, user_message, assistant_message, intent, metadata_json
        FROM chat_turns
        WHERE session_id = ?
        ORDER BY id ASC
    """
    params: list[Any] = [session_id]

    if limit is not None:
        query = """
            SELECT timestamp, user_message, assistant_message, intent, metadata_json
            FROM (
                SELECT id, timestamp, user_message, assistant_message, intent, metadata_json
                FROM chat_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
        """
        params = [session_id, limit]

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    history = []
    for row in rows:
        try:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        except json.JSONDecodeError:
            metadata = {}

        history.append({
            "timestamp": row["timestamp"],
            "user_message": row["user_message"],
            "assistant_message": row["assistant_message"],
            "intent": row["intent"] or "",
            "metadata": metadata,
        })

    return history


def get_session_message_count(session_id: str) -> int:
    initialize_session_store()
    ensure_session_exists(session_id)

    with get_connection() as conn:
        row = conn.execute("""
            SELECT message_count
            FROM sessions
            WHERE session_id = ?
        """, (session_id,)).fetchone()

    return int(row["message_count"]) if row else 0


def save_session_summary(session_id: str, summary_data: Dict[str, Any]) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    now = datetime.utcnow().isoformat()
    summary_json = json.dumps(summary_data)

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO session_summaries (session_id, summary_json, summary_last_updated)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary_json = excluded.summary_json,
                summary_last_updated = excluded.summary_last_updated
        """, (session_id, summary_json, now))
        conn.commit()

    return {
        "session_id": session_id,
        "summary_last_updated": now,
    }


def load_session_summary(session_id: str) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    with get_connection() as conn:
        row = conn.execute("""
            SELECT summary_json
            FROM session_summaries
            WHERE session_id = ?
        """, (session_id,)).fetchone()

    if not row:
        return {}

    try:
        parsed = json.loads(row["summary_json"])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}

def save_session_artifact(
    session_id: str,
    artifact_type: str,
    artifact_key: str,
    artifact_data: Dict[str, Any],
) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    now = datetime.utcnow().isoformat()
    artifact_data_json = json.dumps(artifact_data)

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO session_artifacts (
                session_id, artifact_type, artifact_key,
                artifact_data_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, artifact_type, artifact_key) DO UPDATE SET
                artifact_data_json = excluded.artifact_data_json,
                updated_at = excluded.updated_at
        """, (session_id, artifact_type, artifact_key, artifact_data_json, now, now))
        conn.commit()

    return {
        "session_id": session_id,
        "artifact_type": artifact_type,
        "artifact_key": artifact_key,
        "updated_at": now,
    }


def load_session_artifact(
    session_id: str,
    artifact_type: str,
    artifact_key: str,
) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    with get_connection() as conn:
        row = conn.execute("""
            SELECT artifact_data_json
            FROM session_artifacts
            WHERE session_id = ? AND artifact_type = ? AND artifact_key = ?
        """, (session_id, artifact_type, artifact_key)).fetchone()

    if not row:
        return {}

    try:
        return json.loads(row["artifact_data_json"])
    except json.JSONDecodeError:
        return {}

def delete_old_chat_turns_keep_latest(session_id: str, keep_latest: int = 8) -> Dict[str, Any]:
    initialize_session_store()
    ensure_session_exists(session_id)

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id
            FROM chat_turns
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (session_id, keep_latest)).fetchall()

        keep_ids = [row["id"] for row in rows]

        if keep_ids:
            placeholders = ",".join("?" for _ in keep_ids)
            params = [session_id] + keep_ids
            conn.execute(
                f"""
                DELETE FROM chat_turns
                WHERE session_id = ?
                AND id NOT IN ({placeholders})
                """,
                params,
            )
        else:
            conn.execute("""
                DELETE FROM chat_turns
                WHERE session_id = ?
            """, (session_id,))

        row = conn.execute("""
            SELECT COUNT(*) AS remaining_count
            FROM chat_turns
            WHERE session_id = ?
        """, (session_id,)).fetchone()

        conn.execute("""
            UPDATE sessions
            SET message_count = ?,
                last_updated = ?
            WHERE session_id = ?
        """, (
            int(row["remaining_count"]) if row else 0,
            datetime.utcnow().isoformat(),
            session_id,
        ))

        conn.commit()

    return {
        "session_id": session_id,
        "remaining_count": int(row["remaining_count"]) if row else 0,
        "kept_latest": keep_latest,
    }


_SESSION_TABLES = ("chat_turns", "session_summaries", "session_artifacts", "sessions")


def delete_session_data(session_id: str) -> Dict[str, Any]:
    """Delete every stored turn, summary and uploaded artifact of one session."""
    initialize_session_store()
    deleted: Dict[str, int] = {}
    with get_connection() as conn:
        for table in _SESSION_TABLES:
            cursor = conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
            deleted[table] = cursor.rowcount
        conn.commit()
    return {"session_id": session_id, "deleted": deleted}


def purge_expired_sessions(ttl_days: Optional[int] = None) -> int:
    """Delete sessions idle for longer than ``ttl_days`` (default SESSION_TTL_DAYS)."""
    initialize_session_store()
    days = settings.SESSION_TTL_DAYS if ttl_days is None else ttl_days
    cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()  # timestamps are stored in UTC
    with get_connection() as conn:
        rows = conn.execute("SELECT session_id FROM sessions WHERE last_updated < ?", (cutoff,)).fetchall()
    for row in rows:
        delete_session_data(row["session_id"])
    return len(rows)
