"""Backend client, session state and the shared sidebar."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_S = int(os.getenv("UI_REQUEST_TIMEOUT_S", "600"))
CAREER_GOALS = ["Placement", "Research", "Balanced"]
FALLBACK_TRACKS = [
    {"scope": "CSE_GEN", "name": "M.Tech CSE (General)"},
    {"scope": "CSE_AI", "name": "M.Tech CSE (AI Specialization)"},
]


class BackendError(RuntimeError):
    pass


def api(method: str, path: str, *, timeout: int | None = None, **kwargs) -> Any:
    """Call the backend and return JSON; raises BackendError with a readable message."""
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=timeout or REQUEST_TIMEOUT_S, **kwargs)
    except requests.exceptions.RequestException as error:
        raise BackendError(f"Could not reach the advisor backend at {BACKEND_URL}: {error}") from error
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text[:300]
        raise BackendError(f"{detail or response.reason} (HTTP {response.status_code})")
    return response.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_backend_info() -> dict:
    info = {"meta": {}, "health": {}, "error": ""}
    try:
        info["meta"] = requests.get(f"{BACKEND_URL}/meta", timeout=5).json()
        info["health"] = requests.get(f"{BACKEND_URL}/health", timeout=10).json()
    except requests.exceptions.RequestException as error:
        info["error"] = str(error)
    return info


def iter_sse(response: requests.Response):
    event, data_lines = "message", []
    for line in response.iter_lines(decode_unicode=True):
        if line is None:
            continue
        if line == "":
            if data_lines:
                yield event, json.loads("\n".join(data_lines))
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())


# --------------------------------------------------------------------------- #
# Session state: chat session id and local profile id both live in the URL, so a
# browser refresh (or a bookmark) brings the student back to the same data.
# --------------------------------------------------------------------------- #
def init_state() -> None:
    params = st.query_params
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(params.get("session_id", "") or "") or str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.sent_files = set()
        st.session_state.history_loaded = False
    if "profile_id" not in st.session_state:
        st.session_state.profile_id = str(params.get("profile_id", "") or "")
        st.session_state.profile = None
    st.query_params["session_id"] = st.session_state.session_id
    if st.session_state.profile_id:
        st.query_params["profile_id"] = st.session_state.profile_id


def new_chat() -> None:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.sent_files = set()
    st.session_state.history_loaded = True
    st.query_params["session_id"] = st.session_state.session_id


def profile(refresh: bool = False) -> dict | None:
    """The local profile (cached in session state); None if the student has not created one."""
    pid = st.session_state.get("profile_id")
    if not pid:
        return None
    if refresh or st.session_state.get("profile") is None:
        try:
            st.session_state.profile = api("GET", f"/profile/{pid}", timeout=20)
        except BackendError:
            st.session_state.profile_id = ""
            st.session_state.profile = None
            st.query_params.pop("profile_id", None)
            return None
    return st.session_state.profile


def set_profile(data: dict) -> None:
    st.session_state.profile = data
    st.session_state.profile_id = data["profile_id"]
    st.query_params["profile_id"] = data["profile_id"]
    st.session_state.pop("trajectory", None)  # profile changed: rebuild the tree


def ensure_profile() -> dict:
    current = profile()
    if current:
        return current
    created = api("POST", "/profile", json={"track": st.session_state.get("track", ""),
                                            "goal": st.session_state.get("career_goal", "")}, timeout=20)
    set_profile(created)
    return created


def tracks() -> tuple[dict[str, str], str]:
    backend = fetch_backend_info()
    items = (backend["meta"] or {}).get("specializations") or FALLBACK_TRACKS
    return {t["scope"]: t["name"] for t in items}, (backend["meta"] or {}).get("default_program_scope", "CSE_GEN")


def sidebar() -> None:
    track_names, default_scope = tracks()
    current = profile()
    with st.sidebar:
        st.header("🎓 Your programme")
        scopes = list(track_names)
        preferred = (current or {}).get("track") or st.session_state.get("track") or default_scope
        track = st.selectbox("Track", scopes, index=scopes.index(preferred) if preferred in scopes else 0,
                             format_func=lambda s: track_names.get(s, s))
        goal = st.radio("Career goal", CAREER_GOALS, horizontal=True,
                        index=CAREER_GOALS.index(st.session_state.get("career_goal", "Placement")))
        changed = track != st.session_state.get("track")
        st.session_state.track, st.session_state.career_goal = track, goal
        if current and changed and current.get("track") != track:
            try:
                set_profile(api("PUT", f"/profile/{current['profile_id']}", json={"track": track}, timeout=20))
            except BackendError as error:
                st.warning(str(error))

        if current:
            score = (current.get("completeness") or {}).get("score", 0)
            st.progress(score / 100, text=f"Profile {score}% complete")
            cgpa = current.get("cgpa")
            st.caption(f"CGPA {cgpa:g}" + (" (estimated)" if current.get("cgpa_estimated") else "")
                       if cgpa is not None else "No marksheet yet")
        else:
            st.info("No profile yet. Open **Profile** to upload your marksheet and resume.")

        col_new, col_delete = st.columns(2)
        if col_new.button("New chat", width="stretch"):
            new_chat()
            st.rerun()
        if col_delete.button("Delete chat", width="stretch", help="Delete this conversation from the server"):
            try:
                api("DELETE", f"/chat/session/{st.session_state.session_id}", timeout=10)
                st.toast("Conversation deleted.")
            except BackendError:
                pass
            new_chat()
            st.rerun()

        st.divider()
        backend = fetch_backend_info()
        if backend["error"]:
            st.error(f"Backend offline ({BACKEND_URL})")
        else:
            health = backend["health"] or {}
            model = (health.get("llm") or {}).get("synthesizer") or {}
            pack = health.get("knowledge_pack") or {}
            st.caption(f"Model `{model.get('model') or '?'}` via {model.get('provider') or '?'}")
            st.caption(f"Knowledge pack v{pack.get('version') or '?'} · k ≥ {pack.get('k_anonymity') or '?'}"
                       f" · graph {'on' if health.get('neo4j_available') else 'off'}")
            if pack.get("data_source") in ("sample", "partial"):
                st.caption("Demo data: placement, grade and project statistics are synthetic samples, "
                           "not IIITD records.")
            decision = health.get("decision_backend") or "local_logprobs"
            if decision == "jev":
                st.caption("Yes/no decisions: hosted Jev API (sends derived profile fields, no documents).")
            else:
                st.caption(f"Yes/no decisions: local model ({decision.replace('_', ' ')}).")
            st.caption("Your profile stays in the local database on this machine.")
