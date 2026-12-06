"""Chat page: streaming answers, result panels, follow-up buttons and PDF attachments."""

from __future__ import annotations

import re

import requests
import streamlit as st

from app.ui import common
from app.ui.chat_render import _format_assistant_message_content, render_panels, render_pathway_graph
from app.ui.components import render_plan

EXAMPLE_QUESTIONS = {
    "CSE_GEN": [
        "Which requirements do I still have left?",
        "Plan my remaining semesters until the 4th semester without overloading.",
        "Should I choose the thesis, scholarly paper or coursework-only option?",
        "Which companies that hire from IIITD match my resume?",
    ],
    "CSE_AI": [
        "What do I need to graduate with the AI specialization?",
        "Plan my remaining semesters until the 4th semester without overloading.",
        "What are my placement chances in AI vs SDE?",
        "Compare my progress under General and AI.",
    ],
}
REGULATION_HINT = re.compile(r"regulat|rule|policy|ordinance|curricul", re.I)
TRANSCRIPT_HINT = re.compile(r"transcript|marksheet|grade|result|semester", re.I)
RESUME_HINT = re.compile(r"resume|cv\b|curriculum.?vitae", re.I)


def load_history(session_id: str) -> list[dict]:
    try:
        turns = common.api("GET", f"/chat/session/{session_id}/history", timeout=10).get("turns", [])
    except common.BackendError:
        return []
    messages = []
    for turn in turns:
        metadata = turn.get("metadata") or {}
        messages.append({"role": "user", "content": turn.get("user_message", "")})
        messages.append({
            "role": "assistant",
            "content": turn.get("assistant_message", ""),
            "advisor_facts": metadata.get("advisor_facts") or {},
            "citations": metadata.get("citations") or [],
            "verification": metadata.get("verification") or {},
            "pathway_graph": metadata.get("pathway_graph"),
            "suggested_actions": metadata.get("suggested_actions") or [],
            "semester_plan": metadata.get("semester_plan"),
            "has_trajectory": metadata.get("has_trajectory"),
        })
    return messages


def _run_action(action: dict) -> None:
    kind = action.get("action")
    if kind == "ask":
        st.session_state.pending_question = action.get("prompt") or action.get("label")
        st.rerun()
    elif kind == "open_trajectory":
        st.switch_page(st.session_state.pages["trajectory"])
    elif kind in ("open_profile", "open_rules"):
        st.switch_page(st.session_state.pages["profile"])
    elif kind == "open_interview":
        st.switch_page(st.session_state.pages["trajectory"])


def render_actions(actions: list[dict], key: str) -> None:
    if not actions:
        return
    columns = st.columns(len(actions))
    for i, (column, action) in enumerate(zip(columns, actions)):
        if column.button(action["label"], key=f"action_{key}_{i}", width="stretch",
                         type="primary" if action.get("action") == "open_trajectory" else "secondary"):
            _run_action(action)


def render_assistant_extras(message: dict, key: str) -> None:
    render_panels(message.get("advisor_facts"), message.get("citations"), message.get("verification"), key=key)
    if message.get("semester_plan"):
        with st.expander("Semester plan to the 4th semester", expanded=True):
            render_plan(message["semester_plan"], key=f"plan_{key}")
    render_pathway_graph(message.get("pathway_graph"), graph_key=f"pathway_graph_{key}")
    if message.get("rules"):
        st.info(message["rules"]["message"])
    render_actions(message.get("suggested_actions") or [], key)


def render_message(message: dict, index: int) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(_format_assistant_message_content(message["content"]))
            render_assistant_extras(message, str(index))
        else:
            st.markdown(message["content"])
            for name in message.get("attachments") or []:
                st.caption(f"📎 {name}")


def _attachment_field(name: str) -> str:
    if RESUME_HINT.search(name):
        return "resume_file"
    if REGULATION_HINT.search(name):
        return "regulation_files"
    if TRANSCRIPT_HINT.search(name):
        return "transcript_files"
    return "regulation_files"  # PDFs dropped into chat are usually regulations


def ask_backend(data: dict, files: list) -> dict | None:
    result = None
    with st.status("Thinking…", expanded=True) as status:
        try:
            with requests.post(f"{common.BACKEND_URL}/chat/stream", data=data, files=files, stream=True,
                               timeout=common.REQUEST_TIMEOUT_S) as response:
                response.raise_for_status()
                for event, payload in common.iter_sse(response):
                    if event == "progress":
                        status.update(label=f"{payload['label']}…")
                        status.write(f"✓ {payload['label']}  ·  {payload['elapsed_s']}s")
                    elif event == "answer":
                        result = payload
                        status.update(label=f"Answered in {payload.get('elapsed_s', 0):.0f}s")
                    elif event == "rules" and result is not None:
                        result["rules"] = payload
                        result.setdefault("suggested_actions", []).insert(
                            0, {"label": "Review rules from your PDF", "action": "open_rules"})
                    elif event == "error":
                        status.update(label="The advisor failed", state="error")
                        st.error(payload.get("message", "Unknown error"))
                        return None
        except requests.exceptions.RequestException as error:
            status.update(label="Backend unreachable", state="error")
            st.error(f"Could not reach the advisor backend at {common.BACKEND_URL}: {error}")
            return None
        status.update(state="complete", expanded=False)
    return result


def page() -> None:
    track_names, _ = common.tracks()
    track = st.session_state.get("track", "CSE_GEN")
    if not st.session_state.history_loaded:
        st.session_state.messages = load_history(st.session_state.session_id)
        st.session_state.history_loaded = True

    st.title("Chat with your advisor")
    current = common.profile()
    st.caption(f"Advising for **{track_names.get(track, track)}**"
               + (" · using your saved profile" if current and current.get("courses") else "")
               + " · answers are checked against the IIITD course directory.")

    pending = st.session_state.pop("pending_question", None)
    if not st.session_state.messages and not pending:
        with st.container(border=True):
            st.markdown("**Ask anything about courses, requirements, placements or research.** "
                        "Attach a regulation PDF with 📎 and I will read its rules.")
            columns = st.columns(2)
            for i, example in enumerate(EXAMPLE_QUESTIONS.get(track, EXAMPLE_QUESTIONS["CSE_GEN"])):
                if columns[i % 2].button(example, key=f"example_{i}", width="stretch"):
                    st.session_state.pending_question = example
                    st.rerun()

    for index, message in enumerate(st.session_state.messages):
        render_message(message, index)

    submitted = st.chat_input("Ask about courses, requirements, placements or projects… (📎 attach PDFs)",
                              accept_file="multiple", file_type=["pdf", "txt", "docx"])
    question, uploads = pending, []
    if submitted:
        question = getattr(submitted, "text", None) or (submitted if isinstance(submitted, str) else "")
        uploads = list(getattr(submitted, "files", []) or [])
        if not question and uploads:
            question = "I attached a document. What are the important rules and what do they mean for me?"
    if not question:
        return

    user_message = {"role": "user", "content": question, "attachments": [u.name for u in uploads]}
    st.session_state.messages.append(user_message)
    render_message(user_message, len(st.session_state.messages) - 1)

    files = [(_attachment_field(u.name), (u.name, u.getvalue(), u.type or "application/octet-stream"))
             for u in uploads]
    data = {"message": question, "session_id": st.session_state.session_id,
            "career_preference": st.session_state.get("career_goal", "Placement"), "specialization": track}
    if current:
        data["profile_id"] = current["profile_id"]
    elif any(field == "regulation_files" for field, _ in files):
        data["profile_id"] = common.ensure_profile()["profile_id"]  # rules need a profile to be saved to

    with st.chat_message("assistant"):
        result = ask_backend(data, files)
        if not result:
            return
        st.write_stream(re.split(r"(\s+)", result.get("answer", "")))
        message = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "pathway_graph": result.get("pathway_graph"),
            "advisor_facts": result.get("advisor_facts") or {},
            "citations": result.get("citations") or [],
            "verification": result.get("verification") or {},
            "suggested_actions": result.get("suggested_actions") or [],
            "semester_plan": result.get("semester_plan"),
            "rules": result.get("rules"),
        }
        if result.get("trajectory"):
            st.session_state.trajectory = result["trajectory"]
        index = len(st.session_state.messages)
        render_assistant_extras(message, f"live{index}")
        st.session_state.messages.append(message)
    if result.get("rules"):
        common.profile(refresh=True)
