"""Trajectory page: yes/no interview (decision agent) beside the career decision tree."""

from __future__ import annotations

import streamlit as st

from app.ui import common
from app.ui.components import find_node, render_node_details, render_tree, render_tree_legend


def _load_tree(profile_id: str) -> dict | None:
    if st.session_state.get("trajectory") is None:
        with st.spinner("Building your trajectory from past batches' statistics…"):
            try:
                st.session_state.trajectory = common.api("GET", f"/profile/{profile_id}/trajectory", timeout=120)
            except common.BackendError as error:
                st.error(str(error))
                return None
    return st.session_state.trajectory


def _answer(profile_id: str, question_id: str, value: str) -> None:
    try:
        common.set_profile(common.api("POST", f"/profile/{profile_id}/interview/answer",
                                      json={"question_id": question_id, "answer": value}, timeout=20))
    except common.BackendError as error:
        st.error(str(error))
        return
    st.session_state.pop("interview", None)
    st.rerun()


def _interview(profile: dict) -> None:
    pid = profile["profile_id"]
    st.markdown("#### Quick questions")
    if st.session_state.get("interview") is None:
        with st.spinner("The decision agent is checking what it can infer from your profile…"):
            try:
                st.session_state.interview = common.api("GET", f"/profile/{pid}/interview/next", timeout=180)
            except common.BackendError as error:
                st.error(str(error))
                return
        common.profile(refresh=True)
        st.session_state.pop("trajectory", None)
    state = st.session_state.interview
    st.progress(state["answered"] / max(state["total"], 1), text=f"{state['answered']}/{state['total']} answered")
    for item in state.get("inferred") or []:
        st.caption(f"🤖 Inferred from your profile: *{item['text']}* → **{item['answer']}** "
                   f"({round(item['confidence'] * 100)}% sure)")
    question = state.get("question")
    if question:
        with st.container(border=True):
            st.markdown(f"**{question['text']}**")
            st.caption(question["effect"])
            guess = question.get("inferred")
            if guess and not guess.get("error"):
                st.caption(f"My guess: {guess['answer']} ({round(guess['confidence'] * 100)}% sure, not enough to "
                           "assume)")
            options = question["options"] + ["skip"]
            columns = st.columns(2)  # the interview column is narrow: two buttons per row
            for index, option in enumerate(options):
                if columns[index % 2].button(option.capitalize(), key=f"q_{question['id']}_{option}", width="stretch",
                                 type="primary" if guess and guess.get("answer") == option else "secondary"):
                    _answer(pid, question["id"], option)
    else:
        st.success("All questions answered. The tree reflects your answers.")
    answers = profile.get("answers") or {}
    if answers:
        with st.expander("Your answers"):
            for qid, answer in answers.items():
                cols = st.columns([3, 1])
                source = "🤖 inferred" if answer.get("source") == "inferred" else "you"
                cols[0].markdown(f"`{qid}` → **{answer['answer']}** ({source})")
                if cols[1].button("Change", key=f"reset_{qid}"):
                    common.set_profile(common.api("DELETE", f"/profile/{pid}/interview/{qid}", timeout=20))
                    st.session_state.pop("interview", None)
                    st.session_state.pop("trajectory", None)
                    st.rerun()


def page() -> None:
    st.title("Your career trajectory")
    profile = common.profile()
    if not profile:
        st.info("Create a profile first: upload your marksheet (and ideally your resume) on the Profile page.")
        if st.button("Go to Profile", type="primary"):
            st.switch_page(st.session_state.pages["profile"])
        return

    left, right = st.columns([1, 2.2], gap="large")
    with left:
        _interview(profile)
    with right:
        tree = _load_tree(profile["profile_id"])
        if not tree:
            return
        summary = tree.get("summary") or {}
        if summary.get("likely_scenario"):
            rate = summary.get("likely_scenario_placement_rate")
            st.markdown(f"Most likely branch: **{summary['likely_scenario']}**"
                        + (f" · past placement rate **{round(rate * 100)}%**" if rate is not None else "")
                        + (f" · focus: {', '.join(summary['likely_goals'])}" if summary.get("likely_goals") else ""))
        render_tree_legend()
        clicked = render_tree(tree, key="trajectory_tree")
        if clicked:
            st.session_state.selected_node = clicked
        selected = find_node(tree["root"], st.session_state.get("selected_node") or "")
        if selected:
            render_node_details(selected)
        for item in tree.get("missing_inputs") or []:
            st.caption(f"➕ {item}")
        with st.expander("How these numbers are made"):
            for key, text in (tree.get("methodology") or {}).items():
                st.markdown(f"- **{key}**: {text}")
            st.caption(summary.get("data_note", ""))
        if st.button("Rebuild tree", key="rebuild_tree"):
            st.session_state.pop("trajectory", None)
            st.rerun()
