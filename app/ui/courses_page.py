"""Courses page: load-aware plan for the remaining semesters."""

from __future__ import annotations

import streamlit as st

from app.ui import common
from app.ui.components import render_plan


def page() -> None:
    st.title("Plan to the 4th semester")
    profile = common.profile()
    if not profile or not profile.get("courses"):
        st.info("Upload your marksheet on the Profile page first; the plan starts from the courses you have done.")
        if st.button("Go to Profile", type="primary"):
            st.switch_page(st.session_state.pages["profile"])
        return

    answers = profile.get("answers") or {}
    cgpa = profile.get("cgpa")
    load = (profile.get("rules") or {}).get("load") or {}
    threshold = load.get("overload_min_cgpa", 8.0)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        option = c1.selectbox("Completion option", ["default", "thesis", "capstone", "scholarly_paper", "coursework"],
                              help="Default: capstone for AI, coursework for General.")
        ta = c2.toggle("I will do TA duty", value=answers.get("will_ta", {}).get("answer") == "yes",
                       help="TA duty counts as 4 credits of your semester load.")
        overload_choice = c3.selectbox("Overload", ["only if needed", "use when allowed", "never"],
                                       help=f"Allowed only with CGPA ≥ {threshold}.")
        grade_safe = c4.toggle("Prefer grade-friendly electives",
                               value=answers.get("grade_safe_electives", {}).get("answer") == "yes")
        if cgpa is not None:
            allowed = cgpa >= threshold
            st.caption(f"Your CGPA {cgpa:g}: overload {'allowed' if allowed else 'not allowed'} "
                       f"(needs ≥ {threshold}).")

    body = {"option": None if option == "default" else option, "ta_semesters": bool(ta),
            "allow_overload": {"only if needed": None, "use when allowed": True, "never": False}[overload_choice],
            "prefer_grade_safe": grade_safe}
    key = repr(sorted(body.items())) + str(profile.get("updated_at"))
    if st.session_state.get("plan_key") != key:
        with st.spinner("Planning your semesters…"):
            try:
                st.session_state.plan = common.api("POST", f"/profile/{profile['profile_id']}/plan", json=body,
                                                   timeout=120)
                st.session_state.plan_key = key
            except common.BackendError as error:
                st.error(str(error))
                return
    render_plan(st.session_state.plan, key="courses_plan")
