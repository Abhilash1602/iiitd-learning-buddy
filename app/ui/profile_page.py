"""Profile page: upload marksheet / resume / timetable / regulation, check and correct what was read."""

from __future__ import annotations

import streamlit as st

from app.ui import common

GRADES = ["A+", "A", "A-", "B", "B-", "C", "C-", "D", "F", "S", "W", "I"]


def _upload(kind: str, file) -> None:
    profile = common.ensure_profile()
    with st.spinner(f"Reading your {kind}…"):
        try:
            body = common.api("POST", f"/profile/{profile['profile_id']}/upload", data={"kind": kind},
                              files={"file": (file.name, file.getvalue(), file.type or "application/octet-stream")})
        except common.BackendError as error:
            st.error(str(error))
            return
    common.set_profile(body["profile"])
    st.session_state[f"last_{kind}"] = body["result"]
    st.rerun()


def _regulation(file) -> None:
    profile = common.ensure_profile()
    with st.spinner("Reading the regulation page by page and checking each rule (about a minute)…"):
        try:
            common.api("POST", f"/profile/{profile['profile_id']}/regulation",
                       files={"file": (file.name, file.getvalue(), file.type or "application/pdf")})
        except common.BackendError as error:
            st.error(str(error))
            return
    common.profile(refresh=True)
    st.rerun()


def _uploads(profile: dict | None) -> None:
    st.subheader("1 · Your documents")
    st.caption("Files are read on this machine and only the extracted fields are kept, in the local database. "
               "Nothing is added to IIITD data.")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("**Semester marksheet**")
        st.caption("PDF from ERP (scans work too, slower).")
        file = st.file_uploader("Marksheet", type=["pdf", "txt"], key="up_marksheet", label_visibility="collapsed")
        if file and st.button("Read marksheet", key="go_marksheet", type="primary", width="stretch"):
            _upload("marksheet", file)
        if st.session_state.get("last_marksheet"):
            result = st.session_state["last_marksheet"]
            st.success(f"{result['courses']} courses read" + (f", CGPA {result['cgpa']}" if result.get("cgpa") else ""))
            for warning in result.get("warnings") or []:
                st.caption(f"⚠ {warning}")
    with c2, st.container(border=True):
        st.markdown("**Recent resume**")
        st.caption("Skills, projects and interests are extracted.")
        file = st.file_uploader("Resume", type=["pdf", "docx", "txt"], key="up_resume", label_visibility="collapsed")
        if file and st.button("Read resume", key="go_resume", type="primary", width="stretch"):
            _upload("resume", file)
    with c3, st.container(border=True):
        st.markdown("**Next term's timetable** (optional)")
        st.caption("PDF or Excel from the academic office.")
        file = st.file_uploader("Timetable", type=["pdf", "xlsx", "xls", "csv"], key="up_timetable",
                                label_visibility="collapsed")
        if file and st.button("Read timetable", key="go_timetable", width="stretch"):
            _upload("timetable", file)
        meta = (profile or {}).get("meta") or {}
        if meta.get("offered_courses"):
            st.caption(f"{len(meta['offered_courses'])} offered courses ({meta.get('offered_term') or 'term unknown'})")


def _academics(profile: dict) -> None:
    st.subheader("2 · Courses and grades")
    st.caption("Fix anything the reader got wrong; SGPA/CGPA are recomputed from your edits.")
    rows = [{k: c.get(k) for k in ("course_code", "course_name", "credits", "grade", "semester")}
            for c in profile.get("courses") or []]
    edited = st.data_editor(
        rows or [{"course_code": "", "course_name": "", "credits": 4, "grade": "", "semester": "Sem 1"}],
        num_rows="dynamic", width="stretch", key="courses_editor",
        column_config={
            "course_code": st.column_config.TextColumn("Code", required=True),
            "course_name": st.column_config.TextColumn("Course"),
            "credits": st.column_config.NumberColumn("Credits", min_value=1, max_value=16, step=1),
            "grade": st.column_config.SelectboxColumn("Grade", options=GRADES),
            "semester": st.column_config.TextColumn("Semester"),
        },
    )
    terms = profile.get("terms") or []
    if terms:
        st.dataframe([{"Term": t["term"], "SGPA": t.get("sgpa"), "CGPA": t.get("cgpa"),
                       "Source": "computed" if t.get("estimated") else "marksheet"} for t in terms],
                     hide_index=True, width="stretch")
    if st.button("Save courses", key="save_courses"):
        courses = [r for r in edited if str(r.get("course_code") or "").strip()]
        try:
            common.set_profile(common.api("PUT", f"/profile/{profile['profile_id']}", json={"courses": courses}))
            st.toast("Courses saved; CGPA recomputed.")
            st.rerun()
        except common.BackendError as error:
            st.error(str(error))


def _skills(profile: dict) -> None:
    st.subheader("3 · Skills and interests")
    highlights = (profile.get("meta") or {}).get("highlights") or {}
    if highlights:
        lean = highlights.get("skill_lean") or {}
        st.caption(f"Resume lean: **{lean.get('lean', '?')}** ({lean.get('ai_skills', 0)} AI/ML skills, "
                   f"{lean.get('sde_skills', 0)} software skills)")
        for project in highlights.get("projects") or []:
            st.markdown(f"- **{project.get('name')}**: {project.get('summary') or ''} "
                        f"<span style='color:#64748b'>({', '.join(project.get('skills') or [])})</span>",
                        unsafe_allow_html=True)
    current_skills = [s["skill"] for s in profile.get("skills") or []]
    try:
        from app.services.skill_normalizer import all_canonical_skills

        options = sorted(set(all_canonical_skills()) | set(current_skills))
    except Exception:
        options = sorted(set(current_skills))
    skills = st.multiselect("Skills", options, default=current_skills, key="skills_select")
    interests = st.text_input("Interests (comma separated)",
                              ", ".join((profile.get("meta") or {}).get("interests") or []), key="interests_input")
    if st.button("Save skills and interests", key="save_skills"):
        try:
            common.set_profile(common.api("PUT", f"/profile/{profile['profile_id']}", json={
                "skills": skills, "interests": [i.strip() for i in interests.split(",") if i.strip()]}))
            st.toast("Saved.")
            st.rerun()
        except common.BackendError as error:
            st.error(str(error))


def _rules(profile: dict) -> None:
    st.subheader("4 · Programme rules")
    accepted = profile.get("rules")
    pending = (profile.get("meta") or {}).get("pending_rules")
    if accepted:
        st.success(f"Using rules from **{accepted.get('source')}**: "
                   + ", ".join(f"{k} = {v}" for k, v in {**accepted.get('load', {}), **accepted.get('program', {})}.items()
                               if k not in ("verified", "source")))
        if st.button("Go back to the built-in rules", key="reset_rules"):
            common.set_profile(common.api("DELETE", f"/profile/{profile['profile_id']}/rules"))
            st.rerun()
    else:
        st.caption("Using the built-in 2025 M.Tech CSE / 2024 CS&AI rules. Semester load limits (overload needs "
                   "CGPA ≥ 8, TA counts as 4 credits) are defaults until a regulation PDF confirms them.")
    file = st.file_uploader("Upload your batch's regulation PDF", type=["pdf", "txt"], key="up_regulation")
    if file and st.button("Read rules", key="go_regulation"):
        _regulation(file)
    if not pending:
        return
    st.markdown(f"**Rules read from {pending['source']}** ({pending['pages']} pages; "
                f"{pending['rejected_proposals']} unsupported proposals discarded)")
    found = [d for d in pending["diff"] if d["change"] != "not_found"]
    selection = st.data_editor(
        [{"accept": d["status"] == "found", "rule": d["description"], "built-in": d["builtin"],
          "from PDF": d["extracted"], "change": d["change"],
          "checked": "✔ confirmed" if d["status"] == "found" else "⚠ not confirmed",
          "page": d["page"], "quote": d["quote"], "key": d["key"]} for d in found],
        hide_index=True, width="stretch", key="rules_editor", disabled=["rule", "built-in", "from PDF", "change",
                                                                         "checked", "page", "quote", "key"],
        column_config={"key": None, "quote": st.column_config.TextColumn("Quote", width="large")},
    )
    missing = [d["description"] for d in pending["diff"] if d["change"] == "not_found"]
    if missing:
        st.caption("Not stated in this PDF (built-in values stay): " + "; ".join(missing))
    buckets = pending.get("buckets") or []
    include_buckets = False
    if buckets:
        with st.expander(f"Requirement buckets found ({len(buckets)})"):
            for bucket in buckets:
                st.markdown(f"- **{bucket['name']}**: {bucket['min_credits']} credits · matched courses: "
                            f"{', '.join(bucket['course_codes']) or 'none'} (p. {bucket['page']})")
            include_buckets = st.checkbox("Replace the built-in requirement buckets with these "
                                          "(only if every bucket lists the right courses)", key="include_buckets")
    if st.button("Apply selected rules", type="primary", key="apply_rules"):
        keys = [row["key"] for row in selection if row["accept"]]
        try:
            common.set_profile(common.api("PUT", f"/profile/{profile['profile_id']}/rules",
                                          json={"accepted_keys": keys, "include_buckets": include_buckets}))
            st.toast(f"{len(keys)} rule(s) applied to your audit and plan.")
            st.rerun()
        except common.BackendError as error:
            st.error(str(error))


def page() -> None:
    st.title("Your profile")
    profile = common.profile()
    if profile:
        completeness = profile.get("completeness") or {}
        st.progress(completeness.get("score", 0) / 100, text=f"Profile {completeness.get('score', 0)}% complete")
        for item in completeness.get("missing") or []:
            st.caption(f"➕ {item['action']} → sharper {item['improves']}")
    _uploads(profile)
    if not profile:
        if st.button("Start without documents", key="create_empty"):
            common.ensure_profile()
            st.rerun()
        return
    st.divider()
    _academics(profile)
    st.divider()
    _skills(profile)
    st.divider()
    _rules(profile)
    st.divider()
    with st.expander("Delete my profile"):
        st.caption("Removes your courses, grades, skills, answers and rules from this machine's database.")
        if st.button("Delete everything", type="primary", key="delete_profile"):
            try:
                common.api("DELETE", f"/profile/{profile['profile_id']}", timeout=20)
            except common.BackendError as error:
                st.error(str(error))
            st.session_state.profile_id = ""
            st.session_state.profile = None
            st.session_state.pop("trajectory", None)
            st.query_params.pop("profile_id", None)
            st.toast("Profile deleted.")
            st.rerun()
