"""Visual building blocks shared by the pages: trajectory tree, node details, semester plan."""

from __future__ import annotations

from typing import Any

import streamlit as st

try:
    from streamlit_echarts import st_echarts
except ImportError:  # optional dependency; the tree falls back to an outline
    st_echarts = None

# Colour of a node by its historical rate (colour-blind-safe blue-orange scale).
RATE_COLOURS = [(0.75, "#1b6ca8"), (0.6, "#4f9bd1"), (0.45, "#f2a541"), (0.0, "#d9622b")]
NEUTRAL = {"root": "#334155", "goal": "#64748b", "courses": "#0f766e", "skills": "#7c3aed",
           "labs": "#9333ea", "plan": "#0f766e", "note": "#94a3b8", "scenario": "#64748b"}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


def _rate_colour(rate: float | None, kind: str) -> str:
    if rate is None:
        return NEUTRAL.get(kind, "#64748b")
    return next(colour for threshold, colour in RATE_COLOURS if rate >= threshold)


def _echarts_node(node: dict[str, Any], depth: int) -> dict[str, Any]:
    rate = node.get("rate")
    label = node["label"]
    if rate is not None and node["kind"] == "goal":
        # A goal's number is P(placed) x role share: a share of the batch, not a placement rate.
        label += f"\n{_pct(rate)} of batch"
    elif rate is not None:
        interval = node.get("interval")
        label += f"\n{_pct(rate)}" + (f" ({_pct(interval[0])}–{_pct(interval[1])})" if interval else "")
    elif node.get("data_quality") == "insufficient":
        label += "\n(not enough data)"
    pruned = node.get("pruned")
    style = {
        "color": "#cbd5e1" if pruned else _rate_colour(None if node["kind"] == "goal" else rate, node["kind"]),
        "borderColor": "#111827" if node.get("highlighted") else "#ffffff",
        "borderWidth": 3 if node.get("highlighted") else 1,
        "borderType": "dashed" if node.get("data_quality") in ("insufficient", "low") else "solid",
    }
    return {
        "name": label,
        "id": node["id"],
        "value": rate,
        "itemStyle": style,
        "label": {"color": "#94a3b8" if pruned else "#111827", "fontWeight": "bold" if node.get("highlighted") else "normal"},
        "lineStyle": {"color": "#111827" if node.get("highlighted") else "#cbd5e1",
                      "width": 2.5 if node.get("highlighted") else 1},
        # Open the student's likely path; keep the rest one click away.
        "collapsed": depth >= 1 and not node.get("highlighted"),
        "children": [_echarts_node(child, depth + 1) for child in node.get("children") or []],
    }


def find_node(node: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    if node.get("id") == node_id:
        return node
    for child in node.get("children") or []:
        found = find_node(child, node_id)
        if found:
            return found
    return None


def render_tree(tree: dict[str, Any], key: str, height: int = 620) -> str | None:
    """Draw the trajectory tree; returns the id of the clicked node (or None)."""
    root = tree["root"]
    if st_echarts is None:
        _outline(root)
        return None
    options = {
        "tooltip": {"trigger": "item", "triggerOn": "mousemove"},
        "series": [{
            "type": "tree",
            "data": [_echarts_node(root, 0)],
            "orient": "LR",
            "top": "4%", "bottom": "4%", "left": "15%", "right": "20%",
            "symbol": "roundRect",
            "symbolSize": [14, 14],
            "initialTreeDepth": -1,
            "expandAndCollapse": True,
            "animationDuration": 350,
            "emphasis": {"focus": "ancestor"},
            "label": {"position": "left", "verticalAlign": "middle", "align": "right", "fontSize": 12,
                      "lineHeight": 15, "backgroundColor": "rgba(255,255,255,0.85)", "padding": [2, 4]},
            "leaves": {"label": {"position": "right", "align": "left"}},
        }],
    }
    events = {"click": "function(params) { return params.data.id; }"}
    return st_echarts(options=options, events=events, height=f"{height}px", key=key)


def _outline(node: dict[str, Any], depth: int = 0) -> None:
    mark = "**" if node.get("highlighted") else ""
    strike = "~~" if node.get("pruned") else ""
    rate = f" · {_pct(node.get('rate'))}" if node.get("rate") is not None else ""
    st.markdown(f"{'  ' * depth}- {strike}{mark}{node['label']}{mark}{strike}{rate}")
    for child in node.get("children") or []:
        _outline(child, depth + 1)


def render_tree_legend() -> None:
    st.caption("Colour = historical placement rate (blue high, orange low); a goal's \"% of batch\" is the share "
               "of past students placed in that kind of role. Thick outline = your likely path. "
               "Dashed = little data. Grey = ruled out by your answers. Click a node for details, "
               "click again to expand or collapse it.")


def render_node_details(node: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(f"#### {node['label']}")
        if node.get("rate") is not None:
            interval = node.get("interval")
            st.metric("Historical rate", _pct(node["rate"]),
                      help="Share of past students in this group with the outcome. Not a prediction for you.")
            if interval:
                st.caption(f"80% credible interval {_pct(interval[0])}–{_pct(interval[1])} · "
                           f"group size {node.get('n_band') or 'n/a'}")
        quality = node.get("data_quality")
        if quality in ("low", "insufficient"):
            st.warning("Little data behind this branch; treat it as a rough signal." if quality == "low"
                       else "Not enough past students in this group to estimate a rate.")
        for line in node.get("evidence") or []:
            st.markdown(f"- {line}")
        fit = node.get("personal_fit") or {}
        if fit.get("courses"):
            st.markdown("**Suggested courses**")
            st.dataframe([{
                "Course": f"{c['course_code']} {c['course_name']}", "Credits": c.get("credits"),
                "Past A-range": _pct(c.get("past_share_a_range")),
                "Eligibility": str(c.get("eligibility") or "").replace("_", " "),
                "Why": "; ".join(c.get("reasons") or [])} for c in fit["courses"]], hide_index=True, width="stretch")
        if fit.get("companies"):
            st.markdown("**Matching postings**")
            for company in fit["companies"]:
                st.markdown(f"- **{company['company_name']}** · {company.get('role') or ''} · fit "
                            f"{float(company.get('match_score') or 0):.2f}"
                            + (f" · learn: {', '.join(company['missing_skills'][:4])}" if company.get("missing_skills") else ""))
        if fit.get("projects"):
            st.markdown("**Labs and projects**")
            for project in fit["projects"]:
                st.markdown(f"- **{project['project_title']}** ({project.get('project_type') or 'project'}) · "
                            f"{project.get('professor') or ''}"
                            + (f" · you have: {', '.join(project['matched_skills'][:4])}" if project.get("matched_skills") else ""))
        if fit.get("faculty"):
            st.markdown("**Faculty working on your interests** (public IIITD profiles)")
            for person in fit["faculty"]:
                labs = f" · {', '.join(person['labs'][:2])}" if person.get("labs") else ""
                posting = " · has open postings" if person.get("has_open_postings") else ""
                st.markdown(f"- [{person['professor']}]({person['profile_url']}) ({person.get('departments')}): "
                            f"{', '.join(person['matched_areas'][:3])}{labs}{posting}")
        if fit.get("skill_lean"):
            st.caption(f"Your skills lean: {fit['skill_lean']}")


def render_plan(plan: dict[str, Any], key: str) -> None:
    st.markdown(f"**{plan.get('program_name')}** · {str(plan.get('completion_option') or '').replace('_', ' ')} option"
                f" · {'✅ completes all requirements' if plan.get('feasible') else '⚠ does not complete everything'}")
    semesters = plan.get("semesters") or []
    columns = st.columns(max(len(semesters), 1))
    for column, sem in zip(columns, semesters):
        with column, st.container(border=True):
            st.markdown(f"**Semester {sem['semester']}** · {sem['term']}")
            limit = sem["max_allowed"] or 1
            parts = [("courses", sem["course_credits"]), (sem.get("project_kind") or "project", sem["project_credits"]),
                     ("TA", sem["ta_credits"])]
            st.progress(min(sem["load_total"] / limit, 1.0),
                        text=f"{sem['load_total']}/{limit} credits" + (" · overload" if sem.get("overload") else ""))
            st.caption(" + ".join(f"{n} cr {name}" for name, n in parts if n))
            for course in sem["courses"]:
                term_flag = "" if course.get("term_confirmed") else " ❔"
                st.markdown(f"- **{course['course_code']}** {course['course_name']} ({course['credits']}){term_flag}",
                            help="; ".join(course.get("reasons") or []) or None)
            if sem["project_credits"]:
                st.markdown(f"- {sem.get('project_kind') or 'Project'} ({sem['project_credits']})")
            if sem["ta_credits"]:
                st.markdown(f"- TA duty ({sem['ta_credits']})")
    for risk in plan.get("risks") or []:
        st.warning(risk)
    for note in plan.get("notes") or []:
        st.caption(note)
    st.caption("❔ = term offering not confirmed (upload the timetable on the Profile page).")
