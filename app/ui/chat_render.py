"""Chat message rendering (answer text, result panels, pathway graph). Moved from the v2 app/main.py."""

from __future__ import annotations

import json
import re

import streamlit as st

try:
    import streamlit_agraph as streamlit_agraph_module
    from streamlit_agraph import Config, Edge, Node, agraph
except ImportError:
    streamlit_agraph_module = None
    Config = None
    Edge = None
    Node = None
    agraph = None

PATHWAY_COLOR_MAP = {
    "milestone": "#1f2937",
    "program_track": "#2563eb",
    "core_course": "#059669",
    "elective": "#7c3aed",
    "project": "#ea580c",
    "capstone": "#dc2626",
    "thesis": "#b91c1c",
    "career_goal": "#0f766e",
    "research_goal": "#9333ea",
}


def render_uploaded_file_details(label: str, uploaded_files: list) -> None:
    if uploaded_files:
        st.write(f"{label} Uploaded: {len(uploaded_files)} file(s)")
        for uploaded_file in uploaded_files:
            st.write(f"- {uploaded_file.name} ({uploaded_file.size / 1024:.2f} KB)")
    else:
        st.write(f"{label} Uploaded: No")


def _split_inline_recommendation_items(items_text: str) -> list[str]:
    normalized = str(items_text or "").strip().rstrip(".")
    if not normalized:
        return []

    normalized = re.sub(r"\s*,\s*and\s+", ", ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+and\s+", ", ", normalized, flags=re.IGNORECASE)
    parts = [part.strip(" -") for part in normalized.split(",")]

    deduped: list[str] = []
    for part in parts:
        if part and part not in deduped:
            deduped.append(part)
    return deduped


def _format_assistant_message_content(content: str) -> str:
    raw_content = str(content or "").strip()
    if not raw_content:
        return ""

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", raw_content)
        if paragraph.strip()
    ]
    formatted_paragraphs: list[str] = []

    for paragraph in paragraphs:
        lowered = paragraph.lower()

        course_match = re.match(
            r"^(.*?\b(?:courses|subjects)\b.*?\bare)\s+(.+?)\.?$",
            paragraph,
            flags=re.IGNORECASE,
        )
        if course_match:
            items = _split_inline_recommendation_items(course_match.group(2))
            if len(items) >= 2:
                if "monsoon" in lowered:
                    heading = "Recommended Monsoon subjects:"
                elif "winter" in lowered:
                    heading = "Recommended Winter subjects:"
                else:
                    heading = "Recommended subjects:"

                formatted_paragraphs.append(
                    heading + "\n" + "\n".join(f"- {item}" for item in items)
                )
                continue

        if lowered.startswith("priority next steps:"):
            steps_text = paragraph.split(":", 1)[1].strip() if ":" in paragraph else ""
            step_items = [
                step.strip(" -.")
                for step in steps_text.split(";")
                if step.strip(" -.")
            ]
            if len(step_items) >= 2:
                formatted_paragraphs.append(
                    "Priority next steps:\n"
                    + "\n".join(f"- {step}" for step in step_items)
                )
                continue

        formatted_paragraphs.append(paragraph)

    return "\n\n".join(formatted_paragraphs)


def _shorten_pathway_node_label(node: dict) -> str:
    label = str(node.get("label") or node.get("id") or "").strip()
    group = str(node.get("group") or "").strip().lower()
    meta = node.get("meta", {}) if isinstance(node.get("meta", {}), dict) else {}

    if group in {"core_course", "elective"}:
        course_code = str(meta.get("course_code") or "").strip().upper()
        if course_code:
            return course_code
        if ":" in label:
            return label.split(":", 1)[0].strip()

    if group == "program_track":
        if "ai" in label.lower():
            return "AI Spec"
        if "general" in label.lower():
            return "CSE Gen"

    if group == "career_goal":
        return "Placement"

    if group == "research_goal":
        return "Research"

    if group in {"project", "capstone", "thesis"}:
        subtitle = str(node.get("subtitle") or "").strip()
        if subtitle:
            return subtitle
        return "Project"

    if group == "milestone":
        lower = label.lower()
        if "start" in lower:
            return "Start"
        if "monsoon" in lower:
            return "Monsoon"
        if "winter" in lower:
            return "Winter"

    if len(label) > 18:
        return label[:15].rstrip() + "..."
    return label


def _render_selected_pathway_node_details(selected_node: dict) -> None:
    if not isinstance(selected_node, dict):
        return

    meta = selected_node.get("meta", {}) if isinstance(selected_node.get("meta", {}), dict) else {}
    label = str(selected_node.get("label") or selected_node.get("id") or "").strip()
    group = str(selected_node.get("group") or "").replace("_", " ").strip().title()
    subtitle = str(selected_node.get("subtitle") or "").strip()
    term = str(selected_node.get("term") or "").strip()

    with st.container():
        st.caption(f"Selected node: {label}" + (f" ({group.lower()})" if group else ""))
        if subtitle:
            st.write(subtitle)
        if term:
            st.write(f"Term: {term.title()}")

        course_code = str(meta.get("course_code") or "").strip().upper()
        course_name = str(meta.get("course_name") or "").strip()
        credits = meta.get("credits")
        prerequisite_course_codes = meta.get("prerequisite_course_codes", [])
        required_course_codes = meta.get("required_course_codes", [])
        supported_companies = meta.get("supported_companies", [])

        if course_code:
            st.write(f"Course Code: {course_code}")
        if course_name and course_name != label:
            st.write(f"Course Name: {course_name}")
        if credits not in (None, "", "N/A"):
            st.write(f"Credits: {credits}")
        if isinstance(prerequisite_course_codes, list) and prerequisite_course_codes:
            st.write("Prerequisites: " + ", ".join(str(code) for code in prerequisite_course_codes))
        if isinstance(required_course_codes, list) and required_course_codes:
            st.write("Required Courses: " + ", ".join(str(code) for code in required_course_codes))
        if isinstance(supported_companies, list) and supported_companies:
            st.write("Placement Relevance: " + ", ".join(str(item) for item in supported_companies[:4]))


def _estimate_pathway_canvas_size(node_count: int) -> tuple[int, int]:
    safe_node_count = max(1, int(node_count))
    width = 1240
    height = min(1280, max(760, 260 + safe_node_count * 95))
    return width, height


def _agraph_with_unique_key(
    graph_nodes: list,
    graph_edges: list,
    config: Config,
    graph_key: str,
):
    component = getattr(streamlit_agraph_module, "_agraph", None)
    if component is None:
        return agraph(graph_nodes, graph_edges, config)

    data_json = json.dumps(
        {
            "nodes": [node.to_dict() for node in graph_nodes],
            "edges": [edge.to_dict() for edge in graph_edges],
        }
    )
    config_json = json.dumps(config.__dict__)
    return component(data=data_json, config=config_json, key=graph_key)


def render_pathway_graph(pathway_graph: dict | None, graph_key: str) -> None:
    if not isinstance(pathway_graph, dict):
        return

    nodes_payload = pathway_graph.get("nodes", [])
    edges_payload = pathway_graph.get("edges", [])
    if not isinstance(nodes_payload, list) or not isinstance(edges_payload, list):
        return

    if not nodes_payload or not edges_payload:
        return

    title = str(pathway_graph.get("title") or "Career & Academic Pathway").strip()
    summary = str(pathway_graph.get("summary") or "").strip()

    st.markdown(f"#### {title}")
    if summary:
        st.caption(summary)

    if not all([Node, Edge, Config, agraph]):
        st.info(
            "Install `streamlit-agraph` in this environment to render the interactive pathway graph inline."
        )
        with st.expander("Show raw pathway graph JSON", expanded=False):
            st.json(pathway_graph)
        return

    try:
        graph_nodes = []
        node_lookup = {}
        for node in nodes_payload:
            if not isinstance(node, dict):
                continue

            node_id = str(node.get("id") or "").strip()
            label = str(node.get("label") or node_id).strip()
            group = str(node.get("group") or "milestone").strip()
            subtitle = str(node.get("subtitle") or "").strip()
            term = str(node.get("term") or "").strip()
            if not node_id or not label:
                continue

            title_parts = [label]
            if subtitle:
                title_parts.append(subtitle)
            if term:
                title_parts.append(f"Term: {term.title()}")
            short_label = _shorten_pathway_node_label(node)

            graph_nodes.append(
                Node(
                    id=node_id,
                    label=short_label,
                    size=30 if group == "milestone" else 26,
                    color=PATHWAY_COLOR_MAP.get(group, "#6b7280"),
                    title="\n".join(title_parts),
                    font={"size": 11, "vadjust": 18},
                    physics=False,
                )
            )
            node_lookup[node_id] = node

        graph_edges = []
        for edge in edges_payload:
            if not isinstance(edge, dict):
                continue

            source = str(edge.get("from") or "").strip()
            target = str(edge.get("to") or "").strip()
            label = str(edge.get("label") or "").strip()
            if not source or not target:
                continue

            graph_edges.append(
                Edge(
                    source=source,
                    target=target,
                    label=None,
                    title=label or None,
                )
            )

        if not graph_nodes or not graph_edges:
            with st.expander("Show raw pathway graph JSON", expanded=False):
                st.json(pathway_graph)
            return

        graph_width, graph_height = _estimate_pathway_canvas_size(len(graph_nodes))
        config = Config(
            width=graph_width,
            height=graph_height,
            directed=True,
            physics=False,
            hierarchical=True,
            nodeSpacing=260,
            levelSeparation=220,
            treeSpacing=280,
            direction="UD",
            sortMethod="directed",
            shakeTowards="roots",
            fit=True,
            stabilization=True,
            interaction={
                "dragNodes": False,
                "dragView": False,
                "zoomView": False,
                "hover": True,
                "selectConnectedEdges": False,
            },
            nodes={
                "font": {"size": 11},
                "margin": 10,
                "shadow": False,
            },
            edges={
                "smooth": False,
                "color": {"inherit": False, "color": "#9aa4b2"},
                "width": 1.2,
            },
        )
        config.layout["randomSeed"] = 42

        selected_node_id = _agraph_with_unique_key(
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
            config=config,
            graph_key=graph_key,
        )

        if selected_node_id and selected_node_id in node_lookup:
            selected_node = node_lookup[selected_node_id]
            _render_selected_pathway_node_details(selected_node)
    except Exception as exc:
        st.warning(f"Could not render the pathway graph interactively: {exc}")
        with st.expander("Show raw pathway graph JSON", expanded=False):
            st.json(pathway_graph)


# --------------------------------------------------------------------------- #
# Result panels
# --------------------------------------------------------------------------- #
def _ratio(text: str) -> tuple[float, float]:
    match = re.match(r"\s*([\d.]+)\s*/\s*([\d.]+)", str(text or ""))
    return (float(match.group(1)), float(match.group(2))) if match else (0.0, 0.0)


def render_degree_progress(audit: dict) -> None:
    earned, required = _ratio(audit.get("coursework_credits"))
    st.markdown(f"**{audit.get('completion_option', 'Degree')}** · coursework {earned:g}/{required:g} credits")
    if required:
        st.progress(min(earned / required, 1.0))
    for bucket in audit.get("buckets", []):
        got, need = _ratio(bucket.get("credits"))
        icon = "✅" if bucket.get("satisfied") else "⬜"
        detail = ", ".join(bucket.get("counted") or []) or ", ".join(bucket.get("options") or [])
        label = "done with" if bucket.get("satisfied") else "options"
        st.markdown(f"{icon} {bucket.get('bucket')} — {got:g}/{need:g} credits"
                    + (f" <span style='color:#6b7280'>({label}: {detail})</span>" if detail else ""),
                    unsafe_allow_html=True)
    for warning in audit.get("warnings", []):
        st.warning(warning)
    if audit.get("source"):
        st.caption(f"Rules: {audit['source']}")


def render_company_cards(matches: list[dict]) -> None:
    columns = st.columns(min(3, len(matches)) or 1)
    for index, match in enumerate(matches[:6]):
        with columns[index % len(columns)], st.container(border=True):
            st.markdown(f"**{match.get('company')}**")
            st.caption(match.get("role") or "")
            st.progress(min(float(match.get("score") or 0), 1.0), text=f"fit {float(match.get('score') or 0):.2f}")
            if match.get("matched_skills"):
                st.markdown("✔ " + ", ".join(match["matched_skills"]))
            if match.get("missing_skills"):
                st.markdown("✚ to learn: " + ", ".join(match["missing_skills"]))
            if match.get("blockers"):
                st.error("; ".join(match["blockers"]))
            if match.get("past_iiitd_offers"):
                st.caption(f"Past IIITD offers: {match['past_iiitd_offers']}")


def render_panels(facts: dict, citations: list, verification: dict, key: str) -> None:
    facts = facts or {}
    tabs = []
    if facts.get("degree_audit"):
        tabs.append("Degree progress")
    if facts.get("recommended_courses"):
        tabs.append("Next courses")
    if facts.get("company_matches"):
        tabs.append("Company fit")
    if facts.get("project_matches"):
        tabs.append("Projects")
    if citations:
        tabs.append("Sources")
    if not tabs:
        return
    for name, tab in zip(tabs, st.tabs(tabs)):
        with tab:
            if name == "Degree progress":
                render_degree_progress(facts["degree_audit"])
            elif name == "Next courses":
                st.dataframe(
                    [
                        {
                            "Course": f"{c['code']} {c['name']}",
                            "Credits": c.get("credits"),
                            "Terms": ", ".join(c.get("terms") or []) or "—",
                            "Eligibility": str(c.get("eligibility", "")).replace("_", " "),
                            "Why": "; ".join(c.get("why") or []),
                        }
                        for c in facts["recommended_courses"]
                    ],
                    hide_index=True,
                    width="stretch",
                    key=f"courses_{key}",
                )
            elif name == "Company fit":
                render_company_cards(facts["company_matches"])
                if facts.get("common_skill_gaps"):
                    st.caption("Most common gaps: " + ", ".join(map(str, facts["common_skill_gaps"][:6])))
            elif name == "Projects":
                for project in facts["project_matches"]:
                    st.markdown(f"**{project['title']}** · {project.get('type') or 'project'}"
                                f" · {project.get('professor') or ''}")
                    if project.get("missing_courses"):
                        st.caption("Missing prerequisite courses: " + ", ".join(project["missing_courses"]))
            elif name == "Sources":
                for citation in citations:
                    with st.expander(f"{citation.get('source')} — {citation.get('section') or 'excerpt'}"):
                        st.write(citation.get("excerpt", ""))
    if verification:
        checked = verification.get("checked_course_codes") or []
        if verification.get("passed", True):
            if checked:
                st.caption(f"✔ {len(checked)} course code(s) checked against the IIITD course directory.")
        else:
            st.caption("⚠ Some details could not be verified: " + " ".join(verification.get("issues", [])))


def render_message(message: dict, index: int) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(_format_assistant_message_content(message["content"]))
            render_panels(message.get("advisor_facts"), message.get("citations"),
                          message.get("verification"), key=str(index))
            render_pathway_graph(message.get("pathway_graph"), graph_key=f"pathway_graph_{index}")
        else:
            st.markdown(message["content"])
