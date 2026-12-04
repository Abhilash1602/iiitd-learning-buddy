"""Streamlit UI for the IIIT-Delhi M.Tech pathway advisor (talks to the FastAPI backend)."""

import json
import os
import re
import uuid

import requests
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

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_S = int(os.getenv("UI_REQUEST_TIMEOUT_S", "600"))
MAX_TRANSCRIPT_FILES = 5
MAX_REGULATION_FILES = 3
CAREER_GOALS = ["Placement", "Research", "Balanced"]
FALLBACK_TRACKS = [
    {"scope": "CSE_GEN", "name": "M.Tech CSE (General)"},
    {"scope": "CSE_AI", "name": "M.Tech CSE (AI Specialization)"},
]
EXAMPLE_QUESTIONS = {
    "CSE_GEN": [
        "What are the core course requirements for M.Tech CSE General?",
        "Plan my next semester based on my transcript.",
        "Should I choose the thesis, scholarly paper or coursework-only option?",
        "Which companies that hire from IIITD match my resume?",
    ],
    "CSE_AI": [
        "What do I need to graduate with the AI specialization?",
        "Plan my next semester based on my transcript.",
        "Thesis or capstone: which suits an industry job better?",
        "Compare my progress under General and AI.",
    ],
}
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

st.set_page_config(page_title="IIITD M.Tech Pathway Advisor", page_icon="🎓", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_backend_info() -> dict:
    info = {"meta": {}, "health": {}, "error": ""}
    try:
        info["meta"] = requests.get(f"{BACKEND_URL}/meta", timeout=5).json()
        info["health"] = requests.get(f"{BACKEND_URL}/health", timeout=10).json()
    except requests.exceptions.RequestException as error:
        info["error"] = str(error)
    return info


def new_session() -> None:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.sent_files = set()
    st.session_state.history_loaded = True
    st.query_params["session_id"] = st.session_state.session_id


def load_history(session_id: str) -> list[dict]:
    """Rebuild the conversation from the backend's session store."""
    try:
        response = requests.get(f"{BACKEND_URL}/chat/session/{session_id}/history", timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return []
    messages = []
    for turn in response.json().get("turns", []):
        metadata = turn.get("metadata") or {}
        messages.append({"role": "user", "content": turn.get("user_message", "")})
        messages.append({
            "role": "assistant",
            "content": turn.get("assistant_message", ""),
            "advisor_facts": metadata.get("advisor_facts") or {},
            "citations": metadata.get("citations") or [],
        })
    return messages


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


# --------------------------------------------------------------------------- #
# Streaming call
# --------------------------------------------------------------------------- #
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


def reveal(text: str):
    """Show the verified answer progressively (it is checked before it is sent)."""
    for word in re.split(r"(\s+)", text):
        yield word


def ask_backend(question: str, data: dict, files: list) -> dict | None:
    with st.status("Thinking…", expanded=True) as status:
        try:
            with requests.post(f"{BACKEND_URL}/chat/stream", data=data, files=files, stream=True,
                               timeout=REQUEST_TIMEOUT_S) as response:
                response.raise_for_status()
                for event, payload in iter_sse(response):
                    if event == "progress":
                        status.update(label=f"{payload['label']}…")
                        status.write(f"✓ {payload['label']}  ·  {payload['elapsed_s']}s")
                    elif event == "answer":
                        status.update(label=f"Answered in {payload.get('elapsed_s', 0):.0f}s",
                                      state="complete", expanded=False)
                        return payload
                    elif event == "error":
                        status.update(label="The advisor failed", state="error")
                        st.error(payload.get("message", "Unknown error"))
                        return None
        except requests.exceptions.RequestException as error:
            status.update(label="Backend unreachable", state="error")
            st.error(f"Could not reach the advisor backend at {BACKEND_URL}: {error}")
            return None
    return None


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
query_session_id = str(st.query_params.get("session_id", "") or "").strip()
if "session_id" not in st.session_state:
    st.session_state.session_id = query_session_id or str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.sent_files = set()
    st.session_state.history_loaded = False
if query_session_id != st.session_state.session_id:
    st.query_params["session_id"] = st.session_state.session_id
if not st.session_state.history_loaded:
    st.session_state.messages = load_history(st.session_state.session_id)
    st.session_state.history_loaded = True

backend = fetch_backend_info()
tracks = (backend["meta"] or {}).get("specializations") or FALLBACK_TRACKS
track_names = {t["scope"]: t["name"] for t in tracks}
default_scope = (backend["meta"] or {}).get("default_program_scope", "CSE_GEN")

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("🎓 Your programme")
    scopes = list(track_names)
    track = st.selectbox(
        "Track",
        scopes,
        index=scopes.index(st.session_state.get("track", default_scope)) if st.session_state.get(
            "track", default_scope) in scopes else 0,
        format_func=lambda scope: track_names.get(scope, scope),
    )
    st.session_state.track = track
    career_goal = st.radio("Career goal", CAREER_GOALS, horizontal=True,
                           index=CAREER_GOALS.index(st.session_state.get("career_goal", "Placement")))
    st.session_state.career_goal = career_goal

    st.subheader("Your documents")
    st.caption("Uploaded once per chat, kept only in this session, never added to IIITD data.")
    resume_file = st.file_uploader("Resume", type=["pdf", "docx", "txt"], key="resume_uploader")
    transcript_files = st.file_uploader("Transcript(s)", type=["pdf", "txt"], key="transcript_uploader",
                                        accept_multiple_files=True) or []
    regulation_files = st.file_uploader("Extra regulation PDFs (optional)", type=["pdf"],
                                        key="regulation_uploader", accept_multiple_files=True) or []

    col_new, col_delete = st.columns(2)
    if col_new.button("New chat", width="stretch"):
        new_session()
        st.rerun()
    if col_delete.button("Delete my data", width="stretch", type="secondary"):
        try:
            requests.delete(f"{BACKEND_URL}/chat/session/{st.session_state.session_id}", timeout=10)
            st.toast("Your conversation and uploads were deleted from the server.")
        except requests.exceptions.RequestException as error:
            st.toast(f"Could not delete: {error}")
        new_session()
        st.rerun()

    st.divider()
    health = backend["health"] or {}
    if backend["error"]:
        st.error(f"Backend offline ({BACKEND_URL})")
    else:
        model = (health.get("llm") or {}).get("synthesizer") or {}
        pack = health.get("knowledge_pack") or {}
        st.caption(f"Model: `{model.get('model') or '?'}` via {model.get('provider') or '?'}")
        st.caption(f"Knowledge pack v{pack.get('version') or '?'} · k-anonymity ≥ {pack.get('k_anonymity') or '?'}"
                   f" · graph {'on' if health.get('neo4j_available') else 'off'}")

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.title("IIIT-Delhi M.Tech Pathway Advisor")
st.caption(f"Advising for **{track_names.get(track, track)}** · grounded in IIITD regulations, the course "
           "directory and anonymised placement statistics.")

pending_question = st.session_state.pop("pending_question", None)

if not st.session_state.messages and not pending_question:
    with st.container(border=True):
        st.markdown(
            "**How to start**\n\n"
            "1. Pick your track and career goal in the sidebar.\n"
            "2. Optionally upload your transcript (PDF from ERP) and resume for personalised advice.\n"
            "3. Ask a question, or try one of these:"
        )
        examples = EXAMPLE_QUESTIONS.get(track, EXAMPLE_QUESTIONS["CSE_GEN"])
        columns = st.columns(2)
        for index, example in enumerate(examples):
            if columns[index % 2].button(example, key=f"example_{index}", width="stretch"):
                st.session_state.pending_question = example
                st.rerun()

for index, message in enumerate(st.session_state.messages):
    render_message(message, index)

user_input = st.chat_input("Ask about courses, requirements, thesis vs capstone, placements or projects…")
question = user_input or pending_question

if question:
    if len(transcript_files) > MAX_TRANSCRIPT_FILES or len(regulation_files) > MAX_REGULATION_FILES:
        st.error(f"Upload at most {MAX_TRANSCRIPT_FILES} transcripts and {MAX_REGULATION_FILES} regulation PDFs.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1], len(st.session_state.messages) - 1)

    files, new_fingerprints = [], set()

    def attach(field: str, uploaded) -> None:
        fingerprint = f"{field}:{uploaded.name}:{uploaded.size}"
        if fingerprint in st.session_state.sent_files:
            return  # the backend already has it for this session
        files.append((field, (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")))
        new_fingerprints.add(fingerprint)

    if resume_file is not None:
        attach("resume_file", resume_file)
    for uploaded in transcript_files:
        attach("transcript_files", uploaded)
    for uploaded in regulation_files:
        attach("regulation_files", uploaded)

    data = {"message": question, "session_id": st.session_state.session_id,
            "career_preference": career_goal, "specialization": track}

    with st.chat_message("assistant"):
        result = ask_backend(question, data, files)
        if result:
            st.session_state.sent_files |= new_fingerprints
            st.write_stream(reveal(result.get("answer", "")))
            message = {
                "role": "assistant",
                "content": result.get("answer", ""),
                "pathway_graph": result.get("pathway_graph"),
                "advisor_facts": result.get("advisor_facts") or {},
                "citations": result.get("citations") or [],
                "verification": result.get("verification") or {},
            }
            index = len(st.session_state.messages)
            render_panels(message["advisor_facts"], message["citations"], message["verification"], key=f"live{index}")
            render_pathway_graph(message["pathway_graph"], graph_key=f"pathway_graph_live_{index}")
            st.session_state.messages.append(message)
