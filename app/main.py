# Frontend

import json
import re
import uuid

import requests
import streamlit as st

try:
    import streamlit_agraph as streamlit_agraph_module
    from streamlit_agraph import Config, Edge, Node, agraph
except Exception:
    streamlit_agraph_module = None
    Config = None
    Edge = None
    Node = None
    agraph = None

BACKEND_URL = "http://127.0.0.1:8000"
MAX_TRANSCRIPT_FILES = 5
MAX_REGULATION_FILES = 3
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

st.set_page_config(
    page_title="IIIT-Delhi AI Pathway Advisor",
    layout="wide",
)

st.title("IIIT-Delhi AI Specialization Pathway Advisor")
st.caption(
    "Chat-based academic planning assistant with interactive pathway maps for IIIT-Delhi M.Tech students"
)

query_session_id = str(st.query_params.get("session_id", "") or "").strip()

if "session_id" not in st.session_state:
    st.session_state.session_id = query_session_id or str(uuid.uuid4())

if query_session_id != st.session_state.session_id:
    st.query_params["session_id"] = st.session_state.session_id

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I am your AI Specialization Pathway Advisor.\n\n"
                "I can help you with course planning, thesis vs capstone decisions, "
                "placement-oriented preparation, research pathways and profile-based guidance.\n\n"
                "For pathway questions, I can also render an interactive visual roadmap inline.\n\n"
                "Upload your resume/transcript and chat with me to get started."
            ),
        }
    ]

if "career_preference" not in st.session_state:
    st.session_state.career_preference = "Placement"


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


with st.sidebar:
    st.header("Student Profile")

    student_roll_number = st.text_input("Student Roll Number", value="")

    st.markdown("**Specialization:** AI Specialization")

    st.session_state.career_preference = st.radio(
        "Career Preference",
        ["Placement", "Research"],
        index=["Placement", "Research"].index(st.session_state.career_preference),
    )

    st.markdown("---")
    st.subheader("Upload Documents")

    resume_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx"],
        key="resume_uploader",
    )

    transcript_files = st.file_uploader(
        "Upload Transcript",
        type=["pdf"],
        key="transcript_uploader",
        accept_multiple_files=True,
    ) or []

    regulation_files = st.file_uploader(
        "Upload Regulations PDF(Optional)",
        type=["pdf"],
        key="regulation_uploader",
        accept_multiple_files=True,
    ) or []

    if resume_file is not None:
        st.success(f"Resume: {resume_file.name}")

    if transcript_files:
        st.success(f"Transcripts selected: {len(transcript_files)}")
        for transcript_file in transcript_files:
            st.caption(transcript_file.name)

    if regulation_files:
        st.success(f"Regulations selected: {len(regulation_files)}")
        for regulation_file in regulation_files:
            st.caption(regulation_file.name)

    if len(transcript_files) > MAX_TRANSCRIPT_FILES:
        st.error(
            f"You can upload at most {MAX_TRANSCRIPT_FILES} transcript PDFs."
        )

    if len(regulation_files) > MAX_REGULATION_FILES:
        st.error(
            f"You can upload at most {MAX_REGULATION_FILES} regulation PDFs."
        )

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        rendered_content = (
            _format_assistant_message_content(message["content"])
            if message["role"] == "assistant"
            else message["content"]
        )
        st.markdown(rendered_content)
        render_pathway_graph(
            message.get("pathway_graph"),
            graph_key=f"pathway_graph_{index}",
        )

with st.expander("Current Profile Inputs", expanded=False):
    st.write("Specialization: AI Specialization")
    st.write(f"Career Preference: {st.session_state.career_preference}")
    st.write(
        f"Student Roll Number: "
        f"{student_roll_number if student_roll_number else 'Not provided'}"
    )

    if resume_file is not None:
        st.write(f"Resume Uploaded: {resume_file.name}")
        st.write(f"Resume Size: {resume_file.size / 1024:.2f} KB")
    else:
        st.write("Resume Uploaded: No")

    render_uploaded_file_details("Transcript", transcript_files)
    render_uploaded_file_details("Regulations", regulation_files)

user_input = st.chat_input(
    "Ask about AI specialization planning, thesis/capstone, placement, or research..."
)

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    if len(transcript_files) > MAX_TRANSCRIPT_FILES:
        bot_response = (
            f"You can upload at most {MAX_TRANSCRIPT_FILES} transcript PDFs. "
            "Please remove some files and try again."
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": bot_response}
        )
        with st.chat_message("assistant"):
            st.markdown(bot_response)
        st.stop()

    if len(regulation_files) > MAX_REGULATION_FILES:
        bot_response = (
            f"You can upload at most {MAX_REGULATION_FILES} regulation PDFs. "
            "Please remove some files and try again."
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": bot_response}
        )
        with st.chat_message("assistant"):
            st.markdown(bot_response)
        st.stop()

    try:
        with st.chat_message("assistant"):
            with st.status("Working on your request...", expanded=True) as status:
                status.write("Collecting your question and profile...")

                data = {
                    "message": user_input,
                    "session_id": st.session_state.session_id,
                    "student_roll_number": student_roll_number,
                    "career_preference": st.session_state.career_preference,
                    "specialization": "AI Specialization",
                }

                files = []

                if resume_file is not None:
                    status.write("Resume uploaded. Preparing it for analysis...")
                    files.append(
                        (
                            "resume_file",
                            (
                                resume_file.name,
                                resume_file.getvalue(),
                                resume_file.type or "application/octet-stream",
                            ),
                        )
                    )

                if transcript_files:
                    status.write(
                        "Transcript PDFs uploaded. Preparing academic data..."
                    )
                    for transcript_file in transcript_files:
                        files.append(
                            (
                                "transcript_files",
                                (
                                    transcript_file.name,
                                    transcript_file.getvalue(),
                                    transcript_file.type
                                    or "application/octet-stream",
                                ),
                            )
                        )

                if regulation_files:
                    status.write(
                        "Regulation PDFs uploaded. Preparing retrieval context..."
                    )
                    for regulation_file in regulation_files:
                        files.append(
                            (
                                "regulation_files",
                                (
                                    regulation_file.name,
                                    regulation_file.getvalue(),
                                    regulation_file.type
                                    or "application/octet-stream",
                                ),
                            )
                        )

                status.write("Sending request to the advisor backend...")
                response = requests.post(
                    f"{BACKEND_URL}/chat/query",
                    data=data,
                    files=files,
                    timeout=300,
                )
                response.raise_for_status()

                status.write("Generating response...")
                response_data = response.json()
                bot_response = (
                    response_data.get("answer")
                    or "I could not generate a complete answer. Please try again with more context."
                )
                pathway_graph = response_data.get("pathway_graph")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": bot_response,
                        "pathway_graph": pathway_graph,
                    }
                )
                status.update(
                    label="Response ready",
                    state="complete",
                    expanded=False,
                )

            st.markdown(_format_assistant_message_content(bot_response))
            render_pathway_graph(
                pathway_graph,
                graph_key=f"pathway_graph_live_{len(st.session_state.messages)}",
            )

    except requests.exceptions.RequestException as e:
        bot_response = f"Backend connection error: {e}"
        st.session_state.messages.append(
            {"role": "assistant", "content": bot_response}
        )
        with st.chat_message("assistant"):
            st.markdown(_format_assistant_message_content(bot_response))
