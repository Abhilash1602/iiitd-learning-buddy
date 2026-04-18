# Frontend

import uuid

import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"
MAX_TRANSCRIPT_FILES = 5
MAX_REGULATION_FILES = 3

st.set_page_config(
    page_title="IIIT-Delhi AI Pathway Advisor",
    layout="wide",
)

st.title("IIIT-Delhi AI Specialization Pathway Advisor")
st.caption(
    "Chat-based academic planning assistant for M.Tech students in AI Specialization"
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I am your AI Specialization Pathway Advisor.\n\n"
                "I can help you with course planning, thesis vs capstone decisions, "
                "placement-oriented preparation, research pathways and profile-based guidance.\n\n"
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

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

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

                st.session_state.messages.append(
                    {"role": "assistant", "content": bot_response}
                )
                status.update(
                    label="Response ready",
                    state="complete",
                    expanded=False,
                )

            st.markdown(bot_response)

    except requests.exceptions.RequestException as e:
        bot_response = f"Backend connection error: {e}"
        st.session_state.messages.append(
            {"role": "assistant", "content": bot_response}
        )
        with st.chat_message("assistant"):
            st.markdown(bot_response)
