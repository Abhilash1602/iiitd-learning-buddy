import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="IIIT-Delhi AI Pathway Advisor",
    layout="wide"
)

st.title("IIIT-Delhi AI Specialization Pathway Advisor")
st.caption("Chat-based academic planning assistant for M.Tech students in AI Specialization")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I’m your AI Specialization Pathway Advisor.\n\n"
                "I can help you with course planning, thesis vs capstone decisions, "
                "placement-oriented preparation, research pathways and profile-based guidance.\n\n"
                "Upload your resume/transcript and chat with me to get started."
            ),
        }
    ]

if "career_goal" not in st.session_state:
    st.session_state.career_goal = "Placement"

with st.sidebar:
    st.header("Student Profile")

    student_id = st.text_input("Student Roll Number", value="")

    st.markdown("**Specialization:** AI Specialization")

    st.session_state.career_goal = st.radio(
        "Career Goal",
        ["Placement", "Research", "PhD"],
        index=["Placement", "Research", "PhD"].index(st.session_state.career_goal)
    )

    st.markdown("---")
    st.subheader("Upload Documents")

    resume_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx"],
        key="resume_uploader"
    )

    transcript_file = st.file_uploader(
        "Upload Transcript",
        type=["pdf"],
        key="transcript_uploader"
    )

    regulation_file = st.file_uploader(
        "Upload Regulations PDF(Optional)",
        type=["pdf"],
        key="regulation_uploader"
    )

    if resume_file is not None:
        st.success(f"Resume: {resume_file.name}")

    if transcript_file is not None:
        st.success(f"Transcript: {transcript_file.name}")

    if regulation_file is not None:
        st.success(f"Regulations: {regulation_file.name}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

with st.expander("Current Profile Inputs", expanded=False):
    st.write("Specialization: AI Specialization")
    st.write(f"Career Goal: {st.session_state.career_goal}")
    st.write(f"Student ID: {student_id if student_id else 'Not provided'}")

    if resume_file is not None:
        st.write(f"Resume Uploaded: {resume_file.name}")
        st.write(f"Resume Size: {resume_file.size / 1024:.2f} KB")
    else:
        st.write("Resume Uploaded: No")

    if transcript_file is not None:
        st.write(f"Transcript Uploaded: {transcript_file.name}")
        st.write(f"Transcript Size: {transcript_file.size / 1024:.2f} KB")
    else:
        st.write("Transcript Uploaded: No")

    if regulation_file is not None:
        st.write(f"Regulations Uploaded: {regulation_file.name}")
        st.write(f"Regulations Size: {regulation_file.size / 1024:.2f} KB")
    else:
        st.write("Regulations Uploaded: No")

user_input = st.chat_input("Ask about AI specialization planning, thesis/capstone, placement, or research...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        data = {
            "message": user_input,
            "student_id": student_id,
            "career_goal": st.session_state.career_goal,
            "specialization": "AI Specialization"
        }

        files = {}

        if resume_file is not None:
            files["resume_file"] = (
                resume_file.name,
                resume_file.getvalue(),
                resume_file.type or "application/octet-stream"
            )

        if transcript_file is not None:
            files["transcript_file"] = (
                transcript_file.name,
                transcript_file.getvalue(),
                transcript_file.type or "application/octet-stream"
            )

        if regulation_file is not None:
            files["regulation_file"] = (
                regulation_file.name,
                regulation_file.getvalue(),
                regulation_file.type or "application/octet-stream"
            )

        response = requests.post(
            f"{BACKEND_URL}/chat/query",
            data=data,
            files=files,
            timeout=300
        )
        response.raise_for_status()

        response_data = response.json()
        bot_response = response_data["answer"]

    except requests.exceptions.RequestException as e:
        bot_response = f"Backend connection error: {e}"

    st.session_state.messages.append({"role": "assistant", "content": bot_response})

    with st.chat_message("assistant"):
        st.markdown(bot_response)