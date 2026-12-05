"""Streamlit UI for the IIIT-Delhi M.Tech pathway advisor (talks to the FastAPI backend).

Pages: Profile (documents and corrections), Chat, Trajectory (interview + decision tree),
Courses (plan to the 4th semester). Run with: streamlit run app/main.py
"""

import sys
from pathlib import Path

# `streamlit run app/main.py` puts app/ on sys.path; the pages import the `app` package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui import chat_page, common, courses_page, profile_page, trajectory_page  # noqa: E402

st.set_page_config(page_title="IIITD M.Tech Pathway Advisor", page_icon="🎓", layout="wide")
common.init_state()

pages = {
    "chat": st.Page(chat_page.page, title="Chat", icon="💬", url_path="chat", default=True),
    "profile": st.Page(profile_page.page, title="Profile", icon="🪪", url_path="profile"),
    "trajectory": st.Page(trajectory_page.page, title="Trajectory", icon="🌳", url_path="trajectory"),
    "courses": st.Page(courses_page.page, title="Semester plan", icon="🗓️", url_path="plan"),
}
st.session_state.pages = pages
navigation = st.navigation(list(pages.values()), position="sidebar")
common.sidebar()
navigation.run()
