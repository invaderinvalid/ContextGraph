"""
Main Streamlit application.
"""
import streamlit as st

from ui.state import init_session_state
from ui.components.sidebar import render_sidebar
from ui.components.chat import render_chat
from ui.components.graph_viz import render_graph_viz


def main() -> None:
    st.set_page_config(
        page_title="LexMitra — AI Legislative Analyzer",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    render_sidebar()

    # Main area: two tabs
    tab_chat, tab_graph = st.tabs(["💬 Ask a Question", "🕸️ Document Graph"])

    with tab_chat:
        render_chat()

    with tab_graph:
        render_graph_viz()
