import streamlit as st


def render_sidebar(configured_models: tuple[str, ...]) -> dict:
    with st.sidebar:
        st.title("Help Centre AI")
        page = st.radio(
            "Navigation",
            ["Chat", "Documents", "Knowledge Base", "Analytics", "Model Settings"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Status")
        key_ready = bool(st.session_state.get("groq_key"))
        st.success("Groq key configured" if key_ready else "Groq key missing")
        st.caption("All answers are grounded in uploaded documents.")
    return {"page": page}
