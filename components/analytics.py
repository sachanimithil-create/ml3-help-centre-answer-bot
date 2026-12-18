import pandas as pd
import streamlit as st


def render_analytics() -> None:
    st.subheader("Analytics")
    history = st.session_state.get("evaluation_history", [])
    if not history:
        st.info("Ask a few questions to generate evaluation metrics.")
        return
    frame = pd.DataFrame(history)
    metric_names = [
        "retrieval_relevance",
        "answer_relevance",
        "context_relevance",
        "answer_support",
    ]
    st.dataframe(frame[["question"] + metric_names], use_container_width=True)
    averages = frame[metric_names].mean(numeric_only=True)
    st.markdown("### Average scores")
    for name, value in averages.items():
        st.metric(name.replace("_", " ").title(), f"{value:.2f}")
