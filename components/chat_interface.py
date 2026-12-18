from pathlib import Path

import streamlit as st

from answerbot.chat_history import add_message, clear_history
from answerbot.evaluation import evaluate


SUGGESTIONS = [
    "Summarize the uploaded documents",
    "What are the main policies?",
    "What steps should I follow?",
]


def render_chat(rag_chain, document_count: int) -> None:
    st.subheader("Chat")
    st.caption("Ask questions about your uploaded PDF, TXT, and DOCX documents.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "evaluation_history" not in st.session_state:
        st.session_state.evaluation_history = []

    top = st.columns([1, 5])
    with top[0]:
        if st.button("Clear chat", use_container_width=True):
            clear_history(st.session_state.chat_history)
            st.session_state.evaluation_history = []
            st.rerun()

    if not document_count:
        st.info("Upload at least one document before starting a chat.")

    for suggestion in SUGGESTIONS:
        if st.button(suggestion, key=f"suggestion-{suggestion}", use_container_width=False):
            st.session_state.pending_question = suggestion

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for source in message.get("sources", []):
                page = f", page {source['page']}" if source.get("page") is not None else ""
                st.caption(f"Source: {source['filename']}{page}")

    pending = st.session_state.pop("pending_question", None)
    question = st.chat_input("Ask a question") or pending
    if question:
        if rag_chain is None:
            st.info("Upload at least one document before asking a question.")
            st.stop()
        add_message(st.session_state.chat_history, "user", question)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating an answer..."):
                try:
                    result = rag_chain.invoke(question)
                except Exception as exc:
                    st.error(str(exc))
                    add_message(st.session_state.chat_history, "assistant", f"Could not generate an answer: {exc}")
                    st.stop()
            st.markdown(result.answer)
            for source in result.sources:
                page = f", page {source['page']}" if source.get("page") is not None else ""
                with st.expander(f"{source['filename']}{page}"):
                    st.write(source["text"])
            metrics = evaluate(question, result.answer, result.retrieved_chunks)
            st.session_state.evaluation_history.append({
                "question": question,
                "answer": result.answer,
                **metrics,
            })
        add_message(
            st.session_state.chat_history,
            "assistant",
            result.answer,
            result.sources,
        )
