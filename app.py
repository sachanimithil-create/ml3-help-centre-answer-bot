"""Streamlit entry point for the Help Centre Answer Bot."""
from __future__ import annotations

import os

import streamlit as st

from answerbot.config import Config
from answerbot.embeddings import get_embeddings
from answerbot.llm import MissingAPIKeyError
from answerbot.rag_chain import RAGChain
from answerbot.retriever import Retriever
from answerbot.vector_store import VectorStoreManager
from components.analytics import render_analytics
from components.chat_interface import render_chat
from components.document_manager import render_document_manager
from components.sidebar import render_sidebar


st.set_page_config(
    page_title="Help Centre Answer Bot",
    page_icon="H",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings(model_name: str):
    return get_embeddings(model_name)


@st.cache_resource
def load_manager(index_dir: str, registry_path: str, embedding_model: str):
    embeddings = load_embeddings(embedding_model)
    return VectorStoreManager(index_dir, registry_path, embeddings)


cfg = Config.from_env()
st.session_state.setdefault("groq_key", cfg.api_key)
st.session_state.setdefault("groq_model", cfg.model)
st.session_state.setdefault("temperature", cfg.temperature)
st.session_state.setdefault("max_tokens", cfg.max_tokens)

nav = render_sidebar(cfg.available_models)
page = nav["page"]

try:
    manager = load_manager(cfg.index_dir, cfg.registry_path, cfg.embedding_model)
except Exception as exc:
    st.error(f"Could not load the embedding model or vector database: {exc}")
    st.stop()

registry = manager.load_registry()
document_count = len(registry["documents"])
store = manager.load()

st.title("Help Centre Answer Bot")

if page == "Chat":
    if not st.session_state.groq_key:
        st.warning("Set GROQ_API_KEY in the project .env file, then restart Streamlit.")
    elif store is None:
        st.info("Upload documents to build the knowledge base.")
    else:
        try:
            retriever = Retriever(store, cfg.top_k)
            rag_chain = RAGChain(
                retriever,
                st.session_state.groq_key,
                st.session_state.groq_model,
                st.session_state.temperature,
                st.session_state.max_tokens,
            )
            render_chat(rag_chain, document_count)
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(str(exc))
    if store is None:
        render_chat(None, document_count)

elif page == "Documents":
    render_document_manager(cfg, manager)

elif page == "Knowledge Base":
    st.subheader("Knowledge base")
    registry = manager.load_registry()
    documents = registry["documents"]
    if not documents:
        st.info("No indexed documents.")
    else:
        for document_id, info in documents.items():
            cols = st.columns([4, 2, 2])
            cols[0].write(info["filename"])
            cols[1].write(f"{info['chunks']} chunks")
            cols[2].write(document_id)

elif page == "Analytics":
    render_analytics()

elif page == "Model Settings":
    st.subheader("Model configuration")
    st.caption("Credentials remain in environment variables and are never displayed.")
    key_status = "Configured" if st.session_state.groq_key else "Missing"
    st.text_input("Groq API key status", value=key_status, disabled=True)

    model_options = list(dict.fromkeys(cfg.available_models + (st.session_state.groq_model,)))
    model = st.selectbox(
        "Groq model",
        model_options,
        index=model_options.index(st.session_state.groq_model)
        if st.session_state.groq_model in model_options else 0,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, float(st.session_state.temperature), 0.05)
    max_tokens = st.slider("Maximum output tokens", 100, 2000, int(st.session_state.max_tokens), 100)
    if st.button("Save model settings", type="primary"):
        st.session_state.groq_model = model
        st.session_state.temperature = temperature
        st.session_state.max_tokens = max_tokens
        st.success("Model settings updated for this session.")
