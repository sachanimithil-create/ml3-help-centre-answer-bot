from pathlib import Path
import hashlib

import streamlit as st

from answerbot.document_loader import load_document, validate_upload
from answerbot.text_splitter import split_loaded_document


def ingest_upload(uploaded_file, cfg, manager) -> tuple[bool, str]:
    validate_upload(uploaded_file.name, uploaded_file.size)
    upload_dir = Path(cfg.uploads_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / uploaded_file.name
    saved_path.write_bytes(uploaded_file.getbuffer())
    document = load_document(saved_path)
    duplicate_id = manager.is_duplicate(document.sha256)
    if duplicate_id:
        saved_path.unlink(missing_ok=True)
        return False, f"Duplicate document skipped: '{uploaded_file.name}' is already uploaded."
    chunks = split_loaded_document(document, cfg.chunk_size, cfg.chunk_overlap)
    manager.add_documents(chunks)
    manager.register_document(document, len(chunks))
    return True, f"Uploaded '{uploaded_file.name}' ({len(chunks)} chunks)."


def render_document_manager(cfg, manager) -> int:
    st.subheader("Document management")
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or DOCX",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    if uploaded:
        if st.button("Ingest selected documents", type="primary"):
            progress = st.progress(0)
            for index, upload in enumerate(uploaded, start=1):
                try:
                    _, message = ingest_upload(upload, cfg, manager)
                    st.success(message)
                except Exception as exc:
                    st.error(str(exc))
                progress.progress(index / len(uploaded))

    registry = manager.load_registry()
    documents = registry["documents"]
    st.markdown("### Uploaded documents")
    if not documents:
        st.info("No documents uploaded yet.")
        return 0
    for document_id, info in list(documents.items()):
        cols = st.columns([4, 2, 1])
        cols[0].write(info["filename"])
        cols[1].write(f"{info['chunks']} chunks")
        if cols[2].button("Remove", key=f"remove-{document_id}"):
            if manager.remove_document(document_id):
                upload_path = Path(cfg.uploads_dir) / info["filename"]
                upload_path.unlink(missing_ok=True)
                st.success(f"Removed {info['filename']}.")
                st.rerun()
    return len(documents)
