# Help Centre Answer Bot

A modular, Streamlit-based RAG application for answering questions strictly from uploaded PDF, TXT, and DOCX documents. Groq generates answers; Hugging Face sentence-transformers creates embeddings; FAISS provides persistent semantic retrieval.

## Features

- PDF, TXT, and DOCX document ingestion
- Text cleaning, chunking, document IDs, SHA-256 duplicate detection, and page metadata
- Persistent FAISS index and removable uploaded documents
- Groq `ChatGroq` answer generation with configurable model, temperature, and token limit
- Grounded answers with filename and page citations
- Explicit no-information response when retrieved context does not support an answer
- Streamlit chat, document management, knowledge base, analytics, and model settings
- Local RAG evaluation metrics for retrieval relevance, answer relevance, context relevance, and context support
- Mockable RAG and loader tests

## Technology Stack

- Python
- Streamlit
- LangChain
- Groq through `ChatGroq`
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2`
- FAISS
- PyPDF
- python-docx
- python-dotenv

## Project Structure

```text
answerbot/
  config.py
  document_loader.py
  text_splitter.py
  embeddings.py
  vector_store.py
  retriever.py
  llm.py
  rag_chain.py
  chat_history.py
  prompts.py
  evaluation.py
components/
  sidebar.py
  chat_interface.py
  document_manager.py
  analytics.py
tests/
app.py
requirements.txt
.env.example
```

## Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Groq Configuration

1. Copy the environment template:
   ```bash
   copy .env.example .env
   ```
2. Open `.env` and replace the placeholder:
   ```text
   GROQ_API_KEY=your_real_key
   GROQ_MODEL=llama-3.3-70b-versatile
   ```
3. Never commit `.env`.

Model names depend on your Groq account and current API availability. `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` are included as common starting options, but you can enter or select a model enabled for your account.

## Run

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit. Upload a document in **Documents**, then ask questions on **Chat**.

The first embedding-model use downloads it from Hugging Face. FAISS and document metadata are stored under `data/`.

## Example Questions

- “What is covered in this document?”
- “Summarize the main steps.”
- “What is the cancellation policy?”
- “Which source mentions the deadline?”
- “What information is missing from these documents?”

## How RAG Works

1. Validate and extract PDF/TXT/DOCX text.
2. Clean text and split it into overlapping chunks.
3. Add filename, page, document ID, and SHA-256 metadata.
4. Embed chunks with Hugging Face sentence-transformers.
5. Persist embeddings and text in FAISS.
6. Retrieve top-K relevant chunks.
7. Send retrieved context and the question to Groq.
8. Return the answer, filename/page citations, and relevant chunks.

The prompt requires the model to avoid outside knowledge and use an explicit no-information response when documents do not support the answer.

## Testing

```bash
python -m pytest -q
```

Tests cover text loading and splitting, document validation, retrieval, RAG mock responses, and the existing deterministic CLI pipeline tests.

## Troubleshooting

- **Missing key:** create `.env`, set `GROQ_API_KEY`, and restart Streamlit.
- **Invalid key or 401:** verify the key in the Groq console.
- **Rate limit:** wait and retry.
- **Unsupported model:** choose a model enabled for the Groq account.
- **PDF has no text:** the PDF may be scanned; OCR is required.
- **Empty or corrupted document:** regenerate or export the document as text.
- **Embedding download fails:** check internet access and Hugging Face availability.
- **Index not found:** upload a document to create the FAISS index.
- **Incorrect result:** increase top-K or verify document text/chunk quality.

## Screenshots

Add application screenshots here:

```text
docs/chat.png
docs/documents.png
docs/analytics.png
```

## Security

Keep `.env` private. The `.gitignore` excludes environment files, virtual environments, logs, uploaded/generated data, FAISS indexes, Python caches, and output files.
