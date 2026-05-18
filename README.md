# Enterprise Knowledge Assistant

AI-powered RAG chatbot for querying internal company documents with source citations. This project is designed as a local-first MVP for AI consulting demos, MSc project presentation, and future SaaS conversion.

## What It Does

- Upload PDF, DOCX, TXT, CSV, and XLSX documents
- Extract text from uploaded files
- Split text into searchable chunks
- Generate local embeddings with Hugging Face Sentence Transformers
- Store vectors in ChromaDB
- Ask natural-language questions through a Streamlit chat UI
- Generate answers with a local Ollama LLM
- Cite retrieved document sources
- Refuse questions that cannot be answered from uploaded documents

## Local AI Stack

This MVP can run without paid API keys:

- LLM: Ollama, default `llama3.2:3b`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: ChromaDB
- Backend: FastAPI
- Frontend: Streamlit

## Project Structure

```text
backend/
  app/
    api/v1/          # FastAPI routes
    core/            # configuration and logging
    rag/             # loaders, chunking, embeddings, vector store
    schemas/         # Pydantic request/response models
    services/        # business logic
frontend/
  app.py             # Streamlit UI
data/
  uploads/           # local uploaded files, ignored by Git
  processed/         # extracted text/chunks metadata, ignored by Git
  chroma/            # local ChromaDB store, ignored by Git
  model_cache/       # local Hugging Face model cache, ignored by Git
docs/
  architecture.md
```

## Setup

Install Ollama from:

```text
https://ollama.com/download
```

Pull the local chat model:

```bash
ollama pull llama3.2:3b
```

Create and activate Python environment:

```bash
cd "/Users/madhurbhatnagar/RAG-Based-AI-Chat-BIO"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create local config:

```bash
cp .env.example .env
```

## Run Locally

Terminal 1:

```bash
cd "/Users/madhurbhatnagar/RAG-Based-AI-Chat-BIO"
source .venv/bin/activate
uvicorn backend.app.main:app --reload
```

Terminal 2:

```bash
cd "/Users/madhurbhatnagar/RAG-Based-AI-Chat-BIO"
source .venv/bin/activate
streamlit run frontend/app.py
```

Open:

```text
http://localhost:8501
```

API docs:

```text
http://localhost:8000/docs
```

## Demo Flow

1. Open the Streamlit app.
2. Use `Document Admin` to upload files.
3. Run extraction, chunking, and embedding if needed.
4. Ask questions in the chat.
5. Review source citations.

Example questions:

```text
What are the main topics covered in the uploaded documents?
Explain BERT based on the uploaded documents.
What are the key revision points from these documents?
What is today's weather in London?
```

The weather question should be refused because the answer is not in the uploaded documents.

## Important Notes For GitHub

Do not commit private documents, extracted text, ChromaDB files, model cache, or `.env`.

Ignored local artifacts:

- `data/uploads/*`
- `data/processed/*`
- `data/chroma/*`
- `data/model_cache/*`
- `.env`
- `.venv/`

For a public demo repository, add safe sample documents later under a separate folder such as:

```text
sample_docs/
```

## Future Production Roadmap

- Authentication and tenant isolation
- PostgreSQL for metadata
- Object storage for uploaded files
- Background processing for ingestion
- Admin dashboard
- Better document versioning
- Role-based access controls
- Centralized logging and monitoring
- Deployment to cloud infrastructure
