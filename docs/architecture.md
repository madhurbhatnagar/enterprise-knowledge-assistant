# Architecture

## Overview

The application uses a modular RAG architecture:

```text
Streamlit UI
  -> FastAPI backend
    -> document ingestion
    -> text extraction
    -> chunking
    -> local embeddings
    -> ChromaDB vector store
    -> retrieval
    -> Ollama generation
```

## Data Flow

1. User uploads documents from Streamlit.
2. FastAPI validates and stores files in `data/uploads`.
3. Text loaders extract content from PDF, DOCX, TXT, CSV, and XLSX.
4. Extracted text is stored in `data/processed`.
5. Text is split into overlapping chunks.
6. Sentence Transformers creates local embeddings.
7. ChromaDB stores chunk vectors and metadata.
8. User asks a question.
9. Backend embeds the question and retrieves relevant chunks.
10. Ollama generates an answer using only retrieved context.
11. Backend returns answer and source citations.

## Safety Rule

The chatbot must answer only from uploaded documents. If retrieved context is insufficient, it returns:

```text
I do not have enough information in the uploaded documents to answer that.
```

## SaaS Upgrade Path

For production SaaS, replace local components gradually:

- Local file storage -> S3 or Azure Blob Storage
- JSON metadata -> PostgreSQL
- Streamlit -> React or Next.js frontend
- Local Ollama -> hosted LLM provider or private model endpoint
- Local ChromaDB -> managed vector database
- Manual processing -> background worker queue
