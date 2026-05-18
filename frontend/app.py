import os

import httpx
import pandas as pd
import streamlit as st


BACKEND_API_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")


def get_api_status(path: str) -> tuple[bool, dict]:
    try:
        response = httpx.get(f"{BACKEND_API_URL.rstrip('/')}{path}", timeout=5)
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def upload_document(uploaded_file) -> tuple[bool, dict]:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents/upload",
            files=files,
            timeout=30,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def list_documents() -> tuple[bool, dict]:
    try:
        response = httpx.get(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents",
            timeout=10,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def extract_all_documents() -> tuple[bool, dict]:
    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents/extract-all",
            timeout=120,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def extract_document(document_id: str) -> tuple[bool, dict]:
    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents/{document_id}/extract",
            timeout=180,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def chunk_all_documents() -> tuple[bool, dict]:
    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents/chunk-all",
            timeout=120,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def embed_all_documents() -> tuple[bool, dict]:
    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/documents/embed-all",
            timeout=300,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def ask_question(question: str, top_k: int) -> tuple[bool, dict]:
    try:
        response = httpx.post(
            f"{BACKEND_API_URL.rstrip('/')}/api/v1/chat",
            json={"question": question, "top_k": top_k},
            timeout=180,
        )
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json() if exc.response.content else {"detail": str(exc)}
        return False, detail
    except httpx.HTTPError as exc:
        return False, {"detail": str(exc)}


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / 1024:.1f} KB"


def format_status(status: str) -> str:
    labels = {
        "uploaded": "Uploaded",
        "text_extracted": "Text extracted",
        "chunked": "Chunked",
        "embedded": "Embedded",
    }
    return labels.get(status, status.replace("_", " ").title())


def format_timestamp(value: str) -> str:
    return value.split(".")[0].replace("T", " ") if value else ""


st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    layout="wide",
)

st.title("Enterprise Knowledge Assistant")
st.caption("Ask questions over uploaded enterprise documents")

backend_ok, backend_payload = get_api_status("/api/v1/health")
llm_ok, llm_payload = get_api_status("/api/v1/llm/health")
documents_ok, documents_payload = list_documents()

documents = documents_payload.get("documents", []) if documents_ok else []
embedded_documents = [item for item in documents if item.get("status") == "embedded"]
ready_for_chat = bool(embedded_documents)

top_cols = st.columns(3)
top_cols[0].metric("Documents ready", len(embedded_documents))
top_cols[1].metric("Backend", "Online" if backend_ok else "Offline")
top_cols[2].metric("Local LLM", "Online" if llm_ok and llm_payload.get("status") == "ok" else "Check")

st.divider()
st.subheader("Chat")

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

if not ready_for_chat:
    st.info("Upload and process documents from Document Admin before asking questions.")
else:
    chat_cols = st.columns([3, 1])
    top_k = chat_cols[1].slider("Sources", min_value=1, max_value=10, value=5)
    if chat_cols[0].button("Clear chat", use_container_width=True):
        st.session_state["chat_messages"] = []
        st.rerun()

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.write(
                            f"[{source['source_number']}] {source['original_filename']} "
                            f"(chunk {source['chunk_index']}, score {source['relevance_score']:.2f})"
                        )
                        st.caption(source["preview"])

    prompt = st.chat_input("Ask a question about your uploaded documents")
    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                chat_ok, chat_payload = ask_question(prompt, top_k)
            if chat_ok:
                st.write(chat_payload["answer"])
                sources = chat_payload.get("sources", [])
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.write(
                                f"[{source['source_number']}] {source['original_filename']} "
                                f"(chunk {source['chunk_index']}, score {source['relevance_score']:.2f})"
                            )
                            st.caption(source["preview"])
                st.session_state["chat_messages"].append(
                    {
                        "role": "assistant",
                        "content": chat_payload["answer"],
                        "sources": sources,
                    }
                )
            else:
                st.error("The chat request failed.")
                st.json(chat_payload)

with st.expander("Document Admin", expanded=not ready_for_chat):
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "txt", "csv", "xlsx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.write(f"{len(uploaded_files)} file(s) selected")
        submit_upload = st.button("Upload All", type="primary", use_container_width=True)
        if submit_upload:
            uploaded_count = 0
            failed_count = 0
            with st.spinner("Uploading documents..."):
                for selected_file in uploaded_files:
                    upload_ok, _ = upload_document(selected_file)
                    uploaded_count += int(upload_ok)
                    failed_count += int(not upload_ok)
            if failed_count:
                st.warning(f"{uploaded_count} uploaded, {failed_count} failed.")
            else:
                st.success(f"{uploaded_count} document(s) uploaded successfully.")
            st.rerun()

    st.subheader("Processing Status")
    if documents_ok and documents:
        extracted_documents = [
            item for item in documents if item.get("status") in {"text_extracted", "chunked", "embedded"}
        ]
        pending_extraction = [
            item for item in documents if item.get("status") not in {"text_extracted", "chunked", "embedded"}
        ]
        chunked_documents = [
            item for item in documents if item.get("status") in {"chunked", "embedded"}
        ]
        pending_chunking = [item for item in documents if item.get("status") == "text_extracted"]
        pending_embedding = [item for item in documents if item.get("status") == "chunked"]

        metric_cols = st.columns(5)
        metric_cols[0].metric("Total", len(documents))
        metric_cols[1].metric("Extracted", len(extracted_documents))
        metric_cols[2].metric("Chunked", len(chunked_documents))
        metric_cols[3].metric("Embedded", len(embedded_documents))
        metric_cols[4].metric("Pending", len(pending_extraction))

        documents_table = pd.DataFrame(
            [
                {
                    "File name": item["original_filename"],
                    "Type": item["extension"].upper(),
                    "Size": format_size(item["size_bytes"]),
                    "Status": format_status(item["status"]),
                    "Chunks": item.get("chunk_count") or "",
                }
                for item in documents
            ]
        )
        st.dataframe(documents_table, use_container_width=True, hide_index=True)

        if pending_extraction and st.button("Extract Pending Documents", use_container_width=True):
            with st.spinner("Extracting text..."):
                extract_all_documents()
            st.rerun()

        if pending_chunking and st.button("Chunk Extracted Documents", use_container_width=True):
            with st.spinner("Chunking documents..."):
                chunk_all_documents()
            st.rerun()

        if pending_embedding and st.button("Embed Chunked Documents", use_container_width=True):
            with st.spinner("Creating local embeddings..."):
                embed_all_documents()
            st.rerun()
    elif documents_ok:
        st.info("No documents uploaded yet.")
    else:
        st.warning("Could not load document status.")
