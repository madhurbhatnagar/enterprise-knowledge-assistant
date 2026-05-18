import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from backend.app.core.config import settings
from backend.app.rag.chunking.text_chunker import chunk_text
from backend.app.rag.embeddings.local_embedder import embed_texts
from backend.app.rag.loaders.document_loader import extract_text
from backend.app.rag.vectorstores.chroma_store import vector_store
from backend.app.schemas.documents import (
    BulkExtractionResponse,
    BulkChunkingResponse,
    BulkEmbeddingResponse,
    DocumentChunkingResponse,
    DocumentEmbeddingResponse,
    DocumentExtractionResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)


class DocumentService:
    def __init__(
        self,
        upload_dir: str,
        processed_dir: str,
        metadata_path: str,
        chunks_path: str,
    ) -> None:
        self.upload_dir = Path(upload_dir)
        self.processed_dir = Path(processed_dir)
        self.metadata_path = Path(metadata_path)
        self.chunks_path = Path(chunks_path)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)

    def list_documents(self) -> DocumentListResponse:
        return DocumentListResponse(documents=self._read_metadata())

    async def save_upload(self, file: UploadFile) -> DocumentUploadResponse:
        original_filename = file.filename or "uploaded-document"
        extension = Path(original_filename).suffix.lower().lstrip(".")

        if extension not in settings.allowed_file_types_set:
            allowed = ", ".join(sorted(settings.allowed_file_types_set))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type. Allowed types: {allowed}.",
            )

        document_id = str(uuid4())
        stored_filename = f"{document_id}.{extension}"
        target_path = self.upload_dir / stored_filename

        size_bytes = 0
        max_bytes = settings.max_upload_size_mb * 1024 * 1024

        with target_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    target_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File is too large. Maximum size is {settings.max_upload_size_mb} MB.",
                    )
                buffer.write(chunk)

        document = DocumentUploadResponse(
            document_id=document_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            extension=extension,
            content_type=file.content_type or "application/octet-stream",
            size_bytes=size_bytes,
            status="uploaded",
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )

        self._append_metadata(document)
        return document

    def extract_document_text(self, document_id: str) -> DocumentExtractionResponse:
        documents = self._read_metadata()
        document_index = self._find_document_index(documents, document_id)
        document = documents[document_index]
        source_path = self.upload_dir / document.stored_filename

        if not source_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Uploaded source file was not found.",
            )

        try:
            extracted_text = extract_text(source_path, document.extension).strip()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not extract text from document: {exc}",
            ) from exc

        if not extracted_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No extractable text was found in this document.",
            )

        extracted_text_path = self.processed_dir / f"{document.document_id}.txt"
        extracted_text_path.write_text(extracted_text, encoding="utf-8")

        updated_document = document.model_copy(
            update={
                "status": "text_extracted",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "extracted_text_path": str(extracted_text_path),
                "character_count": len(extracted_text),
            }
        )
        documents[document_index] = updated_document
        self._write_metadata(documents)

        return DocumentExtractionResponse(
            document_id=updated_document.document_id,
            original_filename=updated_document.original_filename,
            status=updated_document.status,
            extracted_text_path=updated_document.extracted_text_path or "",
            character_count=updated_document.character_count or 0,
        )

    def extract_all_documents(self) -> BulkExtractionResponse:
        processed = []
        failed = []

        for document in self._read_metadata():
            if document.status in {"text_extracted", "chunked"}:
                continue

            try:
                processed.append(self.extract_document_text(document.document_id))
            except HTTPException as exc:
                failed.append(
                    {
                        "document_id": document.document_id,
                        "original_filename": document.original_filename,
                        "detail": str(exc.detail),
                    }
                )

        return BulkExtractionResponse(processed=processed, failed=failed)

    def chunk_document_text(self, document_id: str) -> DocumentChunkingResponse:
        documents = self._read_metadata()
        document_index = self._find_document_index(documents, document_id)
        document = documents[document_index]

        if document.status not in {"text_extracted", "chunked"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document text must be extracted before chunking.",
            )

        extracted_text_path = Path(
            document.extracted_text_path or self.processed_dir / f"{document_id}.txt"
        )
        if not extracted_text_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Extracted text file was not found.",
            )

        extracted_text = extracted_text_path.read_text(encoding="utf-8")
        chunks = chunk_text(
            extracted_text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No chunks could be created from this document.",
            )

        all_chunks = [
            chunk
            for chunk in self._read_chunks()
            if chunk.get("document_id") != document_id
        ]

        for chunk in chunks:
            all_chunks.append(
                {
                    "chunk_id": f"{document_id}:{chunk.chunk_index}",
                    "document_id": document_id,
                    "original_filename": document.original_filename,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "character_count": len(chunk.text),
                    "source_type": document.extension,
                }
            )

        self._write_chunks(all_chunks)

        updated_document = document.model_copy(
            update={
                "status": "chunked",
                "chunked_at": datetime.now(timezone.utc).isoformat(),
                "chunk_count": len(chunks),
            }
        )
        documents[document_index] = updated_document
        self._write_metadata(documents)

        return DocumentChunkingResponse(
            document_id=updated_document.document_id,
            original_filename=updated_document.original_filename,
            status=updated_document.status,
            chunk_count=updated_document.chunk_count or 0,
        )

    def chunk_all_documents(self) -> BulkChunkingResponse:
        processed = []
        failed = []

        for document in self._read_metadata():
            if document.status == "chunked":
                continue
            if document.status != "text_extracted":
                continue

            try:
                processed.append(self.chunk_document_text(document.document_id))
            except HTTPException as exc:
                failed.append(
                    {
                        "document_id": document.document_id,
                        "original_filename": document.original_filename,
                        "detail": str(exc.detail),
                    }
                )

        return BulkChunkingResponse(processed=processed, failed=failed)

    def embed_document_chunks(self, document_id: str) -> DocumentEmbeddingResponse:
        documents = self._read_metadata()
        document_index = self._find_document_index(documents, document_id)
        document = documents[document_index]

        if document.status not in {"chunked", "embedded"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document must be chunked before embedding.",
            )

        chunks = [
            chunk
            for chunk in self._read_chunks()
            if chunk.get("document_id") == document_id
        ]

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No chunks were found for this document.",
            )

        embeddings = embed_texts([chunk["text"] for chunk in chunks])
        embedded_count = vector_store.upsert_chunks(chunks, embeddings)

        updated_document = document.model_copy(
            update={
                "status": "embedded",
                "embedded_at": datetime.now(timezone.utc).isoformat(),
                "embedded_chunk_count": embedded_count,
            }
        )
        documents[document_index] = updated_document
        self._write_metadata(documents)

        return DocumentEmbeddingResponse(
            document_id=updated_document.document_id,
            original_filename=updated_document.original_filename,
            status=updated_document.status,
            embedded_chunk_count=updated_document.embedded_chunk_count or 0,
        )

    def embed_all_documents(self) -> BulkEmbeddingResponse:
        processed = []
        failed = []

        for document in self._read_metadata():
            if document.status == "embedded":
                continue
            if document.status != "chunked":
                continue

            try:
                processed.append(self.embed_document_chunks(document.document_id))
            except HTTPException as exc:
                failed.append(
                    {
                        "document_id": document.document_id,
                        "original_filename": document.original_filename,
                        "detail": str(exc.detail),
                    }
                )

        return BulkEmbeddingResponse(processed=processed, failed=failed)

    def _read_metadata(self) -> list[DocumentUploadResponse]:
        if not self.metadata_path.exists():
            return []

        try:
            raw_documents = json.loads(self.metadata_path.read_text())
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document metadata registry is corrupted.",
            )

        return [DocumentUploadResponse.model_validate(item) for item in raw_documents]

    def _append_metadata(self, document: DocumentUploadResponse) -> None:
        documents = self._read_metadata()
        documents.append(document)
        self._write_metadata(documents)

    def _write_metadata(self, documents: list[DocumentUploadResponse]) -> None:
        payload = [item.model_dump() for item in documents]
        self.metadata_path.write_text(json.dumps(payload, indent=2))

    def _read_chunks(self) -> list[dict]:
        if not self.chunks_path.exists():
            return []

        try:
            return json.loads(self.chunks_path.read_text())
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Chunk registry is corrupted.",
            )

    def _write_chunks(self, chunks: list[dict]) -> None:
        self.chunks_path.write_text(json.dumps(chunks, indent=2))

    def _find_document_index(
        self,
        documents: list[DocumentUploadResponse],
        document_id: str,
    ) -> int:
        for index, document in enumerate(documents):
            if document.document_id == document_id:
                return index

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document was not found.",
        )


document_service = DocumentService(
    upload_dir=settings.upload_dir,
    processed_dir=settings.processed_dir,
    metadata_path=settings.document_metadata_path,
    chunks_path=settings.chunks_path,
)
