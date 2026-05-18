from pathlib import Path

import chromadb

from backend.app.core.config import settings


class ChromaVectorStore:
    def __init__(self) -> None:
        Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk["chunk_id"] for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[
                {
                    "document_id": chunk["document_id"],
                    "original_filename": chunk["original_filename"],
                    "chunk_index": chunk["chunk_index"],
                    "source_type": chunk["source_type"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def query(self, query_embedding: list[float], top_k: int) -> list[dict]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        matches = []
        for index, document in enumerate(documents):
            metadata = metadatas[index] or {}
            matches.append(
                {
                    "chunk_id": ids[index],
                    "text": document,
                    "distance": distances[index],
                    "document_id": metadata.get("document_id", ""),
                    "original_filename": metadata.get("original_filename", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "source_type": metadata.get("source_type", ""),
                }
            )

        return matches

    def count(self) -> int:
        return self.collection.count()


vector_store = ChromaVectorStore()
