from pydantic import BaseModel, Field

from backend.app.core.config import settings


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=settings.retrieval_top_k, ge=1, le=20)


class SourceCitation(BaseModel):
    source_number: int
    document_id: str
    original_filename: str
    chunk_index: int
    relevance_score: float
    preview: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    used_context: bool
