from openai import OpenAI

from backend.app.core.config import settings
from backend.app.rag.embeddings.local_embedder import embed_texts
from backend.app.rag.vectorstores.chroma_store import vector_store
from backend.app.schemas.chat import ChatRequest, ChatResponse, SourceCitation


REFUSAL_MESSAGE = "I do not have enough information in the uploaded documents to answer that."
MIN_RELEVANCE_SCORE = 0.20

SYSTEM_PROMPT = f"""You are an enterprise knowledge assistant for business users.
Use only the provided document context. Do not use outside knowledge.
If the context does not contain enough information, answer exactly: "{REFUSAL_MESSAGE}"
For broad questions such as summaries, topics, or revision points, synthesize from the provided context instead of refusing when the context contains useful material.
Keep answers concise, professional, and structured with bullets when helpful.
When using context, include source references like [1], [2]."""


class ChatService:
    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=settings.llm_api_base_url,
            api_key=settings.llm_api_key,
        )

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        if vector_store.count() == 0:
            return ChatResponse(
                answer=REFUSAL_MESSAGE,
                sources=[],
                used_context=False,
            )

        query_embedding = embed_texts([request.question])[0]
        raw_matches = vector_store.query(query_embedding, max(request.top_k * 3, request.top_k))
        matches = self._filter_and_deduplicate_matches(raw_matches, request.top_k)

        if not matches:
            return ChatResponse(
                answer=REFUSAL_MESSAGE,
                sources=[],
                used_context=False,
            )

        context_blocks = []
        sources = []

        for source_number, match in enumerate(matches, start=1):
            context_blocks.append(
                f"[{source_number}] "
                f"Source: {match['original_filename']} | "
                f"Chunk: {match['chunk_index']}\n"
                f"{match['text']}"
            )
            sources.append(
                SourceCitation(
                    source_number=source_number,
                    document_id=match["document_id"],
                    original_filename=match["original_filename"],
                    chunk_index=match["chunk_index"],
                    relevance_score=max(0.0, 1.0 - float(match["distance"])),
                    preview=match["text"][:300],
                )
            )

        user_prompt = (
            "Document context:\n\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQuestion: {request.question}"
        )

        completion = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

        answer = completion.choices[0].message.content or ""
        answer = answer.strip()

        if self._is_refusal(answer):
            return ChatResponse(
                answer=REFUSAL_MESSAGE,
                sources=[],
                used_context=False,
            )

        return ChatResponse(
            answer=answer,
            sources=sources,
            used_context=True,
        )

    def _filter_and_deduplicate_matches(
        self,
        matches: list[dict],
        top_k: int,
    ) -> list[dict]:
        filtered = []
        seen_text_signatures = set()

        for match in matches:
            relevance_score = max(0.0, 1.0 - float(match["distance"]))
            if relevance_score < MIN_RELEVANCE_SCORE:
                continue

            text_signature = " ".join(match["text"].lower().split())[:220]
            source_signature = (
                match["original_filename"],
                match["chunk_index"],
                text_signature,
            )
            if source_signature in seen_text_signatures:
                continue

            seen_text_signatures.add(source_signature)
            filtered.append(match)

            if len(filtered) >= top_k:
                break

        return filtered

    def _is_refusal(self, answer: str) -> bool:
        normalized = answer.lower()
        return (
            REFUSAL_MESSAGE.lower() in normalized
            or "do not have enough information" in normalized
            or "don't have enough information" in normalized
        )


chat_service = ChatService()
