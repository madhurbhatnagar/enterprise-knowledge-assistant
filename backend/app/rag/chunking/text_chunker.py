from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    text: str
    start_char: int
    end_char: int


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    clean_text = " ".join(text.split())
    if not clean_text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks = []
    start = 0
    chunk_index = 0
    text_length = len(clean_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            boundary = clean_text.rfind(" ", start, end)
            if boundary > start + int(chunk_size * 0.6):
                end = boundary

        chunk_body = clean_text[start:end].strip()
        if chunk_body:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    text=chunk_body,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_index += 1

        if end >= text_length:
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks
