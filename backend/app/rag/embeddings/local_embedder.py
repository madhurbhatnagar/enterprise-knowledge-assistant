from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer

from backend.app.core.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    Path(settings.embedding_cache_dir).mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(
        settings.embedding_model,
        cache_folder=settings.embedding_cache_dir,
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()
