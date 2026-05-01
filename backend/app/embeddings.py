from functools import lru_cache

from fastembed import TextEmbedding

from .config import settings


@lru_cache(maxsize=1)
def embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = embedding_model().embed(texts)
    return [vector.astype("float32").tolist() for vector in vectors]


def warmup_text_embeddings() -> None:
    embed_texts(["warmup query"])
