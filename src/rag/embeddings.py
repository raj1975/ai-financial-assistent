from functools import lru_cache
from sentence_transformers import SentenceTransformer
from src.core.config import get_rag_config


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Loads and caches the sentence-transformer embedding model.
    Called once per process — subsequent calls return the cached instance.
    """
    cfg = get_rag_config()
    return SentenceTransformer(cfg["embedding_model"])


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Returns a list of embedding vectors for the given texts."""
    model = get_embedding_model()
    return model.encode(texts, show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    """Returns the embedding vector for a single query string."""
    model = get_embedding_model()
    return model.encode(query, show_progress_bar=False).tolist()
