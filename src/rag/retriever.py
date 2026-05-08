import numpy as np
from functools import lru_cache
from src.core.config import get_rag_config
from src.rag.embeddings import embed_query
from src.rag.indexer import load_index


@lru_cache(maxsize=1)
def _get_index_and_metadata():
    """Loads and caches the FAISS index + metadata once per process."""
    index, metadata = load_index()
    if index is None:
        raise RuntimeError(
            "FAISS index not found. Run `python -m src.rag.build_index` first."
        )
    return index, metadata


def retrieve(
    query: str,
    top_k: int = None,
    category: str = None,
) -> list[dict]:
    """
    Retrieves the most relevant chunks for a query.

    Args:
        query:    The user's question.
        top_k:    Number of chunks to return (defaults to config value).
        category: Optional filter — only return chunks from this category.

    Returns:
        List of metadata dicts with keys: chunk, source, category, title, score.
    """
    cfg = get_rag_config()
    k = top_k or cfg["top_k"]

    index, metadata = _get_index_and_metadata()

    query_vector = np.array([embed_query(query)], dtype=np.float32)

    # Fetch extra candidates when filtering by category so we have enough after filter
    fetch_k = k * 5 if category else k
    fetch_k = min(fetch_k, index.ntotal)

    distances, indices = index.search(query_vector, fetch_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        entry = metadata[idx].copy()
        entry["score"] = float(dist)
        if category and entry.get("category") != category:
            continue
        results.append(entry)
        if len(results) >= k:
            break

    return results


def format_context(chunks: list[dict]) -> str:
    """
    Formats retrieved chunks into a context string for the LLM prompt.
    Includes source attribution per chunk.
    """
    if not chunks:
        return ""

    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "Unknown")
        title = chunk.get("title", "")
        parts.append(
            f"[{i}] {title}\nSource: {source}\n{chunk['chunk']}"
        )

    return "\n\n".join(parts)
