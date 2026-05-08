import json
import faiss
import numpy as np
from pathlib import Path
from typing import Optional
from src.core.config import get_rag_config
from src.rag.embeddings import embed_texts

_cfg = get_rag_config()
INDEX_PATH = Path(_cfg["faiss_index_path"])
METADATA_PATH = INDEX_PATH.parent / "metadata.json"


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text into overlapping chunks by word count.
    """
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def build_index(documents: list[dict]) -> None:
    """
    Builds and persists a FAISS index from a list of documents.

    Each document must have:
        - text (str): full article content
        - source (str): URL or title for attribution
        - category (str): e.g. 'stocks', 'bonds', 'etfs', 'tax', 'goals'
        - title (str): human-readable title

    The index and metadata are saved to the paths defined in config.yaml.
    """
    cfg = get_rag_config()
    chunk_size = cfg["chunk_size"]
    overlap = cfg["chunk_overlap"]

    all_chunks = []
    all_metadata = []

    for doc in documents:
        chunks = chunk_text(doc["text"], chunk_size, overlap)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "chunk": chunk,
                "source": doc.get("source", ""),
                "category": doc.get("category", "general"),
                "title": doc.get("title", ""),
            })

    embeddings = embed_texts(all_chunks)
    vectors = np.array(embeddings, dtype=np.float32)

    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    INDEX_PATH.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH / "index.faiss"))

    with open(METADATA_PATH, "w") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"Index built: {len(all_chunks)} chunks from {len(documents)} documents.")


def load_index() -> Optional[tuple]:
    """
    Loads the FAISS index and metadata from disk.
    Returns (index, metadata_list) or (None, None) if not found.
    """
    index_file = INDEX_PATH / "index.faiss"
    if not index_file.exists() or not METADATA_PATH.exists():
        return None, None

    index = faiss.read_index(str(index_file))
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    return index, metadata
