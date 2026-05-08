"""
Run this script once to build the FAISS index from the knowledge base articles.
Usage: python -m src.rag.build_index
"""
import json
from pathlib import Path
from src.rag.indexer import build_index

ARTICLES_PATH = Path(__file__).parents[1] / "data" / "articles.json"


def main():
    if not ARTICLES_PATH.exists():
        print(f"Articles file not found at {ARTICLES_PATH}")
        return

    with open(ARTICLES_PATH, "r") as f:
        documents = json.load(f)

    print(f"Loaded {len(documents)} articles. Building index...")
    build_index(documents)
    print("Done. FAISS index is ready.")


if __name__ == "__main__":
    main()
