#!/bin/bash
# Startup script for the AI Finance Assistant container.
#
# On first run (or when mounted to a fresh volume) it builds the FAISS vector
# index from the knowledge-base articles.  Subsequent starts skip this step
# because the index files already exist.
#
# The ticker CSVs (sp500, dow30, nasdaq100) are committed to the repo so the
# --skip-indexes flag is always set — no Wikipedia scrape needed at startup.
set -e

INDEX_FILE="src/data/faiss_index/index.faiss"

if [ ! -f "$INDEX_FILE" ]; then
    echo "============================================================"
    echo "  FAISS vector index not found — building now."
    echo "  This only happens on the first startup (~2-3 minutes)."
    echo "============================================================"
    python init_data.py --skip-indexes --max-articles 200
    echo "============================================================"
    echo "  Vector index built successfully."
    echo "============================================================"
else
    echo "FAISS index found — skipping build."
fi

exec streamlit run src/web_app/app.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true
