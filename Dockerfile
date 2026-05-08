FROM python:3.12-slim

WORKDIR /app

# System deps: build tools for native extensions (faiss, numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cached layer unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

RUN chmod +x entrypoint.sh

EXPOSE 8501

# Health check — Streamlit's built-in health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# entrypoint.sh builds the FAISS index on first run then launches Streamlit
ENTRYPOINT ["./entrypoint.sh"]
