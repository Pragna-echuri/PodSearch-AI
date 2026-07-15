FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for ChromaDB (sqlite3) and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create chroma_store directory
RUN mkdir -p /app/chroma_store

EXPOSE 8000

# Use exec form — no shell wrapping
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
