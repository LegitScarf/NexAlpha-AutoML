FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (libgomp1 required for XGBoost / LightGBM OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY . /app/backend

# Expose FastAPI default port
EXPOSE 8000

ENV PYTHONPATH=/app
ENV MPLBACKEND=Agg

# Single worker required while using InMemorySaver() checkpointer
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
