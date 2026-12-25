# MediLeaf AI FastAPI Backend — Production Dockerfile (CPU, Python 3.12)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    MPLBACKEND=Agg \
    PORT=8000

# Install minimal runtime shared libraries needed by TensorFlow/SciPy/SHAP
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements-backend.txt .
RUN pip install --upgrade pip && pip install -r requirements-backend.txt

# Copy only runtime backend code and preserved read-only ML assets
COPY backend/ ./backend/
COPY models/ ./models/
COPY shap/ ./shap/
COPY gradcam/ ./gradcam/
COPY plots/ ./plots/
COPY results/ ./results/

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Single worker ensures the 3 Keras models are loaded exactly once in memory
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
