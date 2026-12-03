FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARCH=convnext_tiny \
    MODEL_WEIGHTS_PATH=models/convnext_tiny_best.pth \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install curl and SSL certificates to fetch model weights during build
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 1. Install lightweight CPU-only PyTorch & Torchvision (~180 MB instead of ~2.5 GB CUDA)
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# 2. Install Flask, Gunicorn, Pillow, NumPy, and Matplotlib
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Copy backend modules and Flask frontend
COPY src/ ./src/
COPY flask_app/ ./flask_app/

# 4. Download trained checkpoints from your GitHub Release into models/
ARG RELEASE_BASE_URL=https://github.com/Kauustubbh/Skin-Lesion/releases/download/v1.0-models
RUN mkdir -p models && \
    curl -fL "${RELEASE_BASE_URL}/convnext_tiny_best.pth" -o models/convnext_tiny_best.pth && \
    curl -fL "${RELEASE_BASE_URL}/baseline_resnet50.pth" -o models/baseline_resnet50.pth

EXPOSE 5000

# Single worker + 2 threads keeps RAM safely below Render's 512 MB free limit
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 2 --timeout 120 flask_app.app:app"]