# Hugging Face Spaces Dockerfile for Chimney Census (DI-04)
# Optimized for CPU Basic tier (2 vCPU, 16 GB RAM)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=7860 \
    DEVICE=cpu \
    HOME=/home/user

# Install system dependencies required for OpenCV image decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces requires a non-root user with UID 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Install lightweight PyTorch CPU wheels first (saves ~2GB vs CUDA wheels)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source, configurations, reports, and trained model
COPY --chown=user:user src/ src/
COPY --chown=user:user configs/ configs/
COPY --chown=user:user reports/ reports/
COPY --chown=user:user runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt runs/obb/runs/train/yolov8n_obb_20epochs/weights/best.pt

# Switch to non-root user
USER user

# Hugging Face Spaces default container port
EXPOSE 7860

CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "7860"]
