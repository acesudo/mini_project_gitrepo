# Face Attendance — Production Backend & Dashboard Image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/appuser \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Install system dependencies required by OpenCV, psycopg2, and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
# - Install CPU-only PyTorch wheels (~200 MB vs ~2 GB CUDA) for faster builds and lower image size
# - Use opencv-python-headless <5.0.0 (OpenCV 5.x removed cv2.CascadeClassifier)
# - Install facenet-pytorch with --no-deps so numpy>=2.0.0 is preserved without legacy source builds
COPY requirements.txt /app/requirements.txt
RUN grep -vE "^(facenet-pytorch|opencv-python|streamlit|torch|torchvision)" /app/requirements.txt > /tmp/requirements-base.txt \
    && pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements-base.txt \
    && pip install "opencv-python-headless>=4.10.0,<5.0.0" \
    && pip install --no-deps "facenet-pytorch>=2.6.0" \
    && rm -f /tmp/requirements-base.txt

# Copy project source
COPY . /app

# Create non-root user and writable cache/data directories
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /home/appuser/.cache/torch \
    && sed -i 's/\r$//' /app/module12/entrypoint.sh \
    && chmod +x /app/module12/entrypoint.sh \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

# Pre-bake FaceNet vggface2 weights so first face scan doesn't pause to download
RUN python -c "from module4.inception_resnet_v1 import InceptionResnetV1; InceptionResnetV1(pretrained='vggface2')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

ENTRYPOINT ["/app/module12/entrypoint.sh"]
