FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf \
    TRANSFORMERS_CACHE=/data/hf/transformers \
    HF_HUB_CACHE=/data/hf/hub

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# PyTorch Nightly con CUDA 12.9 (necessario per sm_120 / Blackwell)
RUN python3 -m pip install --upgrade pip \
 && pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu129 \
 && pip install -r /app/requirements.txt
 
COPY app /app/app

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
