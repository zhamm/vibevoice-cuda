# ----------------------------------------
# VibeVoice + CUDA 12.8 + Blackwell + Flash-Attn
# ----------------------------------------
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

# System packages
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3 python3-pip git build-essential ninja-build ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip wheel setuptools packaging

# PyTorch 2.7.0 + cu128
RUN pip3 install --no-cache-dir \
    torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Flash-Attention 2.8.3 pre-built wheel (perfect for torch 2.7 + cu128)
RUN pip install --no-cache-dir \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Working directory
WORKDIR /app

# Your own web requirements (Flask + whatever you actually use)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir transformers

# Clone & install VibeVoice (the official repo has no requirements.txt → install editable with --no-deps)
RUN git clone https://github.com/microsoft/VibeVoice.git /app/VibeVoice
RUN pip install --no-cache-dir -e /app/VibeVoice --no-deps

# Your custom files
COPY server.py ./
COPY static ./static
COPY voices ./voices

# Environment
ENV TORCH_DTYPE=torch.bfloat16
ENV VIBEVOICE_DEVICE=cuda

EXPOSE 8080
CMD ["python3", "server.py"]
