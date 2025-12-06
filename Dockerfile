FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir static/

# Python deps for the web server
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Get VibeVoice and install it (includes model code + deps)
RUN git clone https://github.com/microsoft/VibeVoice.git /app/VibeVoice \
    && pip install -e /app/VibeVoice --verbose

# Copy our app code
COPY server.py ./
COPY static ./static

# Bring the demo voice prompts into a stable path
#RUN mkdir -p /app/voices && \
#    if [ -d "/app/VibeVoice/demo/voices/streaming_model" ]; then cp -r /app/VibeVoice/demo/voices/streaming_model /app/voices/; fi
#COPY voices/streaming_model /app/voices/streaming_model
COPY voices /app/voices


EXPOSE 8080

ENV MODEL_PATH=microsoft/VibeVoice-Realtime-0.5B
# MODEL_DEVICE can be: cuda, cpu, mps  (default cuda, will auto-fallback)
ENV MODEL_DEVICE=cuda
ENV VOICE_DIR=/app/voices/streaming_model

CMD ["python", "server.py"]
