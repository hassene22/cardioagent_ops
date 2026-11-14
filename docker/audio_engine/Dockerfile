FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY audio_engine/requirements_docker.txt /app/requirements.txt
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

COPY audio_engine/ /app/audio_engine/

EXPOSE 8001
CMD ["python", "audio_engine/inference.py"]
