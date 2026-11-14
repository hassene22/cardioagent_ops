FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl sqlite3 && \
    rm -rf /var/lib/apt/lists/*

# Pre-install PyTorch CPU to prevent heavy 2.5GB CUDA wheels and socket timeouts
RUN pip install --no-cache-dir --default-timeout=1000 --extra-index-url https://download.pytorch.org/whl/cpu torch

COPY agents/requirements.txt /app/agents_requirements.txt
COPY rag_engine/requirements.txt /app/rag_requirements.txt
RUN pip install --no-cache-dir --default-timeout=1000 -r /app/agents_requirements.txt -r /app/rag_requirements.txt

COPY agents/ /app/agents/
COPY rag_engine/ /app/rag_engine/

EXPOSE 8002
CMD ["python", "agents/server.py"]
