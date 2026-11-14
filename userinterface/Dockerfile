# userinterface/Dockerfile - Service 7: Web Studio, Mel-Spectrogram & Clinical LLM Interface
FROM python:3.10-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY userinterface/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir --default-timeout=100 -r /tmp/requirements.txt

FROM python:3.10-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY userinterface /app/userinterface
COPY audio_engine /app/audio_engine

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/health', timeout=3)"

CMD ["uvicorn", "userinterface.main:app", "--host", "0.0.0.0", "--port", "8501"]

