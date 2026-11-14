#!/bin/sh
set -e

# Start Ollama service in background
/bin/ollama serve &
PID=$!

# Wait for Ollama service to start listening
echo "Waiting for Ollama daemon to initialize..."
until curl -s http://localhost:11434/api/tags >/dev/null 2>&1; do
    sleep 1
done

echo "=== CardioAgent-Ops: 3-LLM Shared Volume Initializer ==="
echo "Active Role: ${LLM_ROLE:-Unified 3-LLM Server}"
echo "Shared Model Storage: /root/.ollama"

# Only primary host handles the pulls to avoid concurrent download collision on shared volume
if [ "${LLM_ROLE}" = "Unified 3-LLM Server" ] || [ -z "${LLM_ROLE}" ]; then
    # 1. Analyst LLM: Qwen-2.5 1.5B (Acoustic PCG feature interpreter)
    if ! ollama list | grep -q "qwen2.5:1.5b"; then
        echo "[1/3] Pulling Analyst LLM (qwen2.5:1.5b-instruct) into shared volume..."
        ollama pull qwen2.5:1.5b-instruct || true
    else
        echo "[1/3] Analyst LLM (qwen2.5:1.5b-instruct) available in shared volume."
    fi

    # 2. Cardiologue RAG LLM: Custom ESC Guidelines Specialist
    if ! ollama list | grep -q "cardio-agent"; then
        echo "[2/3] Building Cardiologue RAG LLM (cardio-agent) from Modelfile into shared volume..."
        ollama create cardio-agent -f /root/Modelfile || true
    else
        echo "[2/3] Cardiologue RAG LLM (cardio-agent) available in shared volume."
    fi

    # 3. Medical Auditor LLM: Llama-3.2 (Safety, guardrails & MLflow traceability audit)
    if ! ollama list | grep -q "llama3.2:1b"; then
        echo "[3/3] Pulling Medical Auditor LLM (llama3.2:1b) into shared volume..."
        ollama pull llama3.2:1b || true
    else
        echo "[3/3] Medical Auditor LLM (llama3.2:1b) available in shared volume."
    fi
    echo "=== All 3 LLMs initialized in shared volume /root/.ollama ==="
else
    echo "Persona container (${LLM_ROLE}) connected to shared volume /root/.ollama."
fi

wait $PID
