"""
Multi-Agent Orchestrator Microservice API Server
Listens on port 8002 to execute LangGraph multi-agent consensus pipelines
"""
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Ensure root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import app_graph
from agents.guardrail_judge import guardrail_judge
from agents.model_interactor import model_interactor

app = FastAPI(
    title="CardioAgent-Ops Multi-Agent Orchestrator",
    description="Microservice coordinating Guardrail Judge, Audio Engine, ESC RAG, and 3-LLM Consensus",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class OrchestrationRequest(BaseModel):
    user_prompt: str = "Analyser ce tracé PCG pour suspicion de rétrécissement aortique."
    audio_path: str = "sample.wav"
    notebook_models: Optional[Dict[str, Any]] = None

@app.get("/")
def root():
    return {
        "service": "CardioAgent-Ops Multi-Agent Orchestrator",
        "status": "online",
        "port": 8002,
        "swagger_ui": "/docs",
        "health_check": "/health",
        "endpoints": {
            "orchestrate": "POST /orchestrate (Run full LangGraph consensus)"
        },
        "description": "Multi-Agent LangGraph Orchestrator coordinating Guardrail Judge, Audio Engine, ESC Guidelines RAG, and 3-LLM Sovereign Consensus."
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "agent-orchestrator",
        "port": 8002,
        "guardrail_ready": True
    }

@app.post("/orchestrate")
async def run_orchestration(req: OrchestrationRequest):
    """
    Executes the full LangGraph pipeline:
    Guardrail Judge -> Audio Engine / Model Registry -> ESC Guidelines RAG -> 3-LLM Sovereign Consensus
    """
    try:
        initial_state = {
            "user_prompt": req.user_prompt,
            "guardrail_verdict": {},
            "audio_path": req.audio_path,
            "audio_results": {},
            "rag_citations": [],
            "ollama_responses": [],
            "mlflow_traceability": {},
            "notebook_models": req.notebook_models or {},
            "final_report": {}
        }
        result = app_graph.invoke(initial_state)
        return {
            "status": "success",
            "result": result
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Orchestration failure: {str(e)}"
        )

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8002"))
    uvicorn.run(app, host="0.0.0.0", port=port)

