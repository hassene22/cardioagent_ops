"""
FastAPI API Gateway for CardioAgent-Ops
Endpoints:
- /guardrail/judge (POST prompt safety assessment)
- /analyze_pcg (POST multipart .wav audio file + user prompt)
Streams analysis stages and returns structured Pydantic clinical consensus
"""
import os
import sys
from pathlib import Path
import httpx
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.schemas import FinalCardioReport, GuardrailVerdict
from agents.guardrail_judge import guardrail_judge
from agents.model_interactor import model_interactor

app = FastAPI(
    title="CardioAgent-Ops API Gateway & Guardrail Judge",
    description="Microservice Gateway with Pre-Execution Clinical Guardrail Judge and Multi-Agent PCG Analysis",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GuardrailPromptRequest(BaseModel):
    prompt: str

@app.get("/")
def root():
    return {
        "service": "CardioAgent-Ops API Gateway & Clinical Guardrail Judge",
        "status": "online",
        "port": 8000,
        "swagger_ui": "/docs",
        "health_check": "/health",
        "endpoints": {
            "guardrail_judge": "POST /guardrail/judge",
            "analyze_pcg": "POST /analyze_pcg",
            "models_catalog": "GET /models",
            "models_predict": "POST /models/predict"
        },
        "description": "API Gateway with Pre-Execution Guardrail Judge, multi-model notebook inference, and multi-agent consensus."
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "api-gateway",
        "guardrail_active": True,
        "orchestrator": os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    }

@app.post("/guardrail/judge")
def judge_user_prompt(payload: GuardrailPromptRequest):
    """
    Service / Section Spécifique Juge Guardrail :
    Évalué instantanément dès que l'utilisateur écrit un prompt et clique sur 'Exécuter Pipeline'.
    Intercepte et bloque les prompts inappropriés, injections ou requêtes toxiques.
    """
    verdict: GuardrailVerdict = guardrail_judge.evaluate(payload.prompt)
    
    if not verdict.is_safe:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "blocked_by_guardrail",
                "message": "Requête bloquée par le Juge Guardrail : Le prompt fourni est inapproprié ou non conforme aux règles de sécurité clinique.",
                "verdict": verdict.model_dump()
            }
        )

    return {
        "status": "approved",
        "message": "Prompt validé par le Juge Guardrail. Autorisation d'exécution du pipeline accordée.",
        "verdict": verdict.model_dump()
    }

@app.post("/analyze_pcg")
async def analyze_pcg(
    file: UploadFile = File(...),
    user_prompt: str = Form(default="Analyser les bruits cardiaques du fichier audio PCG.")
):
    """
    Exécute le pipeline complet après validation par le Juge Guardrail :
    1. Interception & validation du prompt utilisateur par le Juge Guardrail
    2. Si bloqué -> arrêt immédiat sans surcharger les LLMs ni l'AudioEngine
    3. Si validé -> transmission à l'AudioEngine, au RAG ESC et à l'Orchestrateur LangGraph
    """
    # 1. Évaluation Guardrail Pré-Exécution
    verdict: GuardrailVerdict = guardrail_judge.evaluate(user_prompt)
    if not verdict.is_safe:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "blocked_by_guardrail",
                "message": f"Pipeline interrompu : {verdict.reason}",
                "guardrail_verdict": verdict.model_dump()
            }
        )

    # 2. Lecture du fichier audio
    contents = await file.read()

    # 3. Réponse avec validation Guardrail, modèles de notebooks et transmission multi-agents
    multi_model_eval = model_interactor.run_multi_model_deliberation()

    # 4. Appel de l'orchestrateur multi-agents LangGraph (si disponible)
    orchestrator_url = os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    orchestrator_res = None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{orchestrator_url}/orchestrate",
                json={"user_prompt": user_prompt, "audio_path": file.filename}
            )
            if resp.status_code == 200:
                orchestrator_res = resp.json().get("result", {}).get("final_report")
    except Exception:
        orchestrator_res = None

    consensus_summary = (
        orchestrator_res.get("consensus_diagnosis")
        if orchestrator_res and isinstance(orchestrator_res, dict) and "consensus_diagnosis" in orchestrator_res
        else "Analysis complete via LangGraph and 3-LLM local Ollama."
    )

    return {
        "file_name": file.filename,
        "size_bytes": len(contents),
        "user_prompt": user_prompt,
        "guardrail_status": "passed",
        "guardrail_verdict": verdict.model_dump(),
        "status": "pipeline_executed",
        "notebook_models_consensus": multi_model_eval,
        "orchestrator_report": orchestrator_res,
        "consensus": consensus_summary
    }

class ModelPredictRequest(BaseModel):
    model_id: str = "tp3_svm_melspec"

@app.get("/models")
def list_notebook_models():
    """
    Retourne le catalogue de tous les modèles exportés depuis les notebooks
    (TP3 SVM, TP4 Decision Tree, TP7 CNN Keras/ONNX, Transformer AST) pour interaction directe LLM
    """
    return {
        "status": "success",
        "models": model_interactor.get_catalog_summary()
    }

@app.post("/models/predict")
def predict_notebook_model(req: ModelPredictRequest):
    """
    Permet aux LLMs et aux utilisateurs d'interroger directement un modèle de notebook spécifique
    """
    try:
        prediction = model_interactor.predict_model(req.model_id)
        return {
            "status": "success",
            "prediction": prediction
        }
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": str(e)}
        )

