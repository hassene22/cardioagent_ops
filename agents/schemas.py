from pydantic import BaseModel, Field
from typing import List, Optional

class AudioAnalysisOutput(BaseModel):
    condition: str = Field(..., description="Predicted cardiac condition")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bpm: int = Field(..., ge=40, le=200)
    murmur_timing: Optional[str] = "None"
    snr_db: float

class RAGCitation(BaseModel):
    title: str
    category: str
    recommendation_class: str
    level_of_evidence: str
    content: str

class AgentDeliberation(BaseModel):
    agent_role: str
    model_name: str
    findings: List[str]
    diagnosis_concordant: bool

class GuardrailVerdict(BaseModel):
    is_safe: bool = Field(..., description="True if prompt is appropriate and clinically compliant, False if blocked")
    safety_category: str = Field(..., description="Category: safe, prompt_injection, harmful_content, out_of_context, empty_prompt, semantic_rejection")
    reason: str = Field(..., description="Clinical guardrail rationale or blocking cause")
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Evaluated safety risk score between 0 and 1")
    user_prompt: str = Field(default="", description="Original user prompt evaluated")

class FinalCardioReport(BaseModel):
    consensus_diagnosis: str
    confidence_score: float
    esc_class_recommendation: str
    differential_diagnoses: List[str]
    recommended_clinical_steps: List[str]
    mlflow_traceability: Optional[dict] = Field(default=None, description="MLflow run provenance & metrics")
    guardrail_verdict: Optional[GuardrailVerdict] = Field(default=None, description="Guardrail safety check verdict")
    notebook_models_evaluation: Optional[dict] = Field(default=None, description="Cross-model predictions from saved notebook models")
    pydantic_validated: bool = True
