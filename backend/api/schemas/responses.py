from pydantic import BaseModel
from typing import List, Dict, Any

class FeatureContribution(BaseModel):
    feature: str
    contribution: float

class EnsembleContributions(BaseModel):
    behavioral_catboost_pct: float
    semantic_bert_pct: float
    structural_gnn_pct: float

class PredictionResponse(BaseModel):
    user_id: str
    prediction: str
    confidence: str
    risk_level: str
    model_contributions: EnsembleContributions
    ensemble_narrative: str
    top_factors: List[FeatureContribution]
    behavioral_summary: str

class HealthResponse(BaseModel):
    status: str
    version: str
    gpu_available: bool
    models_loaded: bool
