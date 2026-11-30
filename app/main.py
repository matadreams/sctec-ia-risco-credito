from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request

from app.schemas import CreditApplication, PredictionResponse
from src.features import add_features, clean_invalid_domain_values

MODEL_PATH = Path(__file__).resolve().parents[1] / "models/credit_risk_pipeline.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = joblib.load(MODEL_PATH)
    yield
    app.state.artifact = None


app = FastAPI(
    title="Credit Risk API",
    version="1.0.0",
    description="API de classificação de risco de inadimplência para solicitações de crédito.",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict:
    loaded = getattr(request.app.state, "artifact", None) is not None
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CreditApplication, request: Request) -> PredictionResponse:
    artifact = request.app.state.artifact
    row = pd.DataFrame([payload.model_dump()])
    row = clean_invalid_domain_values(row)
    row = add_features(row)
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    classification = int(probability >= threshold)
    if classification:
        risk_level = "alto"
        action = "não aprovar automaticamente; encaminhar para análise de risco"
    else:
        risk_level = "baixo ou moderado"
        action = "seguir para análise de crédito e políticas internas"
    return PredictionResponse(
        probability_default=round(probability, 6),
        classification=classification,
        risk_level=risk_level,
        recommended_action=action,
        threshold_used=threshold,
    )
