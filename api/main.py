import json
from pathlib import Path
from typing import Literal
import shap
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
pipeline = joblib.load(ROOT / "models" / "model.joblib")
metrics = json.loads((ROOT / "models" / "metrics.json").read_text())

preprocessor = pipeline.named_steps["preprocessor"]
explainer = shap.LinearExplainer(
    pipeline.named_steps["model"],
    joblib.load(ROOT / "models" / "background.joblib"),
)
app = FastAPI(title="Heart Disease Predictor API")


class Patient(BaseModel):
    age: int = Field(ge=18, le=100)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: int = Field(ge=80, le=220)
    chol: int = Field(ge=100, le=600)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: int = Field(ge=60, le=220)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0, le=7)
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[3, 6, 7]


def top_reasons(row, n=3):
    pushes = explainer(preprocessor.transform(row)).values[0]
    totals = {}
    for name, push in zip(preprocessor.get_feature_names_out(), pushes):
        feature = name.split("__")[1].split("_")[0]    # "cat__thal_7.0" -> "thal"
        totals[feature] = totals.get(feature, 0) + push
    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return [
        {"feature": feature, "effect": "raises" if push > 0 else "lowers", "push": round(float(push), 2)}
        for feature, push in ranked[:n]
    ]

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient):
    row = pd.DataFrame([patient.model_dump()])
    probability = float(pipeline.predict_proba(row)[0, 1])
    return {
        "probability": round(probability, 3),
        "high_risk": probability >= metrics["threshold"],
        "reasons": top_reasons(row),
    }


@app.get("/model-info")
def model_info():
    return {
        "model": type(pipeline.named_steps["model"]).__name__,
        "features": list(Patient.model_fields),
        "test_metrics": metrics,
    }