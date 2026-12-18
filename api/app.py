"""FastAPI service exposing calibrated credit-risk decisions and SHAP explanations."""

from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import MODEL_BUNDLE_PATH
from src.explain import explain_single_prediction
from src.features import engineer_features

app = FastAPI(
    title="ARBITER Decision Intelligence API",
    description=(
        "Cost-sensitive credit-risk decision engine combining imbalance-corrected XGBoost, "
        "Platt probability calibration, 5:1 asymmetric threshold optimization, and SHAP explanations."
    ),
    version="1.0.0",
)

_BUNDLE = None


def _get_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_BUNDLE_PATH.exists():
            raise RuntimeError(
                f"Model bundle not found at {MODEL_BUNDLE_PATH}. "
                "Run `python main.py train` first."
            )
        _BUNDLE = joblib.load(MODEL_BUNDLE_PATH)
    return _BUNDLE


class CreditApplication(BaseModel):
    checking_status: str = Field("A11", description="Status of existing checking account")
    duration: int = Field(24, gt=0, description="Loan duration in months")
    credit_history: str = Field("A32", description="Credit history code")
    purpose: str = Field("A43", description="Purpose of the loan")
    credit_amount: float = Field(4500.0, gt=0, description="Requested credit amount")
    savings_status: str = Field("A61", description="Savings account / bonds status")
    employment: str = Field("A73", description="Present employment duration")
    installment_rate: int = Field(4, ge=1, le=4, description="Installment rate (% of disposable income)")
    personal_status: str = Field("A93", description="Personal status and sex")
    other_parties: str = Field("A101", description="Other debtors / guarantors")
    residence_since: int = Field(2, ge=1, le=4, description="Years at present residence")
    property_magnitude: str = Field("A121", description="Property ownership category")
    age: int = Field(32, ge=18, le=100, description="Applicant age in years")
    other_payment_plans: str = Field("A143", description="Other installment plans")
    housing: str = Field("A152", description="Housing status")
    existing_credits: int = Field(1, ge=1, description="Number of existing credits at this bank")
    job: str = Field("A173", description="Job qualification level")
    num_dependents: int = Field(1, ge=1, description="Number of dependents")
    own_telephone: str = Field("A192", description="Telephone registration")
    foreign_worker: str = Field("A201", description="Foreign worker indicator")


class ShapFactor(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "reduces_risk"]


class DecisionResponse(BaseModel):
    decision: Literal["APPROVE", "REJECT"]
    calibrated_default_probability: float
    decision_threshold: float
    cost_ratio_fn_to_fp: str
    engineered_features: dict
    top_shap_factors: List[ShapFactor]


@app.get("/health")
def health_check():
    bundle_ready = MODEL_BUNDLE_PATH.exists()
    threshold = None
    if bundle_ready:
        bundle = _get_bundle()
        threshold = bundle["optimal_threshold"]
    return {
        "status": "ok" if bundle_ready else "model_not_trained",
        "model_ready": bundle_ready,
        "optimal_threshold": threshold,
    }


@app.post("/predict", response_model=DecisionResponse)
def predict_credit_risk(application: CreditApplication):
    try:
        bundle = _get_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = application.model_dump() if hasattr(application, "model_dump") else application.dict()
    input_df = pd.DataFrame([payload])
    enriched_df = engineer_features(input_df)

    X_transformed = bundle["preprocessor"].transform(enriched_df)
    prob = float(bundle["calibrated_model"].predict_proba(X_transformed)[:, 1][0])
    threshold = float(bundle["optimal_threshold"])
    decision: Literal["APPROVE", "REJECT"] = "REJECT" if prob >= threshold else "APPROVE"

    explanation = explain_single_prediction(bundle, input_df, top_k=5)

    return DecisionResponse(
        decision=decision,
        calibrated_default_probability=round(prob, 4),
        decision_threshold=round(threshold, 4),
        cost_ratio_fn_to_fp=f"{bundle['cost_fn']}:{bundle['cost_fp']}",
        engineered_features={
            "monthly_burden": round(float(enriched_df["monthly_burden"].iloc[0]), 2),
            "financial_dependence": int(enriched_df["financial_dependence"].iloc[0]),
            "loan_pressure": round(float(enriched_df["loan_pressure"].iloc[0]), 2),
        },
        top_shap_factors=[ShapFactor(**item) for item in explanation["top_factors"]],
    )
