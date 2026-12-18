# ARBITER — AI-Powered Credit Risk Decision Intelligence System

ARBITER goes beyond standard default classification ("will this loan default?") to **decision intelligence** ("given calibrated default probability and a 5:1 asymmetric business cost matrix, should we **APPROVE** or **REJECT**?").

## Architecture

```mermaid
flowchart LR
    A[UCI German Credit CSV] --> B[Phase 1: Validation & Feature Engineering]
    B --> C[ColumnTransformer: OneHot + Ordinal + Passthrough]
    C --> D[Phase 2: Imbalance-Corrected XGBoost]
    D --> E[Phase 3: Platt Calibration CV]
    E --> F[Phase 4: 5:1 Cost-Sensitive Threshold Optimizer]
    F --> G[MLflow Tracking & Model Registry]
    F --> H[Phase 5: SHAP TreeExplainer]
    G --> I[FastAPI /predict Endpoint]
    H --> I
```

## Five-Phase Pipeline

1. **Data Foundation (`src/loader.py`, `src/features.py`):** Validates the 1,000 × 21 UCI German Credit dataset and engineers three leak-free domain features: `monthly_burden`, `financial_dependence`, and `loan_pressure`.
2. **XGBoost Engine (`src/pipeline.py`):** Trains a regularized XGBoost classifier (`learning_rate=0.05`, `n_estimators=500`, `gamma=0.1`) with `scale_pos_weight` computed strictly on `y_train`.
3. **Probability Calibration (`src/pipeline.py`):** Applies 5-fold Platt scaling (`CalibratedClassifierCV(method="sigmoid")`) and logs before/after Brier scores and reliability diagrams.
4. **Cost-Sensitive Thresholding (`src/utils.py`):** Sweeps thresholds (`0.10`–`0.90`) on out-of-fold calibrated probabilities to minimize `Total Cost = 5 × FN + 1 × FP`.
5. **Explainability & Serving (`src/explain.py`, `api/app.py`):** Logs all runs/artifacts to **MLflow Model Registry** and serves real-time `APPROVE`/`REJECT` decisions with top-5 local **SHAP** drivers via **FastAPI**.

## Verified Held-Out Test Results (UCI German Credit)

| Metric | Default Threshold (`0.50`) | Optimal Threshold (`0.15`) | Impact |
| :--- | :---: | :---: | :--- |
| **Total Business Cost (`5×FN + 1×FP`)** | 173 | **116** | **−32.9% cost reduction** |
| **Missed Defaults (FN)** | 31 | **5** | **−83.9% fewer missed defaults** |
| **Default Recall** | 48.3% | **91.7%** | Catches 55 of 60 defaults |
| **Brier Score (Calibration)** | 0.1792 *(raw)* | **0.1643** *(Platt)* | Improved probability calibration |
| **ROC-AUC / PR-AUC** | — | **0.7762 / 0.6379** | Strong ranking separation |

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Fetch the UCI German Credit dataset into data/german_credit.csv
python scripts/download_data.py

# 3. Run unit tests
pytest -v

# 4. Train all 5 phases & log to MLflow
python main.py train

# 5. Inspect experiments in MLflow UI (optional)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 6. Start the FastAPI inference server (Swagger docs at http://localhost:8000/docs)
python main.py serve
```

## Example `/predict` Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "checking_status": "A11",
    "duration": 24,
    "credit_history": "A32",
    "purpose": "A43",
    "credit_amount": 4500,
    "savings_status": "A61",
    "employment": "A73",
    "installment_rate": 4,
    "personal_status": "A93",
    "other_parties": "A101",
    "residence_since": 2,
    "property_magnitude": "A121",
    "age": 32,
    "other_payment_plans": "A143",
    "housing": "A152",
    "existing_credits": 1,
    "job": "A173",
    "num_dependents": 1,
    "own_telephone": "A192",
    "foreign_worker": "A201"
  }'
```
