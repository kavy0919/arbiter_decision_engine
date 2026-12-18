from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RAW_DATA_PATH = DATA_DIR / "german_credit.csv"
MODEL_BUNDLE_PATH = MODELS_DIR / "arbiter_bundle.joblib"

TARGET_COL = "target"

CATEGORICAL_COLS = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment", "personal_status", "other_parties", "property_magnitude",
    "other_payment_plans", "housing", "job", "own_telephone", "foreign_worker",
]

NUMERICAL_COLS = [
    "credit_amount", "duration", "age",
]

ORDINAL_COLS = [
    "installment_rate", "num_dependents", "residence_since", "existing_credits",
]

ENGINEERED_COLS = [
    "monthly_burden",
    "financial_dependence",
    "loan_pressure",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
COST_FN = 5
COST_FP = 1

# XGBoost hyperparameters (from ARBITER Theory Reference: small careful steps, regularized)
XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 4,
    "gamma": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Threshold sweep range for cost-sensitive decision optimization
THRESHOLD_MIN = 0.10
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.01

# MLflow tracking & registry settings
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').resolve()}"
MLFLOW_EXPERIMENT_NAME = "ARBITER_Credit_Risk"
MLFLOW_MODEL_NAME = "arbiter-credit-risk-model"
