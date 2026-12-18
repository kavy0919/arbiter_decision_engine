"""End-to-end ARBITER training, Platt calibration, threshold tuning, and MLflow logging."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBClassifier

from config import (
    CATEGORICAL_COLS,
    COST_FN,
    COST_FP,
    ENGINEERED_COLS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_BUNDLE_PATH,
    MODELS_DIR,
    NUMERICAL_COLS,
    ORDINAL_COLS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    XGB_PARAMS,
)
from src.explain import save_global_shap_plot
from src.features import engineer_features
from src.loader import load_raw_data, validate_data
from src.utils import compute_business_cost, find_optimal_threshold


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free sklearn ColumnTransformer for ARBITER features."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
            (
                "ord",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ORDINAL_COLS,
            ),
            ("num", "passthrough", NUMERICAL_COLS + ENGINEERED_COLS),
        ],
        remainder="drop",
    )


def _save_calibration_plot(
    y_test: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    output_path: Path,
) -> Path:
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, raw_probs, n_bins=8)
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, cal_probs, n_bins=8)

    plt.figure(figsize=(7, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.plot(prob_pred_raw, prob_true_raw, "o-", label="Raw XGBoost")
    plt.plot(prob_pred_cal, prob_true_cal, "s-", label="Platt Calibrated (Sigmoid)")
    plt.xlabel("Mean Predicted Default Probability")
    plt.ylabel("Observed Default Frequency")
    plt.title("ARBITER Reliability Diagram (Before vs. After Platt Calibration)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def _save_cost_sweep_plot(
    sweep: list,
    optimal_threshold: float,
    output_path: Path,
) -> Path:
    thresholds = [row["threshold"] for row in sweep]
    costs = [row["total_cost"] for row in sweep]

    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, costs, linewidth=2, color="#1f77b4", label="Expected Business Cost")
    plt.axvline(0.5, color="gray", linestyle="--", label="Default Threshold (0.50)")
    plt.axvline(
        optimal_threshold,
        color="#d62728",
        linestyle="-",
        label=f"Optimal Threshold ({optimal_threshold:.2f})",
    )
    plt.xlabel("Decision Threshold (Default Probability)")
    plt.ylabel(f"Total Cost (FN×{COST_FN} + FP×{COST_FP})")
    plt.title("ARBITER Cost-Sensitive Threshold Optimization")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def train_and_log_pipeline(register_model: bool = True) -> Dict[str, Any]:
    """Run all 5 ARBITER phases end-to-end and log the run to MLflow."""
    # Phase 1: Data Foundation
    df = load_raw_data()
    validate_data(df)
    df = engineer_features(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Fit preprocessor strictly on training data (zero data leakage)
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    # Phase 2: Imbalance-Corrected XGBoost (scale_pos_weight computed on y_train ONLY)
    neg_count = int(np.sum(y_train == 0))
    pos_count = int(np.sum(y_train == 1))
    scale_pos_weight = round(neg_count / pos_count, 4)

    xgb_params = {**XGB_PARAMS, "scale_pos_weight": scale_pos_weight}
    raw_xgb = XGBClassifier(**xgb_params)
    raw_xgb.fit(X_train_t, y_train)
    raw_test_probs = raw_xgb.predict_proba(X_test_t)[:, 1]

    # Phase 3: Probability Calibration (Platt Scaling via 5-fold CV on training set)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    calibrated_model = CalibratedClassifierCV(
        estimator=XGBClassifier(**xgb_params),
        method="sigmoid",
        cv=cv,
    )
    calibrated_model.fit(X_train_t, y_train)
    cal_test_probs = calibrated_model.predict_proba(X_test_t)[:, 1]

    # Phase 4: Leak-Free Cost-Sensitive Threshold Tuning on OOF Training Probabilities
    oof_cal_probs = cross_val_predict(
        CalibratedClassifierCV(
            estimator=XGBClassifier(**xgb_params), method="sigmoid", cv=3
        ),
        X_train_t,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    train_tuning = find_optimal_threshold(y_train, oof_cal_probs)
    optimal_threshold = float(train_tuning["optimal_threshold"])

    # Unbiased Evaluation on Held-Out Test Set
    test_default_metrics = compute_business_cost(y_test, (cal_test_probs >= 0.5).astype(int))
    test_optimal_metrics = compute_business_cost(
        y_test, (cal_test_probs >= optimal_threshold).astype(int)
    )
    raw_brier = float(brier_score_loss(y_test, raw_test_probs))
    cal_brier = float(brier_score_loss(y_test, cal_test_probs))
    roc_auc = float(roc_auc_score(y_test, cal_test_probs))
    pr_auc = float(average_precision_score(y_test, cal_test_probs))

    # Phase 5: Diagnostics & SHAP Plots
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cal_plot = _save_calibration_plot(
        y_test, raw_test_probs, cal_test_probs, MODELS_DIR / "calibration_curve.png"
    )
    sweep_plot = _save_cost_sweep_plot(
        train_tuning["sweep"], optimal_threshold, MODELS_DIR / "cost_sweep.png"
    )
    shap_plot = save_global_shap_plot(
        raw_xgb, X_test_t, feature_names, MODELS_DIR / "shap_summary.png"
    )

    bundle = {
        "preprocessor": preprocessor,
        "raw_xgb": raw_xgb,
        "calibrated_model": calibrated_model,
        "optimal_threshold": optimal_threshold,
        "feature_names": feature_names,
        "scale_pos_weight": scale_pos_weight,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "metrics": {
            "test_default_cost": test_default_metrics["total_cost"],
            "test_optimal_cost": test_optimal_metrics["total_cost"],
            "raw_brier_score": round(raw_brier, 4),
            "calibrated_brier_score": round(cal_brier, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
        },
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    # Log Everything to MLflow + Model Registry
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="xgboost-platt-cost-sensitive") as run:
        mlflow.log_params(xgb_params)
        mlflow.log_params(
            {
                "calibration_method": "sigmoid_platt",
                "cost_fn": COST_FN,
                "cost_fp": COST_FP,
                "optimal_threshold": optimal_threshold,
            }
        )
        mlflow.log_metrics(
            {
                "test_default_cost": test_default_metrics["total_cost"],
                "test_optimal_cost": test_optimal_metrics["total_cost"],
                "test_cost_saved": test_default_metrics["total_cost"]
                - test_optimal_metrics["total_cost"],
                "test_fn_optimal": test_optimal_metrics["fn"],
                "test_fp_optimal": test_optimal_metrics["fp"],
                "test_recall_optimal": test_optimal_metrics["recall"],
                "test_precision_optimal": test_optimal_metrics["precision"],
                "raw_brier_score": raw_brier,
                "calibrated_brier_score": cal_brier,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )
        mlflow.log_artifact(str(cal_plot), artifact_path="plots")
        mlflow.log_artifact(str(sweep_plot), artifact_path="plots")
        mlflow.log_artifact(str(shap_plot), artifact_path="plots")
        mlflow.log_artifact(str(MODEL_BUNDLE_PATH), artifact_path="bundle")

        if register_model:
            import inspect
            sig = inspect.signature(mlflow.sklearn.log_model).parameters
            key = "name" if "name" in sig else "artifact_path"
            extra = {key: "calibrated_model"}
            if "skops_trusted_types" in sig:
                extra["skops_trusted_types"] = [
                    "sklearn.calibration._CalibratedClassifier",
                    "sklearn.calibration._SigmoidCalibration",
                    "sklearn.model_selection._split.StratifiedKFold",
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier",
                ]
            mlflow.sklearn.log_model(
                sk_model=calibrated_model,
                registered_model_name=MLFLOW_MODEL_NAME,
                **extra,
            )
        run_id = run.info.run_id

    summary = {
        "mlflow_run_id": run_id,
        "optimal_threshold": optimal_threshold,
        "test_default_metrics": test_default_metrics,
        "test_optimal_metrics": test_optimal_metrics,
        "raw_brier_score": round(raw_brier, 4),
        "calibrated_brier_score": round(cal_brier, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "bundle_path": str(MODEL_BUNDLE_PATH),
    }
    return summary
