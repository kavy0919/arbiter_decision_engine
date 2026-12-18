"""Phase 5: Local and global SHAP explainability for ARBITER decisions."""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features import engineer_features


def explain_single_prediction(
    bundle: Dict[str, Any],
    input_df: pd.DataFrame,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute local SHAP feature attributions for a single credit application."""
    preprocessor = bundle["preprocessor"]
    raw_xgb = bundle["raw_xgb"]
    feature_names = bundle["feature_names"]

    enriched = engineer_features(input_df)
    X_transformed = preprocessor.transform(enriched)

    explainer = shap.TreeExplainer(raw_xgb)
    shap_values = explainer.shap_values(X_transformed)

    # Handle binary SHAP output shapes across shap versions
    if isinstance(shap_values, list):
        row_shap = np.asarray(shap_values[1])[0]
        base_value = float(np.asarray(explainer.expected_value)[1])
    else:
        arr = np.asarray(shap_values)
        row_shap = arr[0] if arr.ndim == 2 else arr[0, :, 1]
        ev = explainer.expected_value
        base_value = float(ev[1] if isinstance(ev, (list, np.ndarray)) and len(np.atleast_1d(ev)) > 1 else np.atleast_1d(ev)[0])

    contributions: List[Dict[str, Any]] = [
        {
            "feature": str(name),
            "shap_value": round(float(val), 4),
            "direction": "increases_risk" if val > 0 else "reduces_risk",
        }
        for name, val in zip(feature_names, row_shap)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    return {
        "base_value_log_odds": round(base_value, 4),
        "top_factors": contributions[:top_k],
    }


def save_global_shap_plot(
    raw_xgb: Any,
    X_transformed: np.ndarray,
    feature_names: List[str],
    output_path: Path,
) -> Path:
    """Generate and save a global SHAP beeswarm summary plot."""
    explainer = shap.TreeExplainer(raw_xgb)
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        features=X_transformed,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path
