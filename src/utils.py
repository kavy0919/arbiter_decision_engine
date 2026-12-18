"""Phase 4: Cost-sensitive evaluation and decision threshold optimization."""

from typing import Dict, List
import numpy as np

from config import COST_FN, COST_FP, THRESHOLD_MAX, THRESHOLD_MIN, THRESHOLD_STEP


def compute_business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: int = COST_FN,
    cost_fp: int = COST_FP,
) -> Dict[str, float]:
    """Compute confusion matrix counts, asymmetric business cost, and classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

    total_cost = int(fn * cost_fn + fp * cost_fp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true_arr) if len(y_true_arr) > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "total_cost": total_cost,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: int = COST_FN,
    cost_fp: int = COST_FP,
    min_t: float = THRESHOLD_MIN,
    max_t: float = THRESHOLD_MAX,
    step: float = THRESHOLD_STEP,
) -> Dict[str, object]:
    """Sweep probability thresholds to minimize asymmetric business cost (FN*5 + FP*1)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    thresholds = np.round(np.arange(min_t, max_t + step / 2, step), 4)
    sweep: List[Dict[str, float]] = []

    best_threshold = 0.5
    best_metrics: Dict[str, float] = {}
    min_cost = float("inf")

    for t in thresholds:
        preds = (y_prob_arr >= t).astype(int)
        metrics = compute_business_cost(y_true_arr, preds, cost_fn=cost_fn, cost_fp=cost_fp)
        sweep.append({"threshold": float(t), "total_cost": metrics["total_cost"]})
        if metrics["total_cost"] < min_cost:
            min_cost = metrics["total_cost"]
            best_threshold = float(t)
            best_metrics = metrics

    default_metrics = compute_business_cost(
        y_true_arr, (y_prob_arr >= 0.5).astype(int), cost_fn=cost_fn, cost_fp=cost_fp
    )
    default_cost = default_metrics["total_cost"]
    cost_reduction = default_cost - int(min_cost)
    cost_reduction_pct = (cost_reduction / default_cost * 100.0) if default_cost > 0 else 0.0

    return {
        "optimal_threshold": best_threshold,
        "optimal_metrics": best_metrics,
        "default_metrics": default_metrics,
        "cost_reduction": int(cost_reduction),
        "cost_reduction_pct": round(cost_reduction_pct, 2),
        "sweep": sweep,
    }
