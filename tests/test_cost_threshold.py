"""Unit tests for ARBITER Phase 4 asymmetric cost matrix and threshold optimization."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.utils import compute_business_cost, find_optimal_threshold


def test_compute_business_cost_matches_theory_reference():
    # Matches ARBITER_Theory_Reference.docx: 21 FN (cost 5 each) + 29 FP (cost 1 each) = 134
    y_true = np.array([1] * 21 + [0] * 29 + [1] * 39 + [0] * 111)
    y_pred = np.array([0] * 21 + [1] * 29 + [1] * 39 + [0] * 111)

    result = compute_business_cost(y_true, y_pred, cost_fn=5, cost_fp=1)
    assert result["fn"] == 21
    assert result["fp"] == 29
    assert result["total_cost"] == 134


def test_find_optimal_threshold_beats_default():
    # When FN costs 5x FP, optimal threshold should be strictly below 0.50
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.15, 0.20, 0.35, 0.40, 0.30, 0.38, 0.45, 0.65, 0.80])

    res = find_optimal_threshold(y_true, y_prob, cost_fn=5, cost_fp=1)
    assert res["optimal_threshold"] < 0.50
    assert res["optimal_metrics"]["total_cost"] <= res["default_metrics"]["total_cost"]
