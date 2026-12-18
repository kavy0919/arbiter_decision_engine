"""Unit tests for ARBITER Phase 1 feature engineering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest

from src.features import engineer_features


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "credit_amount": [4800.0, 1200.0],
            "duration": [24, 12],
            "existing_credits": [2, 1],
            "num_dependents": [1, 2],
            "installment_rate": [4, 2],
        }
    )


def test_engineer_features_values():
    df = _sample_df()
    out = engineer_features(df)

    assert list(out["monthly_burden"]) == [200.0, 100.0]
    assert list(out["financial_dependence"]) == [3, 3]
    assert list(out["loan_pressure"]) == [19200.0, 2400.0]


def test_engineer_features_does_not_mutate_input():
    df = _sample_df()
    orig_cols = list(df.columns)
    _ = engineer_features(df)
    assert list(df.columns) == orig_cols


def test_engineer_features_rejects_non_positive_duration():
    df = _sample_df()
    df.loc[0, "duration"] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        engineer_features(df)
