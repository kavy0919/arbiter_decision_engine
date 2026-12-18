"""Phase 1: Domain-driven feature engineering for ARBITER."""

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the three ARBITER credit-risk features without mutating the input DataFrame.

    Features (all strictly available prior to loan approval — zero data leakage):
      - monthly_burden: credit_amount / duration (monthly repayment pressure)
      - financial_dependence: existing_credits + num_dependents (total obligations)
      - loan_pressure: credit_amount * installment_rate (compounded repayment stress)
    """
    required = {
        "credit_amount",
        "duration",
        "existing_credits",
        "num_dependents",
        "installment_rate",
    }
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for feature engineering: {sorted(missing)}")

    if (df["duration"] <= 0).any():
        raise ValueError("Column 'duration' must be strictly positive (> 0).")

    out = df.copy()
    out["monthly_burden"] = out["credit_amount"] / out["duration"]
    out["financial_dependence"] = out["existing_credits"] + out["num_dependents"]
    out["loan_pressure"] = out["credit_amount"] * out["installment_rate"]
    return out
