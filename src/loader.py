import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from config import RAW_DATA_PATH, TARGET_COL

COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment", "installment_rate",
    "personal_status", "other_parties", "residence_since", "property_magnitude",
    "age", "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "target",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the German Credit dataset and map target {1: 0 (safe), 2: 1 (default)}."""
    if not path.exists() or path.stat().st_size < 100:
        raise FileNotFoundError(
            f"Dataset at {path} is missing or empty. "
            "Run `python scripts/download_data.py` to fetch the UCI German Credit dataset."
        )

    df = pd.read_csv(path)
    # Handle headerless UCI german.data format if needed
    if list(df.columns) != COLUMNS and df.shape[1] == 21:
        df = pd.read_csv(path, header=None, names=COLUMNS)
    elif df.shape[1] == 1:
        df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)

    if set(df[TARGET_COL].unique()) == {1, 2}:
        df[TARGET_COL] = df[TARGET_COL].map({1: 0, 2: 1})
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Validate dataset dimensions, non-empty columns, and binary target encoding."""
    if df.shape != (1000, 21):
        raise ValueError(f"Expected shape (1000, 21), got {df.shape}")
    if df.isnull().all().any():
        raise ValueError("One or more columns are completely empty")
    if set(df[TARGET_COL].unique()) != {0, 1}:
        raise ValueError(f"Unexpected target values: {df[TARGET_COL].unique()}")


if __name__ == "__main__":
    df = load_raw_data()
    validate_data(df)
    print(f"Data loaded successfully. Shape: {df.shape}")
    print(df[TARGET_COL].value_counts())
