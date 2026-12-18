"""Download the UCI Statlog German Credit dataset into data/german_credit.csv."""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from config import DATA_DIR, RAW_DATA_PATH
from src.loader import COLUMNS

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)


def download_german_credit() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = DATA_DIR / "german.data"
    print(f"Downloading UCI German Credit dataset from {UCI_URL} ...")
    urllib.request.urlretrieve(UCI_URL, tmp_path)

    df = pd.read_csv(tmp_path, sep=r"\s+", header=None, names=COLUMNS)
    df.to_csv(RAW_DATA_PATH, index=False)
    tmp_path.unlink(missing_ok=True)
    print(f"Saved {df.shape[0]} rows x {df.shape[1]} columns to {RAW_DATA_PATH}")
    return RAW_DATA_PATH


if __name__ == "__main__":
    download_german_credit()
