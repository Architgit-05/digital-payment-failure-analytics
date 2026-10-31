"""
Load, clean, and feature-engineer the payment dataset for modelling.

Data source priority:
  1. data/payments_CLEANED.csv  (drop your real exported file here to use it)
  2. otherwise generate a faithful synthetic set via generate_data.generate()

Modelling choices that matter:
  * Target is binary `is_failed` (Failed = 1, Success = 0). Pending rows are
    dropped: a pending transaction has not resolved, so it is neither a clean
    success nor a failure to learn from.
  * Leakage columns are removed on purpose. `Failure_Reason` only exists once a
    transaction has already failed, and `Processing_Time` is only known after it
    completes (timeouts inflate it). Including either would let the model "cheat"
    and would be useless for predicting failure at the moment a payment starts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "payments_CLEANED.csv"

# Known leakage / identifier / redundant columns, dropped before modelling.
LEAKAGE = ["Transaction_Status", "Failure_Reason", "Processing_Time"]
IDS = ["Transaction_ID", "Customer_ID", "Transaction_Date", "Transaction_Time"]

CATEGORICAL = ["Payment_Method", "Bank_Name", "Payment_Gateway", "Device_Type",
               "Location", "Merchant_Category", "Network_Type", "Amount_Band",
               "Day_Of_Week"]
NUMERIC = ["Transaction_Amount", "Hour", "log_amount", "hour_sin", "hour_cos",
           "is_evening_peak", "is_high_value", "is_weekend"]


def load_raw() -> pd.DataFrame:
    """Return the cleaned dataset, generating it if no CSV is present."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    from generate_data import generate, _self_check   # local, optional dependency
    df = generate()
    _self_check(df)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Idempotent tidy-up: trim labels, coerce numerics, drop dupes/invalid rows."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    df["Transaction_Amount"] = pd.to_numeric(df["Transaction_Amount"], errors="coerce")
    df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce")
    df = df.drop_duplicates()
    df = df[df["Transaction_Amount"] > 0]
    df = df.dropna(subset=["Transaction_Amount", "Hour", "Transaction_Status"])
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered numeric features used by the models."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["Transaction_Amount"])
    df["hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["is_evening_peak"] = df["Hour"].between(18, 21).astype(int)
    df["is_high_value"] = (df["Transaction_Amount"] >= 10000).astype(int)
    weekend = {"Saturday", "Sunday"}
    df["is_weekend"] = df["Day_Of_Week"].isin(weekend).astype(int)
    return df


def make_model_frame(df: pd.DataFrame):
    """Return (X, y) ready for the pipeline. Drops Pending, leakage and IDs."""
    df = add_features(clean(df))
    df = df[df["Transaction_Status"].isin(["Success", "Failed"])].copy()
    y = (df["Transaction_Status"] == "Failed").astype(int)
    X = df.drop(columns=[c for c in LEAKAGE + IDS if c in df.columns])
    X = X[CATEGORICAL + NUMERIC]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """One-hot the categoricals, standard-scale the numerics."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ],
        remainder="drop",
    )


if __name__ == "__main__":
    X, y = make_model_frame(load_raw())
    print(f"X shape: {X.shape} | failure rate: {y.mean():.3f}")
    print("features:", list(X.columns))
