"""
Score transactions for failure risk with the trained model.

Usage:
  python src/predict.py                       # scores 10 random sample rows
  python src/predict.py --input new.csv       # scores a CSV of transactions
  python src/predict.py --input new.csv --threshold 0.55 --out scored.csv

The input CSV needs the raw transaction columns (same schema as
data/payments_CLEANED.csv); Transaction_Status / Failure_Reason are ignored if
present. Output adds `failure_probability` and `predicted_failure`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import data_prep as dp

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "model.joblib"
METRICS = ROOT / "reports" / "metrics.json"


def _default_threshold() -> float:
    if METRICS.exists():
        return json.loads(METRICS.read_text())["tuned"]["threshold"]
    return 0.5


def score(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if not MODEL.exists():
        raise SystemExit("No model found. Run `python src/train.py` first.")
    pipe = joblib.load(MODEL)
    X = dp.add_features(dp.clean(df))[dp.CATEGORICAL + dp.NUMERIC]
    proba = pipe.predict_proba(X)[:, 1]
    out = df.copy()
    out["failure_probability"] = proba.round(4)
    out["predicted_failure"] = (proba >= threshold).astype(int)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", help="CSV of transactions to score")
    ap.add_argument("--threshold", type=float, default=_default_threshold())
    ap.add_argument("--out", help="write scored CSV here instead of printing")
    args = ap.parse_args()

    df = pd.read_csv(args.input) if args.input else dp.load_raw().sample(10, random_state=0)
    scored = score(df, args.threshold)

    cols = [c for c in ["Transaction_ID", "Payment_Method", "Bank_Name", "Network_Type",
                        "Transaction_Amount", "Hour", "failure_probability",
                        "predicted_failure"] if c in scored.columns]
    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"Wrote {len(scored)} scored rows -> {args.out} (threshold {args.threshold:.3f})")
    else:
        print(f"Threshold {args.threshold:.3f}\n")
        print(scored[cols].to_string(index=False))


if __name__ == "__main__":
    main()
