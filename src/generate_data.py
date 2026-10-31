"""
Synthetic digital-payment transaction generator.

Produces a realistic Indian digital-payment dataset whose failure patterns match
the ones documented for this project: ~82% success / ~14% failure / ~4% pending,
Net Banking and Wallet least reliable, UPI most reliable, PNB/Yes Bank/Bank of
Baroda worst banks, an evening-peak failure spike, and high-value payments failing
roughly twice as often. No real customer data is used.

The whole pipeline (data_prep -> train) runs on the output of this script, so the
repo is fully reproducible with one command and no external data dependency.
If a real `data/payments_CLEANED.csv` already exists, data_prep uses it instead.

Run:  python src/generate_data.py --rows 11940 --seed 42 --out data/payments_CLEANED.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --- Category vocabularies and relative volume weights ----------------------
PAYMENT_METHODS = {          # share of all transactions
    "UPI": 0.46, "Credit Card": 0.14, "Debit Card": 0.16,
    "Net Banking": 0.10, "Wallet": 0.14,
}
BANKS = {
    "HDFC": 0.19, "ICICI": 0.18, "SBI": 0.22, "Axis": 0.13,
    "Kotak": 0.11, "PNB": 0.08, "Yes Bank": 0.05, "Bank Of Baroda": 0.04,
}
GATEWAYS = ["Razorpay", "Paytm", "PayU", "CCAvenue", "BillDesk"]
DEVICES = {"Mobile": 0.68, "Desktop": 0.22, "Tablet": 0.10}
LOCATIONS = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
             "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Patna"]
MERCHANTS = ["Shopping", "Food Delivery", "Groceries", "Bill Payment",
             "Recharge", "Travel", "Entertainment"]
NETWORKS = {"4G": 0.42, "5G": 0.30, "Wi-Fi": 0.24, "3G": 0.04}

# --- Failure-rate drivers (multiply a base odds; calibrated to the targets) --
METHOD_FAIL = {"UPI": 0.090, "Credit Card": 0.150, "Debit Card": 0.120,
               "Net Banking": 0.260, "Wallet": 0.200}
BANK_MULT = {"HDFC": 0.45, "ICICI": 0.55, "SBI": 0.95, "Axis": 1.10,
             "Kotak": 1.15, "PNB": 2.10, "Yes Bank": 2.25, "Bank Of Baroda": 1.70}
NETWORK_MULT = {"5G": 0.65, "Wi-Fi": 0.80, "4G": 1.00, "3G": 2.30}

# Failure reasons, with the three "fixable infrastructure" causes dominant.
FAILURE_REASONS = {
    "Network Error": 0.20, "Gateway Timeout": 0.17, "Bank Server Down": 0.16,
    "Insufficient Balance": 0.14, "Authentication Failure": 0.11,
    "Technical Error": 0.08, "Incorrect PIN": 0.06,
    "Transaction Limit Exceeded": 0.05, "Not Specified": 0.03,
}

START_DATE = pd.Timestamp("2026-06-01")
END_DATE = pd.Timestamp("2026-08-30")


def _weighted(rng, mapping, n):
    keys = list(mapping)
    p = np.array([mapping[k] for k in keys], float)
    return rng.choice(keys, size=n, p=p / p.sum())


def _amount_band(a: float) -> str:
    if a <= 500:
        return "Low (0-500)"
    if a <= 2000:
        return "Medium (501-2000)"
    if a <= 10000:
        return "High (2001-10000)"
    return "Very High (10000+)"


def generate(rows: int = 11940, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    method = _weighted(rng, PAYMENT_METHODS, rows)
    bank = _weighted(rng, BANKS, rows)
    gateway = rng.choice(GATEWAYS, size=rows)
    device = _weighted(rng, DEVICES, rows)
    location = rng.choice(LOCATIONS, size=rows)
    merchant = rng.choice(MERCHANTS, size=rows)
    network = _weighted(rng, NETWORKS, rows)

    # Hour of day: daytime baseline plus a pronounced evening peak (18-21).
    hour_w = np.array([  # 0..23
        3, 2, 1, 1, 1, 2, 4, 7, 10, 12, 13, 13, 14, 13, 12, 12,
        13, 16, 20, 19, 16, 12, 8, 5], float)
    hour = rng.choice(np.arange(24), size=rows, p=hour_w / hour_w.sum())

    # Amount: log-normal, rupees; a few very-high outliers like the real set.
    amount = np.round(rng.lognormal(mean=6.55, sigma=1.10, size=rows), 2)
    amount = np.clip(amount, 20, 60000)

    # --- Failure probability -------------------------------------------------
    base = np.array([METHOD_FAIL[m] for m in method])
    odds = base / (1 - base)
    odds *= np.array([BANK_MULT[b] for b in bank])
    odds *= np.array([NETWORK_MULT[nt] for nt in network])
    odds *= np.where(np.isin(hour, [18, 19, 20, 21]), 1.90, 1.0)   # evening peak
    odds *= np.where(amount >= 10000, 2.80, np.where(amount >= 2000, 1.40, 1.0))  # high-value
    odds *= np.where(np.isin(gateway, ["CCAvenue", "BillDesk"]), 1.20, 0.90)
    # interactions: weak links compound (fragile rail + bad network / peak load)
    odds *= np.where((method == "Net Banking") & (network == "3G"), 1.5, 1.0)
    odds *= np.where((method == "Wallet") & np.isin(hour, [18, 19, 20, 21]), 1.3, 1.0)
    odds *= 0.82  # global calibration to the documented ~14% overall failure rate
    p_fail = odds / (1 + odds)

    failed = rng.random(rows) < p_fail
    # Pending: a small slice of the non-failed, with slow processing.
    pending = (~failed) & (rng.random(rows) < 0.043)
    status = np.where(failed, "Failed", np.where(pending, "Pending", "Success"))

    # Processing time (seconds): fast success, slow/timeout failures & pending.
    proc = rng.gamma(shape=6.0, scale=0.5, size=rows)            # success ~3s
    proc = np.where(failed, rng.gamma(4.0, 2.6, rows), proc)      # failed ~10s
    proc = np.where(pending, rng.gamma(5.0, 2.4, rows), proc)     # pending ~12s
    proc = np.round(np.clip(proc, 0.3, 30), 2)

    reason = np.where(failed, _weighted(rng, FAILURE_REASONS, rows), "None")

    # Timestamps
    span = (END_DATE - START_DATE).days
    dates = START_DATE + pd.to_timedelta(rng.integers(0, span + 1, rows), "D")
    secs = rng.integers(0, 86400, rows)
    times = pd.to_timedelta(secs, "s")
    tdate = dates.strftime("%Y-%m-%d")
    ttime = (pd.Timestamp("2000-01-01") + times).strftime("%H:%M:%S")

    df = pd.DataFrame({
        "Transaction_ID": [f"TXN{100000 + i}" for i in range(rows)],
        "Transaction_Date": tdate,
        "Transaction_Time": ttime,
        "Customer_ID": [f"CUST{n:04d}" for n in rng.integers(1, 4000, rows)],
        "Transaction_Amount": amount,
        "Payment_Method": method,
        "Bank_Name": bank,
        "Payment_Gateway": gateway,
        "Transaction_Status": status,
        "Failure_Reason": reason,
        "Device_Type": device,
        "Location": location,
        "Processing_Time": proc,
        "Merchant_Category": merchant,
        "Network_Type": network,
        "Hour": hour,
        "Day_Of_Week": pd.to_datetime(dates).day_name(),
        "Amount_Band": [_amount_band(a) for a in amount],
    })
    return df


def _self_check(df: pd.DataFrame) -> None:
    """Assert the generated frame matches the documented shape before saving."""
    assert len(df) > 0 and df.shape[1] == 18, "expected 18 columns"
    assert not df.isna().any().any(), "no missing values expected"
    fail_rate = (df["Transaction_Status"] == "Failed").mean()
    assert 0.11 < fail_rate < 0.17, f"failure rate {fail_rate:.3f} off target ~0.14"
    # UPI must stay more reliable than Net Banking (core documented finding).
    by = df.groupby("Payment_Method")["Transaction_Status"].apply(
        lambda s: (s == "Failed").mean())
    assert by["UPI"] < by["Net Banking"], "UPI should beat Net Banking"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=11940)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/payments_CLEANED.csv")
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    _self_check(df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    fr = (df["Transaction_Status"].value_counts(normalize=True) * 100).round(1)
    print(f"Wrote {len(df):,} rows -> {out}")
    print("Status mix:", {k: f"{v}%" for k, v in fr.items()})


if __name__ == "__main__":
    main()
