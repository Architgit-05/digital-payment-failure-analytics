"""
Streamlit dashboard for the payment-failure model.

Shows the trained model's metrics and EDA/eval charts, and scores a transaction
live. It reuses the pipeline code directly (no logic is duplicated):
  * generate_data  -> category vocabularies + amount-band rule for the inputs
  * predict.score  -> loads models/model.joblib and returns failure probability
  * reports/metrics.json + reports/figures/*.png -> produced by train.py

Run (from the project root, after `python src/train.py`):
    pip install streamlit
    streamlit run src/dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import generate_data as gd
import predict

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics.json"
FIGURES = ROOT / "reports" / "figures"


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS.read_text()) if METRICS.exists() else {}


def overview(m: dict) -> None:
    ds, tuned = m.get("dataset", {}), m.get("tuned", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", m.get("best_model", "-"))
    c2.metric("Rows modelled", f"{ds.get('rows_modelled', 0):,}")
    c3.metric("Failure rate", f"{ds.get('failure_rate', 0) * 100:.1f}%")
    c4.metric("Tuned threshold", f"{tuned.get('threshold', 0):.3f}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{tuned.get('precision', 0) * 100:.1f}%")
    c2.metric("Recall", f"{tuned.get('recall', 0) * 100:.1f}%")
    c3.metric("F1", f"{tuned.get('f1', 0):.3f}")

    if m.get("models"):
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(m["models"]).T.round(3), width="stretch")
    if m.get("top_features"):
        st.subheader("What drives failure (permutation importance)")
        st.bar_chart(pd.Series(m["top_features"]).sort_values(), horizontal=True)


def charts() -> None:
    pngs = sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []
    if not pngs:
        st.info("No figures yet. Run `python src/train.py` to generate them.")
        return
    cols = st.columns(2)
    for i, png in enumerate(pngs):
        cols[i % 2].image(str(png), caption=png.stem, width="stretch")


def live_scorer(m: dict) -> None:
    st.caption("Enter a payment; the model returns its failure probability.")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Payment method", list(gd.PAYMENT_METHODS))
    bank = c2.selectbox("Bank", list(gd.BANKS))
    gateway = c3.selectbox("Gateway", gd.GATEWAYS)
    network = c1.selectbox("Network", list(gd.NETWORKS))
    device = c2.selectbox("Device", list(gd.DEVICES))
    merchant = c3.selectbox("Merchant category", gd.MERCHANTS)
    location = c1.selectbox("Location", gd.LOCATIONS)
    day = c2.selectbox("Day of week", ["Monday", "Tuesday", "Wednesday", "Thursday",
                                       "Friday", "Saturday", "Sunday"])
    amount = c3.number_input("Amount (INR)", min_value=1.0, value=1500.0, step=100.0)
    hour = st.slider("Hour of day", 0, 23, 19)
    default_thr = m.get("tuned", {}).get("threshold", 0.5)
    threshold = st.slider("Decision threshold", 0.0, 1.0, float(default_thr), 0.01)

    # One raw-schema row; Transaction_Status is a placeholder (predict.score
    # drops it and keeps only the model's feature columns).
    row = pd.DataFrame([{
        "Transaction_Amount": amount, "Hour": hour, "Payment_Method": method,
        "Bank_Name": bank, "Payment_Gateway": gateway, "Device_Type": device,
        "Location": location, "Merchant_Category": merchant, "Network_Type": network,
        "Day_Of_Week": day, "Amount_Band": gd._amount_band(amount),
        "Transaction_Status": "Success",
    }])
    scored = predict.score(row, threshold)
    prob = float(scored["failure_probability"].iloc[0])
    failed = bool(scored["predicted_failure"].iloc[0])

    st.progress(prob, text=f"Failure probability: {prob * 100:.1f}%")
    (st.error if failed else st.success)(
        f"{'LIKELY TO FAIL' if failed else 'likely to succeed'} "
        f"(prob {prob * 100:.1f}% vs threshold {threshold * 100:.0f}%)")


def main() -> None:
    st.set_page_config(page_title="Payment-failure dashboard", page_icon="💳", layout="wide")
    st.title("💳 Digital payment-failure dashboard")
    m = load_metrics()
    if not m:
        st.warning("No metrics found. Run `python src/train.py` first.")
    tab1, tab2, tab3 = st.tabs(["Overview", "Charts", "Live scorer"])
    with tab1:
        overview(m)
    with tab2:
        charts()
    with tab3:
        if not predict.MODEL.exists():
            st.warning("No model found. Run `python src/train.py` first.")
        else:
            live_scorer(m)


if __name__ == "__main__":
    main()
