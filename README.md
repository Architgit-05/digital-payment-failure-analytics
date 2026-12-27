# Digital Payment Failure & Transaction Reliability Analytics

Predicting and explaining **why digital payments fail**, from transaction
attributes alone — an end-to-end data-science project on a realistic Indian
digital-payment dataset (~12,000 transactions). It combines exploratory
analysis of *where / when / why* payments fail with a **machine-learning model
that flags high-risk transactions before they complete**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

---

## TL;DR — results

| | Value |
|---|---|
| Rows modelled (Success vs Failed) | **11,504** |
| Failure rate (minority class) | **13.9%** |
| Best model | **Logistic Regression** |
| ROC-AUC (test) | **0.70** |
| PR-AUC / Average Precision (test) | **0.33** — vs 0.14 base rate (**2.4× lift**) |
| Recall at tuned threshold | **52.5%** of failures caught |
| Top risk drivers | **Bank, Payment Method, Network Type, evening peak, amount** |

The model turns a transaction's attributes into a failure probability, so the
riskiest payments can be retried, re-routed, or flagged *before* the customer
sees an error.

---

## What's in the data

A failure rate is always read **as a percentage next to volume**, so a
high-traffic bank or method is never unfairly blamed.

| Segment | Finding |
|---|---|
| Overall | ~82% success · ~14% failed · ~4% pending |
| Payment method | **Net Banking (~26%) and Wallets (~20%)** least reliable; **UPI (~9%)** most reliable |
| Bank | **Yes Bank, PNB, Bank of Baroda** worst; **HDFC, ICICI** best |
| Network | **3G** transactions fail far more than 5G / Wi-Fi |
| Time of day | failures **spike in the 6–9pm evening peak** (load-related) |
| Amount | **high-value payments (₹10k+) fail roughly twice as often** |

| Failure rate by bank | Failure rate by hour |
|---|---|
| ![by bank](reports/figures/eda_failure_by_bank.png) | ![by hour](reports/figures/eda_failure_by_hour.png) |

| Failure rate by payment method | Failure rate by amount band |
|---|---|
| ![by method](reports/figures/eda_failure_by_method.png) | ![by amount](reports/figures/eda_failure_by_amount_band.png) |

---

## The model

**Task.** Binary classification: will a transaction **fail**? Pending rows are
excluded (they haven't resolved), leaving a clean Success-vs-Failed target.

**No leakage.** Two columns are deliberately dropped because they only exist
*after* a transaction resolves and would let the model cheat:
`Failure_Reason` (present only on failures) and `Processing_Time` (timeouts
inflate it). The model therefore predicts failure from information available at
the moment a payment is initiated.

**Imbalance-aware.** Failure is ~14% of rows, so models use balanced class
weights and are compared on **PR-AUC**, not accuracy. The decision threshold is
tuned for best F1 rather than left at 0.5.

**Models compared:** a stratified baseline, Logistic Regression, Random Forest,
and Gradient Boosting (scikit-learn `HistGradientBoosting`), each in a single
preprocessing + estimator `Pipeline`.

| Model comparison | ROC curve | Precision–Recall |
|---|---|---|
| ![compare](reports/figures/model_comparison.png) | ![roc](reports/figures/roc_curve.png) | ![pr](reports/figures/pr_curve.png) |

**Why Logistic Regression wins here.** Failure risk in this data is
*multiplicative in the odds* (each weak link — fragile bank, 3G, peak load —
compounds the chance of failure). That is exactly the functional form a linear
logistic model represents, so it edges out the tree ensembles while staying
fully interpretable.

| Confusion matrix (tuned threshold) | What drives failure |
|---|---|
| ![cm](reports/figures/confusion_matrix.png) | ![importance](reports/figures/feature_importance.png) |

Permutation importance ranks **Bank → Payment Method → Network Type → evening
peak → amount band** as the real drivers — the same story the EDA tells, now
quantified.

---

## Project structure

```
payment-failure-prediction/
├── data/
│   ├── README.md              # schema + data source notes
│   └── payments_CLEANED.csv   # generated on first run (git-ignored)
├── src/
│   ├── generate_data.py       # reproducible synthetic data generator
│   ├── data_prep.py           # load / clean / feature-engineer (+ leakage control)
│   ├── train.py               # train, evaluate, tune threshold, save model + figures
│   ├── predict.py             # score new transactions with the saved model
│   └── semantic.py            # semantic layer: YAML metrics -> SQL on DuckDB
├── semantic/
│   └── payments.yml           # single source of truth for metrics + dimensions
├── tests/
│   └── test_semantic.py       # semantic layer agrees with metrics.json
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # the analysis as a readable narrative
├── reports/
│   ├── metrics.json           # all metrics + tuned threshold
│   └── figures/               # EDA + model charts (committed, render on GitHub)
├── models/                    # saved pipeline (git-ignored, recreated by train.py)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. generate the dataset (or drop your own data/payments_CLEANED.csv)
python src/generate_data.py

# 3. train, evaluate, and save the model + all figures
python src/train.py

# 4. score transactions
python src/predict.py                     # 10 random samples
python src/predict.py --input new.csv --out scored.csv
```

`src/train.py` writes `models/model.joblib`, `reports/metrics.json`, and every
chart in `reports/figures/`. The whole thing runs in well under a minute on a
laptop, with no data download.

---

## Semantic layer

Business metrics are defined **once** in [`semantic/payments.yml`](semantic/payments.yml)
(failure rate, failed value in INR, pending rate, ...) together with the
dimensions you can slice them by (bank, payment method, network, evening peak,
...). [`src/semantic.py`](src/semantic.py) compiles a request made of those
names into SQL and runs it on **DuckDB**, so anything that queries through the
layer computes "failure rate" the same way. The existing charts, notebook and
dashboard do not use it yet.

```bash
python src/semantic.py --list                 # what can I ask for?
python src/semantic.py failure_rate failed_amount_inr --by bank --order failure_rate --desc
python src/semantic.py failure_rate --by network_type is_evening_peak --sql
```

```python
import sys; sys.path.insert(0, "src")   # run from the project folder
from semantic import query
query(["failure_rate", "failed_txns"], by=["bank"], order_by="-failure_rate")
query(["failure_rate"], by=["network_type"], filters={"payment_method": "UPI"})
```

| bank | failure_rate | failed_txns | failed_amount_inr |
|---|---|---|---|
| Yes Bank | 27.4% | 166 | ₹2.46 L |
| PNB | 25.5% | 237 | ₹3.50 L |
| ... | | | |
| HDFC | 7.2% | 155 | ₹2.22 L |

Only names defined in the YAML are accepted and filter values are passed as
query parameters, so callers cannot inject SQL. `tests/test_semantic.py` checks
that the layer's overall failure rate equals the one in `reports/metrics.json`.

---

## Tech stack

**Python** · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer,
LogisticRegression, RandomForest, HistGradientBoosting, permutation importance)
· Matplotlib · seaborn · joblib.

## Notes

The dataset is synthetic and contains no real customer data; it is generated to
mirror realistic digital-payment failure patterns so the project is fully
reproducible. See [`data/README.md`](data/README.md) to use your own data.

## License

MIT — see [LICENSE](LICENSE).
