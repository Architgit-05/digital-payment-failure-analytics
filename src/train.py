"""
Train and evaluate transaction-failure prediction models, then save the best one.

Pipeline: preprocess -> {Baseline, Logistic Regression, Random Forest,
Gradient Boosting}. Failure is the minority class (~14%), so models use balanced
class weights and are compared on PR-AUC (average precision), not accuracy.
The decision threshold is tuned for best F1 rather than left at 0.5.

Outputs:
  models/model.joblib        best pipeline (preprocess + estimator)
  reports/metrics.json       all metrics, the tuned threshold, dataset summary
  reports/figures/*.png      EDA charts + ROC / PR / confusion-matrix / importance

Run:  python src/train.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

import data_prep as dp

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42
sns.set_theme(style="whitegrid", palette="deep")
FAIL_C, OK_C = "#d1495b", "#2a9d8f"


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def eda_figures(df: pd.DataFrame) -> None:
    """Exploratory charts on the full cleaned dataset (failure % by segment)."""
    df = dp.clean(df)
    is_fail = df["Transaction_Status"].eq("Failed")

    mix = df["Transaction_Status"].value_counts(normalize=True).mul(100)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=mix.index, y=mix.values, ax=ax,
                palette={"Success": OK_C, "Failed": FAIL_C, "Pending": "#e9c46a"})
    ax.set(title="Transaction status mix", ylabel="% of transactions", xlabel="")
    for i, v in enumerate(mix.values):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")
    _save(fig, "eda_status_mix.png")

    def rate_by(col, order_desc=True, rot=0):
        g = df.assign(f=is_fail).groupby(col)["f"].mean().mul(100)
        g = g.sort_values(ascending=not order_desc) if order_desc else g
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=g.index, y=g.values, ax=ax, color=FAIL_C)
        ax.set(title=f"Failure rate by {col.replace('_', ' ').lower()}",
               ylabel="failure %", xlabel="")
        ax.axhline(is_fail.mean() * 100, ls="--", c="grey", lw=1)
        plt.setp(ax.get_xticklabels(), rotation=rot, ha="right" if rot else "center")
        return fig

    _save(rate_by("Payment_Method"), "eda_failure_by_method.png")
    _save(rate_by("Bank_Name", rot=30), "eda_failure_by_bank.png")

    band_order = ["Low (0-500)", "Medium (501-2000)", "High (2001-10000)", "Very High (10000+)"]
    g = df.assign(f=is_fail).groupby("Amount_Band")["f"].mean().mul(100).reindex(band_order)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=g.index, y=g.values, ax=ax, color=FAIL_C)
    ax.set(title="Failure rate by amount band", ylabel="failure %", xlabel="")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "eda_failure_by_amount_band.png")

    g = df.assign(f=is_fail).groupby("Hour")["f"].mean().mul(100)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(x=g.index, y=g.values, marker="o", ax=ax, color=FAIL_C)
    ax.axvspan(18, 21, alpha=0.12, color=FAIL_C, label="evening peak")
    ax.set(title="Failure rate by hour of day", ylabel="failure %", xlabel="hour")
    ax.legend()
    _save(fig, "eda_failure_by_hour.png")


def models():
    pre = dp.build_preprocessor()
    return {
        "Baseline": Pipeline([("pre", pre),
                              ("clf", DummyClassifier(strategy="stratified", random_state=SEED))]),
        "Logistic Regression": Pipeline([("pre", pre),
                              ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Random Forest": Pipeline([("pre", pre),
                              ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                     min_samples_leaf=5, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("pre", pre),
                              ("clf", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                     max_leaf_nodes=31, class_weight="balanced", random_state=SEED))]),
    }


def tune_threshold(y_true, proba):
    """Threshold that maximises F1 on the positive (failed) class."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    # prec/rec are length n+1, thr length n: f1[i] pairs with thr[i]; clamp the
    # extra trailing (prec=1, rec=0) point back onto the last real threshold.
    return float(thr[min(int(np.argmax(f1)), len(thr) - 1)])


def main() -> None:
    matplotlib.use("Agg")  # headless when run as a script; left alone on import
    df = dp.load_raw()
    X, y = dp.make_model_frame(df)
    eda_figures(df)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, pipe in models().items():
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        cv_ap = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=-1)
        results[name] = {
            "roc_auc": roc_auc_score(y_te, proba),
            "pr_auc": average_precision_score(y_te, proba),
            "precision@0.5": precision_score(y_te, pred, zero_division=0),
            "recall@0.5": recall_score(y_te, pred, zero_division=0),
            "f1@0.5": f1_score(y_te, pred, zero_division=0),
            "cv_pr_auc_mean": float(cv_ap.mean()),
            "cv_pr_auc_std": float(cv_ap.std()),
        }
        fitted[name] = pipe
        print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.3f} | "
              f"PR-AUC {results[name]['pr_auc']:.3f} | "
              f"CV PR-AUC {cv_ap.mean():.3f}+/-{cv_ap.std():.3f}")

    best = max((n for n in results if n != "Baseline"),
               key=lambda n: results[n]["pr_auc"])
    best_pipe = fitted[best]
    proba_te = best_pipe.predict_proba(X_te)[:, 1]
    proba_tr = best_pipe.predict_proba(X_tr)[:, 1]
    thr = tune_threshold(y_tr, proba_tr)
    pred_t = (proba_te >= thr).astype(int)
    tuned = {
        "threshold": thr,
        "precision": precision_score(y_te, pred_t, zero_division=0),
        "recall": recall_score(y_te, pred_t, zero_division=0),
        "f1": f1_score(y_te, pred_t, zero_division=0),
    }
    print(f"\nBest model: {best} | tuned threshold {thr:.3f} -> "
          f"recall {tuned['recall']:.3f}, precision {tuned['precision']:.3f}, f1 {tuned['f1']:.3f}")

    # --- figures -------------------------------------------------------------
    comp = pd.DataFrame(results).T[["roc_auc", "pr_auc"]].reset_index(names="model")
    cm = comp.melt("model", var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(cm, x="model", y="score", hue="metric", ax=ax)
    ax.set(title="Model comparison (test set)", ylim=(0, 1), xlabel="")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _save(fig, "model_comparison.png")

    fpr, tpr, _ = roc_curve(y_te, proba_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, color=FAIL_C, lw=2, label=f"{best} (AUC {results[best]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.set(title="ROC curve", xlabel="false positive rate", ylabel="true positive rate")
    ax.legend(loc="lower right")
    _save(fig, "roc_curve.png")

    prec, rec, _ = precision_recall_curve(y_te, proba_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, color=FAIL_C, lw=2, label=f"{best} (AP {results[best]['pr_auc']:.3f})")
    ax.axhline(y_te.mean(), ls="--", c="grey", label=f"baseline ({y_te.mean():.3f})")
    ax.set(title="Precision-Recall curve", xlabel="recall", ylabel="precision")
    ax.legend(loc="upper right")
    _save(fig, "pr_curve.png")

    cmat = confusion_matrix(y_te, pred_t)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(cmat, annot=True, fmt=",d", cmap="Reds", cbar=False, ax=ax,
                xticklabels=["Success", "Failed"], yticklabels=["Success", "Failed"])
    ax.set(title=f"Confusion matrix ({best}, thr {thr:.2f})",
           xlabel="predicted", ylabel="actual")
    _save(fig, "confusion_matrix.png")

    perm = permutation_importance(best_pipe, X_te, y_te, scoring="average_precision",
                                  n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=X_te.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.barplot(x=imp.values[-15:], y=imp.index[-15:], ax=ax, color=FAIL_C)
    ax.set(title=f"Permutation importance ({best})", xlabel="drop in PR-AUC when shuffled", ylabel="")
    _save(fig, "feature_importance.png")

    # --- persist model + metrics --------------------------------------------
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(best_pipe, ROOT / "models" / "model.joblib")
    payload = {
        "dataset": {"rows_modelled": int(len(X)), "failure_rate": float(y.mean()),
                    "n_features": int(X.shape[1])},
        "models": results,
        "best_model": best,
        "tuned": tuned,
        "top_features": imp.sort_values(ascending=False).head(10).round(4).to_dict(),
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved model -> models/model.joblib")
    print(f"Saved metrics -> reports/metrics.json | {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
