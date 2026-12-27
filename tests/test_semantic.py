"""Checks that the semantic layer agrees with the model's numbers and refuses bad input.

Run:  python tests/test_semantic.py      (or: pytest tests/)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic import compile_sql, query  # noqa: E402


def test_failure_rate_matches_model_metrics():
    expected = json.loads((ROOT / "reports" / "metrics.json").read_text())["dataset"]["failure_rate"]
    got = query(["failure_rate"])["failure_rate"].iloc[0]
    assert abs(got - expected) < 1e-9, (got, expected)


def test_group_totals_add_up():
    overall = query(["failed_txns", "total_txns"]).iloc[0]
    by_bank = query(["failed_txns", "total_txns"], by=["bank"])
    assert by_bank["failed_txns"].sum() == overall["failed_txns"]
    assert by_bank["total_txns"].sum() == overall["total_txns"]


def test_filter_matches_group():
    upi = query(["failure_rate"], filters={"payment_method": "UPI"})["failure_rate"].iloc[0]
    grouped = query(["failure_rate"], by=["payment_method"]).set_index("payment_method")
    assert abs(upi - grouped.loc["UPI", "failure_rate"]) < 1e-12


def test_boolean_dimension_filters():
    total = query(["total_txns"])["total_txns"].iloc[0]
    for dim in ("is_evening_peak", "is_high_value"):
        split = [query(["total_txns"], filters={dim: flag})["total_txns"].iloc[0]
                 for flag in (True, False)]
        assert sum(split) == total, (dim, split, total)


def test_unknown_names_and_injection_are_rejected():
    for bad in (dict(measures=["revenue"]),
                dict(measures=["failure_rate"], by=["Bank_Name; DROP TABLE transactions"]),
                dict(measures=["failure_rate"], order_by="-bank")):
        try:
            compile_sql(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad request: {bad}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
