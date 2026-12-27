"""
A small semantic layer: metric definitions in semantic/payments.yml, compiled
to SQL and run on DuckDB.

Callers ask for metrics and dimensions BY NAME, never with raw SQL:

    import sys; sys.path.insert(0, "src")   # from the project folder
    from semantic import query
    query(["failure_rate", "failed_txns"], by=["bank"], order_by="-failure_rate")
    query(["failure_rate"], by=["network_type"], filters={"payment_method": "UPI"})

Because only names defined in the YAML are accepted, anything that queries
through this layer computes "failure rate" the same way and cannot inject
arbitrary SQL.

CLI:
    python src/semantic.py failure_rate failed_txns --by bank --order failure_rate --desc
    python src/semantic.py --list
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from data_prep import clean, load_raw

SPEC_PATH = Path(__file__).resolve().parents[1] / "semantic" / "payments.yml"


@lru_cache(maxsize=1)
def load_spec(path: Path = SPEC_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.register("transactions", clean(load_raw()))
    return con


def list_definitions() -> dict:
    """Names and descriptions of everything a caller may ask for."""
    spec = load_spec()
    pick = lambda d: {k: v.get("description", "") for k, v in d.items()}
    return {"dimensions": pick(spec["dimensions"]), "measures": pick(spec["measures"])}


def compile_sql(measures: list[str], by: list[str] | None = None,
                filters: dict | None = None, order_by: str | None = None,
                limit: int | None = None) -> tuple[str, list]:
    """Turn a request of names into (sql, params). Raises ValueError on unknown names."""
    spec = load_spec()
    dims, meas = spec["dimensions"], spec["measures"]
    by, filters = by or [], filters or {}

    if not measures:
        raise ValueError("Ask for at least one measure.")
    for name in measures:
        if name not in meas:
            raise ValueError(f"Unknown measure '{name}'. Known: {sorted(meas)}")
    for name in [*by, *filters]:
        if name not in dims:
            raise ValueError(f"Unknown dimension '{name}'. Known: {sorted(dims)}")

    # Inner query: dimensions + every base measure (derived ones reference them by name).
    base = {k: v for k, v in meas.items() if v.get("type") != "derived"}
    inner_cols = [f'{dims[d]["sql"]} AS "{d}"' for d in by]
    inner_cols += [f'{v["sql"]} AS "{k}"' for k, v in base.items()]

    where, params = [], []
    for name, value in filters.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        where.append(f'({dims[name]["sql"]}) IN ({", ".join("?" * len(values))})')
        params.extend(values)

    inner = f"SELECT {', '.join(inner_cols)} FROM transactions"
    if where:
        inner += " WHERE " + " AND ".join(where)
    if by:
        inner += " GROUP BY " + ", ".join(str(i + 1) for i in range(len(by)))

    # Outer query: the requested measures, derived ones computed from base aliases.
    outer_cols = [f'"{d}"' for d in by]
    outer_cols += [f'{meas[m]["sql"]} AS "{m}"' if meas[m].get("type") == "derived"
                   else f'"{m}"' for m in measures]
    sql = f"SELECT {', '.join(outer_cols)} FROM ({inner}) AS base"

    if order_by:
        col = order_by.lstrip("-")
        if col not in [*by, *measures]:
            raise ValueError(f"order_by '{col}' must be one of the requested columns.")
        sql += f' ORDER BY "{col}" {"DESC" if order_by.startswith("-") else "ASC"}'
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return sql, params


def query(measures: list[str], by: list[str] | None = None, filters: dict | None = None,
          order_by: str | None = None, limit: int | None = None) -> pd.DataFrame:
    """Run a semantic request and return a DataFrame."""
    sql, params = compile_sql(measures, by, filters, order_by, limit)
    return _connection().execute(sql, params).df()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Query payment metrics by name.")
    ap.add_argument("measures", nargs="*", help="e.g. failure_rate failed_txns")
    ap.add_argument("--by", nargs="*", default=[], help="dimensions to group by")
    ap.add_argument("--order", help="column to sort by")
    ap.add_argument("--desc", action="store_true", help="sort descending")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sql", action="store_true", help="print the generated SQL too")
    ap.add_argument("--list", action="store_true", help="list available metrics")
    a = ap.parse_args()
    if a.order and a.desc:
        a.order = "-" + a.order

    if a.list or not a.measures:
        for kind, items in list_definitions().items():
            print(f"\n{kind}:")
            for k, d in items.items():
                print(f"  {k:<20} {d}")
    else:
        if a.sql:
            print(compile_sql(a.measures, a.by, None, a.order, a.limit)[0], "\n")
        print(query(a.measures, a.by, order_by=a.order, limit=a.limit).to_string(index=False))
