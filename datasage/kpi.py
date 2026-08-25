"""
kpi.py
------
KPI computation, plus the pandas cross-check that guards against SQL mistakes.

The interesting function here is `verify_against_pandas`. It recomputes a metric
from raw rows using pandas and compares the result to what SQL returned. If they
disagree, something is wrong -- a bad join, a filter that silently dropped rows,
or a metric expression that does not mean what the registry claims.

This is the same idea as a reconciliation control in finance: compute the number
twice by different routes and refuse to publish if they disagree. It is also what
lets the eval harness score SQL correctness without hand-labelling every answer.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from .registry import Metric, MetricRegistry, format_value


@dataclass
class KPIResult:
    """One computed KPI with its formatted display value."""

    key: str
    label: str
    value: float
    formatted: str
    period: str = ""
    prior_value: Optional[float] = None
    delta: Optional[float] = None
    delta_pct: Optional[float] = None


def compute_kpi(fact: pd.DataFrame, metric: Metric) -> float:
    """
    Compute one metric from raw fact rows using pandas.

    Deliberately mirrors the registry's SQL expression rather than calling SQL.
    That independence is the whole point: two implementations that agree give real
    confidence, two calls to the same implementation give none.
    """
    if fact.empty:
        return 0.0

    if metric.key == "net_revenue":
        return float(fact["line_revenue"].sum())
    if metric.key == "gross_profit":
        return float(fact["line_gross_profit"].sum())
    if metric.key == "order_count":
        return float(fact["order_id"].nunique())
    if metric.key == "units_sold":
        return float(fact["quantity"].sum())
    if metric.key == "active_customers":
        return float(fact["customer_id"].nunique())
    if metric.key == "aov":
        orders = fact["order_id"].nunique()
        return float(fact["line_revenue"].sum() / orders) if orders else 0.0
    if metric.key == "avg_discount":
        list_value = (fact["list_price"] * fact["quantity"]).sum()
        disc_value = (fact["list_price"] * fact["quantity"] * fact["discount_pct"]).sum()
        return float(disc_value / list_value) if list_value else 0.0
    if metric.key == "gross_margin_pct":
        rev = fact["line_revenue"].sum()
        return float(fact["line_gross_profit"].sum() / rev) if rev else 0.0
    if metric.key == "return_rate":
        return float(fact["is_return"].sum() / len(fact)) if len(fact) else 0.0

    raise NotImplementedError(f"No pandas implementation for metric '{metric.key}'")


def kpi_summary(
    fact: pd.DataFrame,
    registry: MetricRegistry,
    period_col: str = "order_quarter",
    current_period: Optional[str] = None,
    prior_period: Optional[str] = None,
    keys: Optional[List[str]] = None,
) -> List[KPIResult]:
    """Compute a headline KPI strip, with prior-period comparison where available."""
    keys = keys or ["net_revenue", "gross_margin_pct", "order_count", "aov", "avg_discount"]
    results: List[KPIResult] = []

    current = fact[fact[period_col] == current_period] if current_period else fact
    prior = fact[fact[period_col] == prior_period] if prior_period else pd.DataFrame()

    for key in keys:
        metric = registry.get(key)
        if metric is None:
            continue
        value = compute_kpi(current, metric)
        prior_value = compute_kpi(prior, metric) if not prior.empty else None

        delta = (value - prior_value) if prior_value is not None else None
        # Guard the ratio: a zero prior period makes percentage change undefined,
        # not infinite.
        delta_pct = (delta / prior_value) if (prior_value not in (None, 0)) else None

        results.append(
            KPIResult(
                key=key,
                label=metric.label,
                value=value,
                formatted=format_value(value, metric.fmt),
                period=current_period or "all",
                prior_value=prior_value,
                delta=delta,
                delta_pct=delta_pct,
            )
        )
    return results


def verify_against_pandas(
    sql_result: pd.DataFrame,
    fact: pd.DataFrame,
    metric: Metric,
    tolerance: float = 0.005,
) -> Dict:
    """
    Recompute a single-value metric in pandas and compare it to the SQL answer.

    Returns a dict with `agrees`, both values, and the relative difference.
    Only applies when the SQL returned exactly one number -- for grouped results
    the eval harness does the row-by-row comparison instead.
    """
    if sql_result is None or sql_result.empty:
        return {"applicable": False, "reason": "SQL returned no rows."}

    numeric_cols = sql_result.select_dtypes("number").columns
    if len(sql_result) != 1 or len(numeric_cols) != 1:
        return {"applicable": False, "reason": "Not a single-value result."}

    sql_value = float(sql_result[numeric_cols[0]].iloc[0])
    try:
        pandas_value = compute_kpi(fact, metric)
    except NotImplementedError as e:
        return {"applicable": False, "reason": str(e)}

    denom = max(abs(pandas_value), 1e-9)
    rel_diff = abs(sql_value - pandas_value) / denom
    return {
        "applicable": True,
        "agrees": bool(rel_diff <= tolerance),
        "sql_value": sql_value,
        "pandas_value": pandas_value,
        "relative_difference": rel_diff,
    }
