"""
clean.py
--------
Turns the dirty raw files into analysis-ready tables.

The important design choice here: every cleaning action appends a row to a
CleaningReport. Silent cleaning is how analysts ship wrong numbers. If someone
asks "why is your revenue 3% lower than the finance team's?", the report answers it.

Each function below fixes exactly one class of problem, and each maps to a
corruption injected in data/generate_data.py.
"""

from dataclasses import dataclass, field
from typing import List, Dict

import numpy as np
import pandas as pd


@dataclass
class CleaningReport:
    """An auditable log of what the cleaning stage did and how much it touched."""

    actions: List[Dict] = field(default_factory=list)

    def log(self, table: str, rule: str, rows_affected: int, detail: str = ""):
        """Record one cleaning action."""
        self.actions.append(
            {
                "table": table,
                "rule": rule,
                "rows_affected": int(rows_affected),
                "detail": detail,
            }
        )

    def to_frame(self) -> pd.DataFrame:
        """Render the log as a DataFrame for display in the UI."""
        if not self.actions:
            return pd.DataFrame(columns=["table", "rule", "rows_affected", "detail"])
        return pd.DataFrame(self.actions)


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """
    Parse a date column where three formats are mixed together.

    We try each known format explicitly instead of letting pandas guess, because
    guessing silently flips 03/04/2026 between 3 April and 4 March. On a revenue
    report that is a real, invisible bug.
    """
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"):
        unresolved = result.isna()                     # only retry rows still unparsed
        if not unresolved.any():
            break
        parsed = pd.to_datetime(series[unresolved], format=fmt, errors="coerce")
        result.loc[unresolved] = parsed
    return result


def _parse_currency(series: pd.Series) -> pd.Series:
    """Strip currency symbols, spaces and thousands separators, then cast to float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[^\d.\-]", "", regex=True)      # keep digits, dot, minus sign
        .replace("", np.nan)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _standardise_labels(series: pd.Series) -> pd.Series:
    """Trim whitespace and apply Title Case so 'smb', ' SMB ' and 'Smb' collapse to one value."""
    return series.astype(str).str.strip().str.title().replace({"Nan": np.nan})


def clean_customers(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    df = df.copy()

    # Fix casing/whitespace in segment. SMB is an acronym, so restore it after Title Case.
    before = df["segment"].nunique()
    df["segment"] = _standardise_labels(df["segment"]).replace({"Smb": "SMB"})
    report.log("customers", "standardise_segment_labels", before - df["segment"].nunique(),
               f"collapsed {before} raw variants into {df['segment'].nunique()}")

    # Missing region: we do NOT drop these rows and we do NOT guess a region.
    # We label them 'Unknown' so they stay in company totals but never contaminate
    # a region-level conclusion.
    missing = df["region"].isna().sum()
    df["region"] = df["region"].fillna("Unknown")
    report.log("customers", "fill_missing_region_with_unknown", missing,
               "kept in totals, excluded from region-level claims")

    df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")
    return df


def clean_orders(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    df = df.copy()

    # Exact duplicate rows from a double-loaded batch file.
    before = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    report.log("orders", "drop_duplicate_order_ids", before - len(df),
               "kept first occurrence")

    # Mixed date formats.
    df["order_date"] = _parse_mixed_dates(df["order_date"])
    unparsed = df["order_date"].isna().sum()
    if unparsed:
        report.log("orders", "unparseable_dates_dropped", unparsed, "no known format matched")
        df = df[df["order_date"].notna()]

    df["status"] = df["status"].astype(str).str.strip().str.lower()

    # Derived time columns. Building these once here beats re-deriving them in
    # every downstream query, and it keeps the quarter definition in ONE place.
    df["order_quarter"] = df["order_date"].dt.year.astype(str) + "-Q" + df["order_date"].dt.quarter.astype(str)
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    return df


def clean_order_items(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    df = df.copy()

    # Currency strings -> floats.
    df["unit_price"] = _parse_currency(df["unit_price"])
    bad_price = df["unit_price"].isna().sum()
    if bad_price:
        report.log("order_items", "unparseable_prices_nulled", bad_price)

    # Negative quantities are the source system's informal "return" flag.
    # We separate them into their own column rather than deleting them, because
    # returns are real revenue events that a net-revenue KPI must subtract.
    returns = (df["quantity"] < 0).sum()
    df["is_return"] = df["quantity"] < 0
    report.log("order_items", "flag_negative_quantity_as_return", returns,
               "kept as returns, not deleted")

    # Price outliers. We use the IQR rule WITHIN each product, because a Hardware
    # SKU is legitimately 20x an Accessories SKU -- a global outlier rule would
    # delete the entire Hardware category.
    grp = df.groupby("product_id")["unit_price"]
    q1 = grp.transform(lambda s: s.quantile(0.25))
    q3 = grp.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    upper = q3 + 3.0 * iqr                              # 3x IQR = conservative, only absurd values
    outliers = (df["unit_price"] > upper) & upper.notna()
    report.log("order_items", "flag_price_outliers_iqr_within_product", outliers.sum(),
               "3x IQR upper fence, computed per product_id")
    df.loc[outliers, "unit_price"] = np.nan             # null them; do not guess a value
    df["price_was_outlier"] = outliers

    # Missing discounts: fill with 0 and record it. Filling with the mean would
    # invent discounting that never happened and corrupt the price effect later.
    missing_disc = df["discount_pct"].isna().sum()
    df["discount_pct"] = df["discount_pct"].fillna(0.0)
    report.log("order_items", "fill_missing_discount_with_zero", missing_disc,
               "conservative: assumes no discount rather than imputing the mean")

    # Line revenue, computed once so no downstream query can define it differently.
    df["line_revenue"] = df["unit_price"] * df["quantity"]
    return df


def clean_products(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    df = df.copy()
    df["category"] = _standardise_labels(df["category"])
    df["list_price"] = pd.to_numeric(df["list_price"], errors="coerce")
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce")
    report.log("products", "coerce_numeric_price_columns", int(df["list_price"].isna().sum()))
    return df
