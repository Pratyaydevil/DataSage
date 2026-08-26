"""
ingest.py
---------
Turns an uploaded CSV or Excel file into a warehouse the engine can analyse.

THE DESIGN PROBLEM THIS SOLVES
  Every downstream component -- the metric registry, the four-factor
  decomposition, the statistical tests -- depends on a known schema. The
  decomposition cannot compute a mix effect without knowing which column is the
  product category, and the registry cannot define revenue without knowing which
  column holds it.

  An uploaded file has none of that. Column names are arbitrary
  ("Sale_Amt", "cust_seg", "TxnDate"), and no amount of clever inference is
  reliable enough to bet a revenue number on.

  So we do not guess silently. We PROFILE the file, SUGGEST a mapping from the
  user's columns onto semantic roles, and make the user confirm it. Declaring
  what your columns mean is not a workaround around the semantic layer -- it is
  the semantic layer, applied to data the system has not seen before.

WHAT DEGRADES GRACEFULLY
  Not every role is required. Miss the cost column and gross-profit metrics
  switch off. Miss the category column and the mix/rate split switches off while
  volume and basket keep working. Each capability is reported as available or
  unavailable, and unavailable means hidden -- never silently computed from a
  default that would produce a plausible wrong number.
"""

import io
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from .clean import CleaningReport, _parse_currency, _parse_mixed_dates, _standardise_labels


# ---------------------------------------------------------------------------
# The contract: what fact_sales must contain for each capability to work.
# ---------------------------------------------------------------------------
@dataclass
class Role:
    """One semantic role a user column can be mapped onto."""

    key: str
    label: str
    required: bool
    kind: str                    # 'id' | 'date' | 'numeric' | 'categorical'
    description: str
    enables: str = ""            # which capability breaks without it
    aliases: List[str] = field(default_factory=list)


ROLES: List[Role] = [
    Role("order_id", "Order / transaction ID", True, "id",
         "Groups line items into one order. Needed to count orders at all.",
         enables="every metric, and the volume driver",
         aliases=["order", "orderid", "order_no", "invoice", "invoice_no", "transaction",
                  "txn", "txn_id", "bill_no", "receipt", "sale_id"]),

    Role("order_date", "Order date", True, "date",
         "Used to build quarter and month periods for every comparison.",
         enables="all period comparisons",
         aliases=["date", "orderdate", "txndate", "transaction_date", "invoice_date",
                  "created", "created_at", "sale_date", "purchase_date", "timestamp"]),

    Role("line_revenue", "Line revenue", False, "numeric",
         "Revenue for this row. If absent, it is derived from quantity x unit price.",
         enables="revenue metrics",
         aliases=["revenue", "amount", "sales", "sale_amt", "sales_amount", "total",
                  "line_total", "net_amount", "value", "turnover", "gmv"]),

    Role("quantity", "Quantity", False, "numeric",
         "Units on this line. Negative values are treated as returns.",
         enables="the basket driver and the mix/rate split",
         aliases=["qty", "units", "count", "quantity_sold", "no_of_units", "volume"]),

    Role("unit_price", "Unit price", False, "numeric",
         "Price actually charged per unit, after discount.",
         enables="revenue derivation when line revenue is absent",
         aliases=["price", "unitprice", "rate", "selling_price", "sp", "price_per_unit"]),

    Role("category", "Product category", False, "categorical",
         "Product line. This is the axis the mix effect is measured across.",
         enables="the mix and rate drivers",
         aliases=["product_category", "cat", "product_line", "product_type", "sub_category",
                  "department", "segment_product", "item_category", "product"]),

    Role("segment", "Customer segment", False, "categorical",
         "Customer grouping used for contribution ranking.",
         enables="contribution analysis by segment",
         aliases=["customer_segment", "cust_seg", "seg", "customer_type", "tier",
                  "account_type", "client_segment"]),

    Role("region", "Region", False, "categorical",
         "Geography used for contribution ranking.",
         enables="contribution analysis by region",
         aliases=["geo", "territory", "state", "zone", "area", "country", "city",
                  "location", "market"]),

    Role("channel", "Channel", False, "categorical",
         "Sales route.",
         enables="contribution analysis by channel",
         aliases=["sales_channel", "medium", "source", "platform", "order_channel"]),

    Role("customer_id", "Customer ID", False, "id",
         "Identifies the buyer.",
         enables="the active-customers metric",
         aliases=["customer", "custid", "cust_id", "client_id", "account_id", "buyer_id",
                  "user_id", "member_id"]),

    Role("unit_cost", "Unit cost", False, "numeric",
         "Cost per unit.",
         enables="gross profit and margin metrics",
         aliases=["cost", "cogs", "cost_price", "cp", "purchase_price", "buy_price"]),

    Role("discount_pct", "Discount rate", False, "numeric",
         "Discount applied, either 0-1 or 0-100. Both are handled.",
         enables="the average-discount metric",
         aliases=["discount", "disc", "discount_percent", "discount_rate", "markdown"]),

    Role("status", "Order status", False, "categorical",
         "If present, rows marked cancelled are excluded from revenue.",
         enables="cancelled-order exclusion",
         aliases=["order_status", "state", "txn_status", "payment_status"]),
]

ROLE_BY_KEY = {r.key: r for r in ROLES}


@dataclass
class ColumnProfile:
    """What we learned about one column of the uploaded file."""

    name: str
    dtype: str
    non_null: int
    null_pct: float
    unique: int
    sample: List[str]
    inferred_kind: str           # 'id' | 'date' | 'numeric' | 'categorical' | 'text'


@dataclass
class IngestResult:
    """Outcome of building a warehouse from an upload."""

    ok: bool
    db_path: str = ""
    rows: int = 0
    report: Optional[CleaningReport] = None
    capabilities: Dict[str, bool] = field(default_factory=dict)
    dimensions: List[str] = field(default_factory=list)
    unavailable_metrics: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    error: str = ""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_upload(file_bytes: bytes, filename: str, sheet: Optional[str] = None) -> pd.DataFrame:
    """
    Read an uploaded file into a DataFrame.

    Everything is read as string first, then converted per role. Letting pandas
    infer dtypes on upload is how an order ID like '00123' silently becomes the
    integer 123 and stops joining, and how a date column becomes an object column
    that later fails to sort.
    """
    name = filename.lower()
    buf = io.BytesIO(file_bytes)

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf, sheet_name=sheet or 0, dtype=str)

    if name.endswith(".parquet"):
        return pd.read_parquet(buf)

    # CSV or TSV. Sniff the delimiter rather than assuming a comma -- European
    # exports use semicolons and will otherwise load as a single column.
    head = file_bytes[:8192].decode("utf-8", errors="replace")
    delimiter = max([",", ";", "\t", "|"], key=lambda d: head.count(d))
    buf.seek(0)
    return pd.read_csv(buf, dtype=str, sep=delimiter, skipinitialspace=True)


def excel_sheet_names(file_bytes: bytes) -> List[str]:
    """List sheets so the user can pick one, rather than silently getting the first."""
    try:
        return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------
def _looks_like_date(values: pd.Series) -> bool:
    """True if most non-null values parse as dates under any common format."""
    sample = values.dropna().astype(str).head(80)
    if sample.empty:
        return False
    hits = 0
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%Y", "%Y/%m/%d", "%d-%m-%Y"):
        parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        hits = max(hits, parsed.notna().sum())
    if hits < len(sample) * 0.7:
        # Last resort: let pandas guess, but only accept a strong majority.
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        hits = parsed.notna().sum()
    return hits >= len(sample) * 0.7


def _looks_like_numeric(values: pd.Series) -> bool:
    """
    True if most values are numbers, allowing currency symbols and separators.

    Values containing letters are rejected outright. The first version of this
    delegated to _parse_currency, which strips every non-digit -- so an order ID
    like "INV000123" became 123 and the column was profiled as numeric. Harmless
    for the mapping (which matched on name anyway), but it showed the user a
    wrong column type, and a user confirming a mapping is relying on that label.
    """
    sample = values.dropna().astype(str).head(200)
    if sample.empty:
        return False
    if sample.str.contains(r"[A-Za-z]", regex=True).mean() > 0.1:
        return False
    return _parse_currency(sample).notna().sum() >= len(sample) * 0.8


def infer_date_format(values: pd.Series) -> Tuple[str, str]:
    """
    Decide whether a slash-separated date column is day-first or month-first.

    This is the single most dangerous ambiguity in an uploaded file. 03/04/2026
    is 3 April to most of the world and 4 March in the US, and picking wrong
    shifts revenue between quarters without raising a single error.

    Evidence-based: if any first component exceeds 12 the column must be
    day-first; if any second component exceeds 12 it must be month-first. When
    neither appears, the column is genuinely ambiguous and the USER must choose
    -- we return 'ambiguous' rather than defaulting and hoping.
    """
    sample = values.dropna().astype(str).head(500)
    parts = sample.str.extract(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})")
    if parts[0].isna().all():
        return "iso", "Not a slash or dash separated D/M/Y column; parsed directly."

    first = pd.to_numeric(parts[0], errors="coerce")
    second = pd.to_numeric(parts[1], errors="coerce")

    if (first > 12).any():
        n = int((first > 12).sum())
        return "dayfirst", f"{n} rows have a first component above 12, so it must be the day."
    if (second > 12).any():
        n = int((second > 12).sum())
        return "monthfirst", f"{n} rows have a second component above 12, so it must be the month."
    return "ambiguous", (
        "Every component is 12 or below, so day-first and month-first are both "
        "consistent with this data. Choose the correct one -- guessing would move "
        "revenue between quarters silently."
    )


def profile_dataframe(df: pd.DataFrame, max_sample: int = 4) -> List[ColumnProfile]:
    """Describe every column so the user can see what they actually uploaded."""
    n = len(df)
    profiles = []

    for col in df.columns:
        s = df[col]
        non_null = int(s.notna().sum())
        unique = int(s.nunique(dropna=True))
        sample = [str(v) for v in s.dropna().unique()[:max_sample]]

        if _looks_like_date(s):
            kind = "date"
        elif _looks_like_numeric(s):
            kind = "numeric"
        elif unique > 0 and unique >= non_null * 0.9 and non_null > 20:
            kind = "id"                     # nearly every value distinct
        elif unique <= max(30, non_null * 0.05):
            kind = "categorical"            # few distinct values
        else:
            kind = "text"

        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(s.dtype),
                non_null=non_null,
                null_pct=round(100.0 * (n - non_null) / n, 1) if n else 0.0,
                unique=unique,
                sample=sample,
                inferred_kind=kind,
            )
        )
    return profiles


def _normalise(name: str) -> str:
    """Lowercase and strip separators so 'Sale Amt' and 'sale_amt' compare equal."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def suggest_mapping(profiles: List[ColumnProfile]) -> Dict[str, Optional[str]]:
    """
    Propose a column for each semantic role.

    Two-pass: exact and alias name matches first, then a type-compatible
    fallback for roles still unfilled. Name evidence beats type evidence, because
    three columns can all be numeric but only one is revenue.

    These are SUGGESTIONS. Nothing is applied until the user confirms, because a
    wrong guess here produces a confident wrong number everywhere downstream.
    """
    by_norm = {_normalise(p.name): p for p in profiles}
    used: set = set()
    mapping: Dict[str, Optional[str]] = {r.key: None for r in ROLES}

    # Pass 1 -- name matching.
    for role in ROLES:
        candidates = [role.key] + role.aliases
        for cand in candidates:
            norm = _normalise(cand)
            if norm in by_norm and by_norm[norm].name not in used:
                mapping[role.key] = by_norm[norm].name
                used.add(by_norm[norm].name)
                break
        if mapping[role.key]:
            continue
        # Substring match, longest alias first so 'unit_price' beats 'price'.
        for cand in sorted(candidates, key=len, reverse=True):
            norm = _normalise(cand)
            if len(norm) < 3:
                continue
            for pnorm, p in by_norm.items():
                if norm in pnorm and p.name not in used:
                    mapping[role.key] = p.name
                    used.add(p.name)
                    break
            if mapping[role.key]:
                break

    # Pass 2 -- type fallback for the two roles the engine cannot run without.
    for role_key, wanted in (("order_date", "date"), ("order_id", "id")):
        if mapping[role_key]:
            continue
        for p in profiles:
            if p.inferred_kind == wanted and p.name not in used:
                mapping[role_key] = p.name
                used.add(p.name)
                break

    return mapping


def validate_mapping(mapping: Dict[str, Optional[str]]) -> Tuple[bool, List[str]]:
    """
    Check a mapping is sufficient to build a warehouse.

    Returns (ok, messages). Messages describe what is missing and what that
    disables, so the user can decide whether to fix the file or proceed with
    fewer capabilities.
    """
    msgs: List[str] = []
    ok = True

    for role in ROLES:
        if role.required and not mapping.get(role.key):
            ok = False
            msgs.append(f"Required: no column mapped to '{role.label}'. This disables {role.enables}.")

    # Revenue is special: either mapped directly, or derivable.
    has_rev = bool(mapping.get("line_revenue"))
    can_derive = bool(mapping.get("quantity")) and bool(mapping.get("unit_price"))
    if not has_rev and not can_derive:
        ok = False
        msgs.append(
            "No revenue column, and it cannot be derived. Map either 'Line revenue', "
            "or both 'Quantity' and 'Unit price'."
        )
    elif not has_rev:
        msgs.append("Revenue will be derived as quantity x unit price.")

    if not mapping.get("category"):
        msgs.append("No category column: the mix and rate drivers will be unavailable.")
    if not mapping.get("quantity"):
        msgs.append("No quantity column: the basket driver will be unavailable, and quantity defaults to 1.")
    if not any(mapping.get(k) for k in ("segment", "region", "channel")):
        msgs.append("No segment, region or channel: contribution ranking will fall back to category.")
    if not mapping.get("unit_cost"):
        msgs.append("No cost column: gross profit and margin metrics will be hidden.")

    return ok, msgs


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def build_from_upload(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    db_path: str,
    date_format: str = "auto",
) -> IngestResult:
    """
    Apply the mapping, clean, and write a DuckDB warehouse with a fact_sales view
    that satisfies the same contract as the built-in demo warehouse.

    Once this returns, every downstream module works unchanged -- that is the
    point of having a contract rather than passing DataFrames around.
    """
    ok, msgs = validate_mapping(mapping)
    if not ok:
        return IngestResult(ok=False, error=" ".join(msgs), messages=msgs)

    report = CleaningReport()
    out = pd.DataFrame(index=df.index)

    # ---- identifiers -------------------------------------------------------
    out["order_id"] = df[mapping["order_id"]].astype(str).str.strip()
    out["customer_id"] = (
        df[mapping["customer_id"]].astype(str).str.strip()
        if mapping.get("customer_id") else out["order_id"]      # fall back: 1 order = 1 customer
    )
    if not mapping.get("customer_id"):
        msgs.append("No customer column: active-customer counts equal order counts.")

    # ---- dates -------------------------------------------------------------
    raw_dates = df[mapping["order_date"]]
    detected, evidence = infer_date_format(raw_dates)
    chosen = date_format if date_format != "auto" else detected

    if chosen == "monthfirst":
        parsed = pd.to_datetime(raw_dates, errors="coerce", format="mixed", dayfirst=False)
        report.log("upload", "dates_parsed_month_first", len(df), evidence)
    elif chosen == "dayfirst":
        parsed = pd.to_datetime(raw_dates, errors="coerce", format="mixed", dayfirst=True)
        report.log("upload", "dates_parsed_day_first", len(df), evidence)
    else:
        # Ambiguous and the user did not choose. Default to day-first (the
        # majority world convention) but log it loudly -- a silent default here
        # is how a quarter's revenue moves without anyone noticing.
        parsed = pd.to_datetime(raw_dates, errors="coerce", format="mixed", dayfirst=True)
        if chosen == "ambiguous":
            msgs.append(
                "DATE FORMAT AMBIGUOUS: assumed day-first (DD/MM/YYYY). " + evidence
            )
            report.log("upload", "ambiguous_date_format_assumed_day_first", len(df), evidence)

    if parsed.isna().mean() > 0.5:
        parsed = _parse_mixed_dates(raw_dates)      # explicit-format fallback
    unparsed = int(parsed.isna().sum())
    out["order_date"] = parsed
    if unparsed:
        report.log("upload", "unparseable_dates_dropped", unparsed,
                   "no recognised date format matched")

    # ---- numerics ----------------------------------------------------------
    if mapping.get("quantity"):
        out["quantity"] = _parse_currency(df[mapping["quantity"]]).fillna(0)
    else:
        out["quantity"] = 1.0
        report.log("upload", "quantity_defaulted_to_1", len(out),
                   "no quantity column mapped")

    if mapping.get("unit_price"):
        out["unit_price"] = _parse_currency(df[mapping["unit_price"]])
    else:
        out["unit_price"] = np.nan

    if mapping.get("line_revenue"):
        out["line_revenue"] = _parse_currency(df[mapping["line_revenue"]])
        # Backfill unit price so ASP-based drivers still work.
        out["unit_price"] = out["unit_price"].fillna(
            out["line_revenue"] / out["quantity"].replace(0, np.nan)
        )
    else:
        out["line_revenue"] = out["unit_price"] * out["quantity"]
        report.log("upload", "revenue_derived", len(out), "quantity x unit price")

    bad_rev = int(out["line_revenue"].isna().sum())
    if bad_rev:
        report.log("upload", "rows_with_unparseable_revenue_dropped", bad_rev)

    # ---- costs and discounts ----------------------------------------------
    has_cost = bool(mapping.get("unit_cost"))
    if has_cost:
        out["unit_cost"] = _parse_currency(df[mapping["unit_cost"]])
        out["line_gross_profit"] = (out["unit_price"] - out["unit_cost"]) * out["quantity"]
    else:
        out["unit_cost"] = np.nan
        out["line_gross_profit"] = np.nan

    if mapping.get("discount_pct"):
        disc = _parse_currency(df[mapping["discount_pct"]])
        # Accept both 0-1 and 0-100 conventions. If the median exceeds 1, the file
        # is using percentage points, so rescale. Guessing wrong here turns a 12%
        # discount into 1200%, which is exactly the kind of silent error that
        # makes a dashboard untrustworthy.
        if disc.dropna().median() > 1.0:
            disc = disc / 100.0
            report.log("upload", "discount_rescaled_from_percent", len(out),
                       "values exceeded 1, interpreted as percentage points")
        out["discount_pct"] = disc.fillna(0.0)
    else:
        out["discount_pct"] = 0.0

    out["list_price"] = out["unit_price"] / (1 - out["discount_pct"]).replace(0, np.nan)
    out["list_price"] = out["list_price"].fillna(out["unit_price"])

    # ---- categoricals ------------------------------------------------------
    dimensions = []
    for key in ("category", "segment", "region", "channel"):
        if mapping.get(key):
            out[key] = _standardise_labels(df[mapping[key]]).fillna("Unknown")
            dimensions.append(key)
        else:
            out[key] = "All"          # single bucket keeps groupby code working
    report.log("upload", "standardise_categorical_labels", len(out),
               f"mapped dimensions: {dimensions or 'none'}")

    out["account_manager"] = "All"
    out["product_id"] = out.get("category", "All").astype(str)

    # ---- status and returns ------------------------------------------------
    if mapping.get("status"):
        status = df[mapping["status"]].astype(str).str.strip().str.lower()
        out["status"] = status
        cancelled = int(status.str.contains("cancel|void|refund|reject", na=False).sum())
        report.log("upload", "cancelled_orders_excluded", cancelled)
    else:
        out["status"] = "completed"

    out["is_return"] = out["quantity"] < 0
    out["price_was_outlier"] = False

    # ---- drop unusable rows ------------------------------------------------
    before = len(out)
    out = out[out["order_date"].notna() & out["line_revenue"].notna()]
    dropped = before - len(out)
    if dropped:
        report.log("upload", "rows_dropped_missing_date_or_revenue", dropped)

    if out.empty:
        return IngestResult(
            ok=False,
            error="No usable rows after cleaning. Check the date and revenue mappings.",
            report=report,
        )

    dupes = int(out.duplicated().sum())
    if dupes:
        out = out.drop_duplicates()
        report.log("upload", "exact_duplicate_rows_removed", dupes)

    # ---- derived periods ---------------------------------------------------
    out["order_quarter"] = (
        out["order_date"].dt.year.astype(str) + "-Q" + out["order_date"].dt.quarter.astype(str)
    )
    out["order_month"] = out["order_date"].dt.to_period("M").astype(str)

    # ---- write -------------------------------------------------------------
    if os.path.exists(db_path):
        os.remove(db_path)
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

    con = duckdb.connect(db_path)
    con.register("staged", out)
    con.execute("CREATE TABLE order_items AS SELECT * FROM staged")

    # Persist the user's OWN column names alongside the canonical roles.
    # Without this the app renames "Territory" to "region" and then cannot answer
    # "revenue by Territory" -- it would silently return an ungrouped total,
    # because the user's vocabulary vanished at load time. The mapping is the
    # user's vocabulary; throwing it away is throwing away the semantics.
    alias_rows = [
        {"role": k, "original_name": v}
        for k, v in mapping.items()
        if v and k in ("category", "segment", "region", "channel")
    ]
    con.register("alias_df", pd.DataFrame(alias_rows or [{"role": None, "original_name": None}]))
    con.execute("CREATE TABLE _meta_aliases AS SELECT * FROM alias_df WHERE role IS NOT NULL")
    con.execute(
        """
        CREATE VIEW fact_sales AS
        SELECT * FROM order_items
        WHERE lower(status) NOT LIKE '%cancel%'
          AND lower(status) NOT LIKE '%void%'
          AND price_was_outlier = FALSE
        """
    )
    rows = con.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
    periods = con.execute("SELECT COUNT(DISTINCT order_quarter) FROM fact_sales").fetchone()[0]
    con.close()

    if periods < 2:
        msgs.append(
            f"The data spans only {periods} quarter. Driver analysis needs two periods "
            "to compare, so only lookups will work."
        )

    capabilities = {
        "revenue": True,
        "gross_profit": has_cost,
        "mix_rate_split": bool(mapping.get("category")),
        "basket_driver": bool(mapping.get("quantity")),
        "active_customers": bool(mapping.get("customer_id")),
        "discount_metric": bool(mapping.get("discount_pct")),
        "period_comparison": periods >= 2,
    }
    unavailable = []
    if not has_cost:
        unavailable += ["gross_profit", "gross_margin_pct"]
    if not mapping.get("discount_pct"):
        unavailable += ["avg_discount"]
    if not mapping.get("customer_id"):
        unavailable += ["active_customers"]

    return IngestResult(
        ok=True,
        db_path=db_path,
        rows=int(rows),
        report=report,
        capabilities=capabilities,
        dimensions=dimensions or ["category"],
        unavailable_metrics=unavailable,
        messages=msgs,
    )
