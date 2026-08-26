"""
decomposition.py
----------------
THE CORE OF THE PROJECT. Everything else is plumbing around this file.

Most BI copilots stop at "revenue fell 12%". This module answers the second half
of the question -- "...and why?" -- with arithmetic that reconciles to the rupee.

------------------------------------------------------------------------------
TECHNIQUE 1: CONTRIBUTION ANALYSIS  (which slice moved the total?)
------------------------------------------------------------------------------
For an additive metric the change in the total is exactly the sum of the changes
in its parts, so we can rank every segment/region by how many rupees of the total
movement it personally owns. This is deliberately NOT a ranking by percentage
change, which promotes tiny slices that swung wildly on four orders.

------------------------------------------------------------------------------
TECHNIQUE 2: FOUR-FACTOR DECOMPOSITION  (what mechanism moved that slice?)
------------------------------------------------------------------------------
Revenue is rewritten as a product of four business-meaningful factors:

    Revenue = Orders  x  UnitsPerOrder  x  BlendedASP

    where BlendedASP = sum over categories of (unit_share_i x asp_i)

and BlendedASP itself splits into a MIX term (weights moved between categories)
and a RATE term (the price within each category moved). That gives four drivers
a business person can actually act on:

    volume  -> fewer orders came in                (demand / churn problem)
    basket  -> each order carried fewer units      (attach-rate problem)
    mix     -> buyers shifted to cheaper lines     (product / positioning problem)
    rate    -> the same goods sold for less        (discounting / pricing problem)

WHY SHAPLEY AND NOT THE TEXTBOOK SPLIT
  The textbook decomposition -- hold factor A at the old level, factor B at the
  new level -- gives a DIFFERENT answer depending on which factor you attribute
  first, and silently dumps the interaction term onto whichever one you did last.
  The Shapley value averages over every possible ordering, so the split is
  order-independent and the four effects sum exactly to the total change.

  For a product of three factors x*y*z the Shapley attribution to x is:

      dx * [ y0*z0/3 + (y0*z1 + y1*z0)/6 + y1*z1/3 ]

  and symmetrically for y and z. We assert the reconciliation numerically on
  every run rather than trusting the algebra -- see `residual`.

  Trade-off to state honestly: Shapley is order-independent but it is still an
  ATTRIBUTION, not a causal estimate. It tells you the arithmetic of what moved,
  not what caused it. Anyone claiming causality from this is overselling.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class ContributionRow:
    """One slice's contribution to the overall change."""

    slice_label: str
    prior_value: float
    current_value: float
    abs_change: float                 # rupees of the total delta owned by this slice
    pct_change: Optional[float]       # this slice's own growth rate
    contribution_share: float         # abs_change / total absolute movement
    prior_n: int = 0                  # sample sizes -- needed before we call it real
    current_n: int = 0


@dataclass
class DecompositionResult:
    """Full result of a driver analysis, ready to chart or narrate."""

    metric_label: str
    prior_period: str
    current_period: str
    prior_total: float
    current_total: float
    total_change: float
    total_pct_change: Optional[float]
    contributions: List[ContributionRow] = field(default_factory=list)
    effects: Dict = field(default_factory=dict)
    effect_detail: Dict = field(default_factory=dict)
    reconciliation_error: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def is_trustworthy(self) -> bool:
        """False if the arithmetic did not reconcile. The UI must not narrate these."""
        tolerance = max(1.0, abs(self.total_change) * 1e-6)
        return self.reconciliation_error <= tolerance


# ---------------------------------------------------------------------------
# 1. Contribution analysis
# ---------------------------------------------------------------------------
def contribution_analysis(
    df: pd.DataFrame,
    dimension: str,
    value_col: str,
    period_col: str,
    prior_period: str,
    current_period: str,
    count_col: Optional[str] = None,
    top_n: int = 12,
) -> DecompositionResult:
    """
    Rank slices of `dimension` by how much of the total change each one owns.

    `df` must already be aggregated to one row per (dimension, period).
    """
    prior = df[df[period_col] == prior_period]
    current = df[df[period_col] == current_period]

    # Outer merge so a slice present in only one period survives -- a segment that
    # churned to zero is precisely the finding we are hunting for.
    merged = prior.merge(current, on=dimension, how="outer", suffixes=("_prior", "_current"))
    numeric_cols = [c for c in merged.columns if c != dimension]
    merged[numeric_cols] = merged[numeric_cols].fillna(0)

    merged["abs_change"] = merged[f"{value_col}_current"] - merged[f"{value_col}_prior"]

    # Percentage change is undefined against a zero base. Report NaN, never inf.
    merged["pct_change"] = np.where(
        merged[f"{value_col}_prior"] != 0,
        merged["abs_change"] / merged[f"{value_col}_prior"],
        np.nan,
    )

    total_prior = float(merged[f"{value_col}_prior"].sum())
    total_current = float(merged[f"{value_col}_current"].sum())
    total_change = total_current - total_prior

    # Share is measured against total ABSOLUTE movement, not the net change:
    # if +100 and -100 cancel, the net is zero but both slices genuinely moved,
    # and dividing by the net would be a divide-by-zero.
    gross_movement = float(merged["abs_change"].abs().sum()) or 1.0
    merged["contribution_share"] = merged["abs_change"] / gross_movement

    # Biggest movers first, in either direction.
    merged = merged.reindex(merged["abs_change"].abs().sort_values(ascending=False).index)

    rows: List[ContributionRow] = []
    for _, d in merged.head(top_n).iterrows():
        pct = d["pct_change"]
        rows.append(
            ContributionRow(
                slice_label=str(d[dimension]),
                prior_value=float(d[f"{value_col}_prior"]),
                current_value=float(d[f"{value_col}_current"]),
                abs_change=float(d["abs_change"]),
                pct_change=None if pd.isna(pct) else float(pct),
                contribution_share=float(d["contribution_share"]),
                prior_n=int(d[f"{count_col}_prior"]) if count_col else 0,
                current_n=int(d[f"{count_col}_current"]) if count_col else 0,
            )
        )

    result = DecompositionResult(
        metric_label=value_col,
        prior_period=prior_period,
        current_period=current_period,
        prior_total=total_prior,
        current_total=total_current,
        total_change=total_change,
        total_pct_change=(total_change / total_prior) if total_prior else None,
        contributions=rows,
    )

    # The parts must add up to the whole. If they do not, the analysis is broken
    # and we surface that instead of confidently narrating a wrong story.
    summed = float(merged["abs_change"].sum())
    result.reconciliation_error = abs(summed - total_change)
    if not result.is_trustworthy:
        result.notes.append(
            f"RECONCILIATION FAILED: parts sum to {summed:,.2f} but the total change is "
            f"{total_change:,.2f}. This breakdown is not safe to report."
        )
    return result


# ---------------------------------------------------------------------------
# 2. Shapley helper for a product of three factors
# ---------------------------------------------------------------------------
def _shapley_three_factor(x0, y0, z0, x1, y1, z1) -> Dict[str, float]:
    """
    Exact Shapley decomposition of the change in the product x*y*z.

    Returns one effect per factor. The three effects sum to (x1*y1*z1 - x0*y0*z0)
    up to floating point error, which the caller asserts.

    The weights (1/3, 1/6, 1/6, 1/3) come from averaging over all 3! orderings in
    which the three factors could be moved from their old to their new values.
    """
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0

    def w(a0, a1, b0, b1):
        """Averaged product of the other two factors across all update orderings."""
        return a0 * b0 / 3.0 + (a0 * b1 + a1 * b0) / 6.0 + a1 * b1 / 3.0

    return {
        "x_effect": dx * w(y0, y1, z0, z1),
        "y_effect": dy * w(x0, x1, z0, z1),
        "z_effect": dz * w(x0, x1, y0, y1),
    }


# ---------------------------------------------------------------------------
# 3. Four-factor revenue decomposition
# ---------------------------------------------------------------------------
def four_factor_decomposition(
    lines_prior: pd.DataFrame,
    lines_current: pd.DataFrame,
    mix_dimension: str = "category",
    revenue_col: str = "line_revenue",
    quantity_col: str = "quantity",
    order_col: str = "order_id",
) -> Dict:
    """
    Split a revenue change into volume, basket, mix and rate effects.

    Inputs are raw order-line rows for the two periods, already filtered to the
    slice being explained. Everything below is computed from those rows only.

    Factorisation:  Revenue = Orders x UnitsPerOrder x BlendedASP
    """

    def factors(df: pd.DataFrame):
        """Extract the three top-level factors plus per-category detail."""
        revenue = float(df[revenue_col].sum())
        units = float(df[quantity_col].sum())
        orders = float(df[order_col].nunique())
        # Guard every denominator: an empty period is legal input, not a crash.
        upo = units / orders if orders else 0.0            # units per order
        blended = revenue / units if units else 0.0        # blended ASP per unit
        g = df.groupby(mix_dimension).agg(
            rev=(revenue_col, "sum"), qty=(quantity_col, "sum")
        )
        g["share"] = g["qty"] / units if units else 0.0    # unit share of each category
        g["asp"] = np.where(g["qty"] != 0, g["rev"] / g["qty"], 0.0)
        return revenue, orders, upo, blended, g

    rev_p, ord_p, upo_p, blend_p, cat_p = factors(lines_prior)
    rev_c, ord_c, upo_c, blend_c, cat_c = factors(lines_current)

    total_change = rev_c - rev_p

    # --- Level 1: split across Orders / UnitsPerOrder / BlendedASP ------------
    lvl1 = _shapley_three_factor(ord_p, upo_p, blend_p, ord_c, upo_c, blend_c)
    volume_effect = lvl1["x_effect"]      # driven by order count
    basket_effect = lvl1["y_effect"]      # driven by units per order
    price_effect = lvl1["z_effect"]       # driven by blended ASP

    # --- Level 2: split the blended-ASP change into mix and rate --------------
    # Align both periods onto one category index so a category that appeared or
    # vanished becomes a zero share instead of being silently dropped.
    cats = sorted(set(cat_p.index) | set(cat_c.index))
    share_p = np.array([cat_p["share"].get(c, 0.0) for c in cats], dtype=float)
    share_c = np.array([cat_c["share"].get(c, 0.0) for c in cats], dtype=float)
    asp_p = np.array([cat_p["asp"].get(c, 0.0) for c in cats], dtype=float)
    asp_c = np.array([cat_c["asp"].get(c, 0.0) for c in cats], dtype=float)

    # A category with zero units in one period has no observed price there, and
    # the groupby leaves its ASP at 0. Read literally that says "the price
    # collapsed to zero", which the rate effect then absorbs -- so a product line
    # that simply STOPPED SELLING gets reported as a discounting problem.
    # It is not: the price never moved, the volume went to zero.
    # Carry the observed price across so the whole movement lands on mix, which
    # is the correct economic reading. Reconciliation is unaffected, because both
    # terms still sum to the blended-ASP change.
    qty_p = np.array([cat_p["qty"].get(c, 0.0) for c in cats], dtype=float)
    qty_c = np.array([cat_c["qty"].get(c, 0.0) for c in cats], dtype=float)
    asp_c = np.where(qty_c == 0, asp_p, asp_c)     # vanished in current period
    asp_p = np.where(qty_p == 0, asp_c, asp_p)     # brand new in current period

    # Symmetric split of the blended-ASP change, in currency-per-unit terms.
    # Algebraically these two sum exactly to (blend_c - blend_p).
    mix_in_asp = float(((share_c - share_p) * (asp_p + asp_c) / 2.0).sum())
    rate_in_asp = float(((asp_c - asp_p) * (share_p + share_c) / 2.0).sum())

    # Scale both back into rupees using the SAME weight the Shapley step gave the
    # blended-ASP factor, so that mix + rate == price_effect exactly.
    d_blend = blend_c - blend_p
    scale = (price_effect / d_blend) if abs(d_blend) > 1e-12 else 0.0
    mix_effect = mix_in_asp * scale
    rate_effect = rate_in_asp * scale

    # --- Reconciliation: the claim this whole module rests on -----------------
    residual = total_change - (volume_effect + basket_effect + mix_effect + rate_effect)

    detail = [
        {
            "category": c,
            "unit_share_prior": float(sp),
            "unit_share_current": float(sc),
            "share_change": float(sc - sp),
            "asp_prior": float(ap),
            "asp_current": float(ac),
            "asp_change_pct": (float((ac - ap) / ap) if ap else None),
        }
        for c, sp, sc, ap, ac in zip(cats, share_p, share_c, asp_p, asp_c)
    ]

    return {
        "volume_effect": volume_effect,
        "basket_effect": basket_effect,
        "mix_effect": mix_effect,
        "rate_effect": rate_effect,
        "residual": residual,
        "total_change": total_change,
        "revenue_prior": rev_p,
        "revenue_current": rev_c,
        "orders_prior": ord_p,
        "orders_current": ord_c,
        "units_per_order_prior": upo_p,
        "units_per_order_current": upo_c,
        "blended_asp_prior": blend_p,
        "blended_asp_current": blend_c,
        "category_detail": detail,
    }


# ---------------------------------------------------------------------------
# 4. The full driver analysis the app calls
# ---------------------------------------------------------------------------
def full_driver_analysis(
    fact: pd.DataFrame,
    dimension: str,
    period_col: str,
    prior_period: str,
    current_period: str,
    mix_dimension: str = "category",
    focus_slice: Optional[str] = None,
    min_orders: int = 30,
) -> DecompositionResult:
    """
    End to end: rank the slices, then explain the biggest one mechanically.

    `fact` is raw fact_sales rows covering both periods.
    """
    scoped = fact[fact[period_col].isin([prior_period, current_period])]

    # Step 1 -- who moved the total?
    agg = (
        scoped.groupby([dimension, period_col])
        .agg(revenue=("line_revenue", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    result = contribution_analysis(
        agg,
        dimension=dimension,
        value_col="revenue",
        period_col=period_col,
        prior_period=prior_period,
        current_period=current_period,
        count_col="orders",
    )
    if not result.contributions:
        result.notes.append("No data in the selected periods.")
        return result

    # Step 2 -- pick the slice to explain: the user's choice, or the biggest mover.
    if focus_slice is None:
        focus_slice = result.contributions[0].slice_label

    focus = scoped[scoped[dimension].astype(str) == str(focus_slice)]
    f_prior = focus[focus[period_col] == prior_period]
    f_current = focus[focus[period_col] == current_period]

    # Refuse to explain a slice too small to be worth explaining. A four-way
    # driver breakdown computed on 11 orders is how analysts get burned.
    n_orders = min(f_prior["order_id"].nunique(), f_current["order_id"].nunique())
    if n_orders < min_orders:
        result.notes.append(
            f"'{focus_slice}' has only {n_orders} orders in the smaller period "
            f"(threshold {min_orders}). Driver breakdown suppressed as unreliable."
        )
        result.effects = {"focus_slice": focus_slice, "suppressed": True}
        return result

    d = four_factor_decomposition(f_prior, f_current, mix_dimension=mix_dimension)

    result.effects = {
        "focus_slice": focus_slice,
        "volume_effect": d["volume_effect"],
        "basket_effect": d["basket_effect"],
        "mix_effect": d["mix_effect"],
        "rate_effect": d["rate_effect"],
        "residual": d["residual"],
        "total_change": d["total_change"],
    }
    result.effect_detail = {k: v for k, v in d.items()}

    # Assert the four effects reconcile. A residual above 0.01% of the change
    # means the decomposition is unsafe and must not be narrated as fact.
    tol = max(1.0, abs(d["total_change"]) * 1e-4)
    if abs(d["residual"]) > tol:
        result.notes.append(
            f"Driver effects do not reconcile (residual {d['residual']:,.2f} against a "
            f"change of {d['total_change']:,.2f}). Treat the breakdown as unreliable."
        )
    return result


def effects_as_frame(result: DecompositionResult) -> pd.DataFrame:
    """Turn the four effects into a tidy frame for the waterfall chart and tables."""
    e = result.effects
    if not e or e.get("suppressed"):
        return pd.DataFrame(columns=["driver", "effect", "plain_english"])
    plain = {
        "volume_effect": "Fewer or more orders were placed",
        "basket_effect": "Units per order changed",
        "mix_effect": "Buyers shifted between product categories",
        "rate_effect": "Selling price within categories changed",
    }
    return pd.DataFrame(
        [
            {
                "driver": k.replace("_effect", "").title(),
                "effect": e[k],
                "plain_english": plain[k],
            }
            for k in ("volume_effect", "basket_effect", "mix_effect", "rate_effect")
            if k in e
        ]
    )
