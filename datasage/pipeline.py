"""
pipeline.py
-----------
The orchestrator. One function, `answer`, runs the full workflow:

    question
      -> route (is this a lookup, or a "why" investigation?)
      -> retrieve business definitions and policy context
      -> generate + validate SQL, or run the decomposition engine
      -> verify the numbers in pandas
      -> run statistical tests
      -> build charts
      -> narrate from verified numbers only
      -> return everything, including what failed

Routing is a deliberate design choice. "What was revenue in Q2?" and "Why did
revenue fall in Q2?" are different computations, and a single text-to-SQL path
answers the second one badly -- it returns a number when the user asked for a
mechanism. The router sends each to the engine that can actually answer it.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from . import charts, sql_guard
from .decomposition import DecompositionResult, effects_as_frame, full_driver_analysis
from .kpi import compute_kpi, verify_against_pandas
from .narrate import narrate
from .nl2sql import plan
from .rag import get_retriever
from .registry import load_registry
from .stats import bootstrap_mean_difference, poisson_rate_test, trend_test
from .warehouse import connect, schema_description

# Words that mean "explain the mechanism", not "give me the number".
WHY_PATTERN = re.compile(
    r"\b(why|reason|reasons|driver|drivers|cause|caused|explain|because|"
    r"what happened|breakdown|decompose|attribut)\w*\b",
    re.IGNORECASE,
)

# Words that mean the user is comparing two time periods.
COMPARE_PATTERN = re.compile(
    r"\b(vs|versus|compared to|change|decline|declined|drop|dropped|fell|fall|"
    r"grew|growth|increase|decrease|movement|shift)\w*\b",
    re.IGNORECASE,
)


@dataclass
class Answer:
    """Everything one question produced. The UI reads only this object."""

    question: str
    route: str                                  # 'lookup' | 'driver_analysis'
    sql: str = ""
    sql_source: str = ""                        # 'rules' | 'llm' | 'failed'
    data: Optional[pd.DataFrame] = None
    narrative: str = ""
    narrative_source: str = ""
    grounding: Dict = field(default_factory=dict)
    verification: Dict = field(default_factory=dict)
    stats: List = field(default_factory=list)
    decomposition: Optional[DecompositionResult] = None
    figures: Dict = field(default_factory=dict)
    doc_sources: List[Dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: str = ""


def _user_aliases(con) -> Dict[str, List[str]]:
    """Load the uploader's original column names so their words still work."""
    try:
        rows = con.execute("SELECT role, original_name FROM _meta_aliases").fetchall()
    except Exception:
        return {}                       # built-in demo warehouse has no alias table
    out: Dict[str, List[str]] = {}
    for role, name in rows:
        if role and name:
            out.setdefault(role, []).append(str(name).lower().replace("_", " "))
            out.setdefault(role, []).append(str(name).lower())
    return out


def _detect_periods(question: str, available: List[str]) -> List[str]:
    """Find period labels mentioned in the question that actually exist in the data."""
    found = []
    for m in re.finditer(r"\b(20\d{2})[-\s]?Q([1-4])\b", question, re.IGNORECASE):
        label = f"{m.group(1)}-Q{m.group(2)}"
        if label in available:
            found.append(label)
    for m in re.finditer(r"\bQ([1-4])[-\s]?(20\d{2})\b", question, re.IGNORECASE):
        label = f"{m.group(2)}-Q{m.group(1)}"
        if label in available:
            found.append(label)
    return list(dict.fromkeys(found))


def route(question: str) -> str:
    """Decide which engine answers this question."""
    if WHY_PATTERN.search(question):
        return "driver_analysis"
    if COMPARE_PATTERN.search(question):
        return "driver_analysis"
    return "lookup"


def _available_dimensions(con) -> Dict[str, List[str]]:
    """
    Read the distinct values of every dimension actually present in the warehouse.

    Read from the data, never hardcoded. The original version had the demo's own
    values ("SMB", "West") baked into the source, which meant an uploaded file
    with different segment names could never be focused on -- the engine would
    silently explain the largest mover instead of the one the user asked about.
    """
    dims: Dict[str, List[str]] = {}
    cols = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name='fact_sales'"
    ).fetchall()}
    for d in ("segment", "region", "category", "channel", "account_manager"):
        if d not in cols:
            continue
        vals = [str(r[0]) for r in con.execute(
            f"SELECT DISTINCT {d} FROM fact_sales WHERE {d} IS NOT NULL LIMIT 200"
        ).fetchall()]
        # A dimension with one value carries no information; skip it. Uploads
        # without a region column get "All" everywhere and must not be offered.
        if len(vals) > 1:
            dims[d] = vals
    return dims


def _pick_dimension(question: str, dims: Dict[str, List[str]]) -> str:
    """
    Choose the slicing dimension for a driver analysis.

    Value evidence beats dimension-word evidence. "Why did SMB revenue fall in
    the West region?" contains the word "region" but not the word "segment", so
    a naive word check picked plain region and explained all of West rather than
    SMB inside West.
    """
    q = question.lower()
    named = {
        d: any(re.search(rf"\b{re.escape(v)}\b", question, re.IGNORECASE) for v in vals)
        for d, vals in dims.items()
    }

    if named.get("segment") and named.get("region"):
        return "segment_region"
    for d in ("category", "channel", "segment", "region"):
        if named.get(d):
            return d
    for d, word in (("category", "category"), ("category", "product"),
                    ("channel", "channel"), ("segment", "segment"), ("region", "region")):
        if word in q and d in dims:
            return d
    if "segment" in dims and "region" in dims:
        return "segment_region"
    return next(iter(dims), "category")


def answer(question: str, con=None) -> Answer:
    """Run the full pipeline for one question."""
    registry = load_registry()
    own_connection = con is None
    if own_connection:
        con = connect()

    try:
        r = route(question)
        ans = Answer(question=question, route=r)

        # Retrieval runs for BOTH routes: even a simple lookup benefits from the
        # official definition and its caveats being surfaced next to the number.
        retriever = get_retriever()
        hits = retriever.search(question, k=4)
        ans.doc_sources = [
            {"doc": h.chunk.doc, "heading": h.chunk.heading, "score": h.score, "text": h.chunk.text}
            for h in hits
        ]
        doc_context = retriever.context_block(question, k=4)

        if r == "lookup":
            return _run_lookup(ans, question, con, registry, doc_context)
        return _run_driver_analysis(ans, question, con, registry, doc_context)

    finally:
        if own_connection:
            con.close()


def _run_lookup(ans: Answer, question: str, con, registry, doc_context: str) -> Answer:
    """Simple aggregate path: generate SQL, run it, verify it, chart it."""
    schema = schema_description(con=con)
    p = plan(question, schema, registry, extra_aliases=_user_aliases(con))
    ans.sql, ans.sql_source = p.sql, p.source

    if not p.sql:
        ans.error = p.explanation or "Could not build a query for this question."
        ans.sql_source = p.source
        if p.llm_error:
            ans.warnings.append(f"Model error: {p.llm_error}")
        return ans

    guard = sql_guard.validate(p.sql)
    if not guard.ok:
        ans.error = f"Query blocked: {guard.reason}"
        return ans
    ans.warnings.extend(guard.warnings)

    try:
        ans.data = sql_guard.execute(p.sql, con)
    except Exception as e:
        ans.error = f"Query failed: {e}"
        return ans

    if ans.data is not None and ans.data.attrs.get("truncated"):
        ans.warnings.append(
            f"Result was truncated at {len(ans.data)} rows. Totals shown are partial."
        )

    # Independent pandas cross-check of single-value results.
    if p.metric is not None and ans.data is not None and len(ans.data) == 1:
        fact = con.execute("SELECT * FROM fact_sales").df()
        # Re-apply the same filters the plan used, so we compare like with like.
        for dim, val in (p.filters or {}).items():
            col = registry.dimension_column(dim)
            if col:
                fact = fact[fact[col] == val]
        ans.verification = verify_against_pandas(ans.data, fact, p.metric)
        if ans.verification.get("applicable") and not ans.verification.get("agrees"):
            ans.warnings.append(
                "SQL and pandas disagree on this figure. Do not rely on it until resolved."
            )

    # Chart it if the shape is chartable.
    if ans.data is not None and not ans.data.empty:
        num_cols = ans.data.select_dtypes("number").columns.tolist()
        cat_cols = [c for c in ans.data.columns if c not in num_cols]
        if len(ans.data) > 1 and num_cols and cat_cols:
            df = ans.data.sort_values(num_cols[0], ascending=False).head(15)
            import plotly.graph_objects as go
            fig = go.Figure(
                go.Bar(
                    x=df[cat_cols[0]].astype(str),
                    y=df[num_cols[0]],
                    marker=dict(color=charts.ACCENT),
                )
            )
            ans.figures["main"] = charts._base_layout(
                fig, f"{num_cols[0].replace('_',' ').title()} by {cat_cols[0]}"
            )

    metric_note = ""
    if p.metric:
        metric_note = f"Definition used: {p.metric.label} = {p.metric.sql}. {p.metric.definition}"
    ans.narrative = " ".join(x for x in [p.explanation, metric_note] if x)
    ans.narrative_source = "registry"
    return ans


def _run_driver_analysis(ans: Answer, question: str, con, registry, doc_context: str) -> Answer:
    """The 'why' path: contribution ranking, four-factor split, tests, narration."""
    quarters = [
        r[0] for r in con.execute(
            "SELECT DISTINCT order_quarter FROM fact_sales ORDER BY 1"
        ).fetchall()
    ]
    if len(quarters) < 2:
        ans.error = "Need at least two periods of data to analyse a change."
        return ans

    # Use the periods named in the question; otherwise the two most recent.
    named = _detect_periods(question, quarters)
    if len(named) >= 2:
        prior_period, current_period = named[0], named[1]
    elif len(named) == 1:
        idx = quarters.index(named[0])
        prior_period = quarters[idx - 1] if idx > 0 else quarters[0]
        current_period = named[0]
    else:
        prior_period, current_period = quarters[-2], quarters[-1]

    fact = con.execute(
        "SELECT * FROM fact_sales WHERE order_quarter IN (?, ?)",
        [prior_period, current_period],
    ).df()
    if fact.empty:
        ans.error = f"No data for {prior_period} or {current_period}."
        return ans

    dims = _available_dimensions(con)
    dim = _pick_dimension(question, dims)
    if dim == "segment_region":
        fact["segment_region"] = fact["segment"] + " / " + fact["region"]

    # If the question names a specific slice, explain that one rather than the
    # biggest mover. Candidate values come from the data, so this works on an
    # uploaded file whose segment names the code has never seen.
    focus = None
    for value in fact[dim].dropna().unique():
        if re.search(rf"\b{re.escape(str(value))}\b", question, re.IGNORECASE):
            focus = str(value)
            break
    if focus is None and dim == "segment_region":
        seg = next((v for v in dims.get("segment", [])
                    if re.search(rf"\b{re.escape(v)}\b", question, re.IGNORECASE)), None)
        reg = next((v for v in dims.get("region", [])
                    if re.search(rf"\b{re.escape(v)}\b", question, re.IGNORECASE)), None)
        if seg and reg:
            focus = f"{seg} / {reg}"

    result = full_driver_analysis(
        fact,
        dimension=dim,
        period_col="order_quarter",
        prior_period=prior_period,
        current_period=current_period,
        focus_slice=focus,
    )
    ans.decomposition = result
    ans.warnings.extend(result.notes)

    # Statistical validation of the focus slice.
    e = result.effects
    if e and not e.get("suppressed"):
        focus_label = e["focus_slice"]
        slice_rows = fact[fact[dim].astype(str) == str(focus_label)]
        per_order = (
            slice_rows.groupby(["order_id", "order_quarter"])["line_revenue"].sum().reset_index()
        )
        prior_vals = per_order[per_order.order_quarter == prior_period]["line_revenue"].values
        current_vals = per_order[per_order.order_quarter == current_period]["line_revenue"].values

        ans.stats.append(bootstrap_mean_difference(prior_vals, current_vals))
        # 90/91 days: unequal exposure handled properly rather than ignored.
        ans.stats.append(poisson_rate_test(len(prior_vals), 90, len(current_vals), 91))

        monthly = con.execute(
            "SELECT order_month, SUM(line_revenue) AS rev FROM fact_sales "
            "GROUP BY 1 ORDER BY 1"
        ).df()
        ans.stats.append(trend_test(monthly["rev"].tolist()))

        # Charts.
        eff_df = effects_as_frame(result)
        if not eff_df.empty:
            focus_prior = next(
                (c.prior_value for c in result.contributions if c.slice_label == focus_label), 0
            )
            focus_current = next(
                (c.current_value for c in result.contributions if c.slice_label == focus_label), 0
            )
            ans.figures["waterfall"] = charts.waterfall_chart(
                eff_df, focus_prior, focus_current, prior_period, current_period,
                title=f"What moved {focus_label}",
            )
        detail = result.effect_detail.get("category_detail")
        if detail:
            ans.figures["mix"] = charts.mix_shift_chart(detail)
        ans.figures["trend"] = charts.trend_line(
            monthly, "order_month", "rev", "Company net revenue by month",
            highlight_from=f"{current_period[:4]}-04" if current_period.endswith("Q2") else None,
        )

    ans.figures["contribution"] = charts.contribution_bar(
        result.contributions, title=f"Who moved the total, {prior_period} to {current_period}"
    )

    out = narrate(result, question=question, doc_context=doc_context, stats_results=ans.stats)
    ans.narrative = out["narrative"]
    ans.narrative_source = out["source"]
    ans.grounding = out["grounding"]
    if not out["grounding"].get("grounded", True):
        ans.warnings.append(
            "Narrative contains numbers not present in the verified fact sheet: "
            + ", ".join(out["grounding"]["ungrounded_numbers"])
        )
    return ans
