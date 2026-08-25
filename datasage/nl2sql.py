"""
nl2sql.py
---------
Turns an English question into a validated SQL query.

TWO PATHS, ON PURPOSE
  Path A (rules)  -- a deterministic planner that handles the common shapes:
                     "<metric> by <dimension> in <period>". Runs first, costs
                     nothing, and is correct every time it fires.
  Path B (LLM)    -- handles everything the rules miss.

  Rules first is not a fallback hierarchy, it is a cost and reliability decision.
  Roughly half the questions a BI tool receives are structurally simple, and
  paying a model to re-derive `SUM(line_revenue) GROUP BY region` on every one of
  them is slower, more expensive, and less reliable than a lookup.

WHAT THE MODEL IS AND IS NOT ALLOWED TO DO
  It picks a metric KEY from the registry and assembles a query from expressions
  the registry supplies. It does not invent an aggregate. If it emits SQL that
  references an unknown table or a write keyword, sql_guard rejects it and we
  report the failure rather than silently retrying until something executes --
  a retry loop that stops at "it ran" optimises for running, not for being right.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import llm
from .registry import Metric, MetricRegistry, load_registry


@dataclass
class QueryPlan:
    """Everything downstream needs to run and explain a query."""

    sql: str
    metric: Optional[Metric]
    dimensions: List[str] = field(default_factory=list)
    filters: Dict[str, str] = field(default_factory=dict)
    source: str = "rules"          # 'rules' | 'llm' | 'failed'
    explanation: str = ""
    llm_error: str = ""


# ---------------------------------------------------------------------------
# Path A: the deterministic planner
# ---------------------------------------------------------------------------
# Words in the question that map onto a grouping dimension.
DIMENSION_HINTS = {
    "segment": ["segment", "segments", "customer type"],
    "region": ["region", "regions", "geography", "geo"],
    "category": ["category", "categories", "product line", "product"],
    "channel": ["channel", "channels"],
    # Time dimensions require an explicit "group by time" phrase. Without this,
    # "revenue in Q2 2026" would both FILTER to Q2 and GROUP BY quarter, which is
    # redundant at best and wrong the moment the filter spans two quarters.
    "quarter": ["by quarter", "quarterly", "per quarter", "each quarter"],
    "month": ["by month", "monthly", "per month", "each month", "over time", "trend"],
    "account_manager": ["account manager", "am", "rep"],
}

# Words that signal a forecast or prediction. This system has no forecasting
# model, so these questions must be refused rather than answered with history.
FORECAST_PATTERN = re.compile(
    r"\b(will\s+\w+\s+be|forecast|predict|projection|project(ed)?|next\s+(quarter|month|year|week)|"
    r"expect(ed)?\s+to|going\s+to\s+be|future|outlook)\b",
    re.IGNORECASE,
)

# Literal filter values we can recognise without a model.
VALUE_HINTS = {
    "segment": ["Enterprise", "SMB", "Consumer"],
    "region": ["North", "South", "East", "West"],
    "category": ["Hardware", "Software", "Services", "Accessories"],
    "channel": ["Direct", "Partner", "Online"],
}


def _find_dimensions(question: str, registry: MetricRegistry,
                     extra_aliases: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """
    Detect which dimensions the question wants to group by.

    Matching is on WORD BOUNDARIES, not substrings. This is not pedantry: with
    plain `in` matching, the account-manager hint "am" fires on "c-am-e from",
    so "How many orders came from the West region?" silently grouped by all 25
    account managers and returned 25 rows instead of 1. The eval harness caught
    it; a demo of three hand-picked questions would not have.
    """
    q = question.lower()
    found = []
    hint_map = {d: list(h) for d, h in DIMENSION_HINTS.items()}
    for dim, extra in (extra_aliases or {}).items():
        hint_map.setdefault(dim, []).extend(extra)
    for dim, hints in hint_map.items():
        for h in hints:
            if re.search(rf"\b{re.escape(h)}\b", q) and registry.dimension_column(dim):
                found.append(dim)
                break
    return found


def _find_filters(question: str) -> Dict[str, str]:
    """Detect literal filter values such as 'SMB' or 'West'."""
    filters: Dict[str, str] = {}
    for dim, values in VALUE_HINTS.items():
        for v in values:
            # Word boundaries so 'West' does not match inside 'Western'.
            if re.search(rf"\b{v}\b", question, flags=re.IGNORECASE):
                filters[dim] = v
    return filters


def _find_periods(question: str) -> List[str]:
    """Extract explicit period labels such as 2026-Q2, Q2 2026 or 2026-04."""
    periods = []
    for m in re.finditer(r"\b(20\d{2})[-\s]?Q([1-4])\b", question, flags=re.IGNORECASE):
        periods.append(f"{m.group(1)}-Q{m.group(2)}")
    for m in re.finditer(r"\bQ([1-4])[-\s]?(20\d{2})\b", question, flags=re.IGNORECASE):
        periods.append(f"{m.group(2)}-Q{m.group(1)}")
    for m in re.finditer(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", question):
        periods.append(m.group(0))
    # Preserve order but drop repeats.
    return list(dict.fromkeys(periods))


def plan_with_rules(question: str, registry: MetricRegistry,
                    extra_aliases: Optional[Dict[str, List[str]]] = None) -> Optional[QueryPlan]:
    """
    Try to build the query without a model. Returns None if the question is not
    a shape the rules confidently cover -- returning None is the right answer far
    more often than guessing.
    """
    # Refuse forecasting outright. There is no forecasting model in this system,
    # and answering "what will revenue be next quarter?" with a historical total
    # is worse than refusing: it looks like an answer. The eval caught this one
    # too -- the rules planner happily matched the word "revenue" and returned
    # the all-time sum.
    if FORECAST_PATTERN.search(question):
        return QueryPlan(
            sql="", metric=None, source="refused",
            explanation=(
                "This asks for a forecast. DataSage reports and explains what has "
                "already happened; it has no forecasting model, so answering with a "
                "historical figure would be misleading."
            ),
        )

    metric = registry.resolve_from_text(question)
    if metric is None:
        return None                      # no recognised metric: hand over to the LLM

    dims = _find_dimensions(question, registry, extra_aliases)
    filters = _find_filters(question)
    periods = _find_periods(question)

    # Anything asking "why", or comparing two periods, needs the decomposition
    # engine rather than a single aggregate. Do not pretend a GROUP BY answers it.
    if re.search(r"\b(why|reason|driver|cause|explain|because)\b", question, re.IGNORECASE):
        return None
    if len(periods) >= 2:
        return None

    select_parts, group_parts = [], []
    for d in dims:
        col = registry.dimension_column(d)
        select_parts.append(col)
        group_parts.append(col)
    select_parts.append(f"{metric.sql} AS {metric.key}")

    where = []
    for dim, val in filters.items():
        col = registry.dimension_column(dim)
        if col:
            where.append(f"{col} = '{val}'")   # values come from a fixed allowlist above
    if periods:
        col = "order_quarter" if "Q" in periods[0] else "order_month"
        where.append(f"{col} = '{periods[0]}'")

    sql = f"SELECT {', '.join(select_parts)}\nFROM fact_sales"
    if where:
        sql += "\nWHERE " + " AND ".join(where)
    if group_parts:
        sql += f"\nGROUP BY {', '.join(group_parts)}"
        sql += f"\nORDER BY {metric.key} DESC"
    sql += "\nLIMIT 200"

    return QueryPlan(
        sql=sql,
        metric=metric,
        dimensions=dims,
        filters=filters,
        source="rules",
        explanation=(
            f"Matched metric '{metric.label}' from the registry"
            + (f", grouped by {', '.join(dims)}" if dims else "")
            + (f", filtered to {filters}" if filters else "")
            + (f", period {periods[0]}" if periods else "")
            + ". No model call was needed."
        ),
    )


# ---------------------------------------------------------------------------
# Path B: the model planner
# ---------------------------------------------------------------------------
SQL_SYSTEM_PROMPT = """You are a SQL generator for a DuckDB analytics warehouse.

Rules you must follow exactly:
1. Output ONE SELECT query and nothing else. No prose, no explanation.
2. Query only the view `fact_sales`. Never reference any other table.
3. For any business metric, copy the SQL expression from the metric list verbatim.
   Do not invent your own aggregate expression.
4. Never write INSERT, UPDATE, DELETE, DROP, CREATE, ALTER or any other statement
   that is not a SELECT.
5. Always add a LIMIT unless the query has a GROUP BY.
6. Quarter labels look like '2026-Q2'. Month labels look like '2026-04'.
7. If the question cannot be answered from the available columns, output exactly:
   CANNOT_ANSWER
"""


def plan_with_llm(question: str, registry: MetricRegistry, schema: str) -> QueryPlan:
    """Ask the model for SQL, then hand it straight to the guard."""
    prompt = f"""{schema}

{registry.prompt_block()}

QUESTION: {question}

Return only the SQL query."""

    resp = llm.complete(prompt, system=SQL_SYSTEM_PROMPT, temperature=0.0, max_tokens=600)
    if not resp.ok:
        return QueryPlan(sql="", metric=None, source="failed",
                         explanation="Model unavailable and the rules planner did not match.",
                         llm_error=resp.error)

    if "CANNOT_ANSWER" in resp.text.upper():
        return QueryPlan(sql="", metric=None, source="failed",
                         explanation="The model judged this unanswerable from the available columns.")

    sql = llm.extract_sql(resp.text)
    if not sql:
        return QueryPlan(sql="", metric=None, source="failed",
                         explanation="No SQL could be extracted from the model response.",
                         llm_error=resp.text[:200])

    return QueryPlan(
        sql=sql,
        metric=registry.resolve_from_text(question),
        source="llm",
        explanation="Generated by the model, then validated by the SQL guard.",
    )


def plan(question: str, schema: str, registry: MetricRegistry = None,
         extra_aliases: Optional[Dict[str, List[str]]] = None) -> QueryPlan:
    """Public entry point: rules first, model second."""
    registry = registry or load_registry()
    rules_plan = plan_with_rules(question, registry, extra_aliases)
    if rules_plan is not None:
        return rules_plan
    return plan_with_llm(question, registry, schema)
