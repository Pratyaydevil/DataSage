"""
sql_guard.py
------------
Nothing an LLM writes reaches the database without passing through this file.

Threat model -- what we are actually defending against:
  1. Prompt injection. A user (or a value inside a business document we retrieved)
     tells the model to drop a table. Realistic once RAG is in the loop, because
     retrieved text enters the same prompt as the instructions.
  2. Runaway queries. A cross join that returns 40 million rows and kills the
     free-tier container.
  3. Quiet wrong answers. A query against a table that is not fact_sales, or one
     that invents a column, produces a number nobody can reconcile.

Defence in depth -- three independent layers, because any single one can be bypassed:
  Layer 1 (here)              : statement allowlist and keyword denylist
  Layer 2 (warehouse.connect) : the connection itself is opened read-only
  Layer 3 (executor)          : row cap and timeout

An interview question you will get: "why not just use a read-only user and skip
the regex?" Because a read-only connection stops damage, not nonsense. A SELECT
against the wrong table is perfectly legal and completely wrong. The parser layer
is for correctness; the read-only layer is for safety.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from . import config


# Statements that modify anything. Blocked outright.
FORBIDDEN_KEYWORDS = [
    "insert", "update", "delete", "drop", "truncate", "alter", "create",
    "replace", "grant", "revoke", "attach", "detach", "copy", "export",
    "install", "load", "pragma", "set", "call", "vacuum",
]

# Tables and views the generated SQL is allowed to touch.
ALLOWED_TABLES = {"fact_sales", "customers", "orders", "order_items", "products"}


@dataclass
class GuardResult:
    """Outcome of validating one generated query."""

    ok: bool
    sql: str
    reason: str = ""
    warnings: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


def _strip_comments(sql: str) -> str:
    """
    Remove SQL comments before checking keywords.

    Necessary because `SELECT 1 -- ; DROP TABLE x` hides a payload from a naive
    keyword scan, and some drivers will happily execute what follows.
    """
    sql = re.sub(r"--[^\n]*", " ", sql)             # line comments
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)  # block comments
    return sql


def validate(sql: str) -> GuardResult:
    """Run every check. Returns ok=False with a human-readable reason on failure."""
    if not sql or not sql.strip():
        return GuardResult(False, sql, "Empty query.")

    cleaned = _strip_comments(sql).strip().rstrip(";").strip()
    lowered = cleaned.lower()

    # 1. Must be a single statement. A semicolon in the middle means stacked queries.
    if ";" in cleaned:
        return GuardResult(False, sql, "Multiple statements are not allowed.")

    # 2. Must start with SELECT or WITH (a CTE).
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return GuardResult(False, sql, "Only SELECT and WITH queries are permitted.")

    # 3. No write or DDL keywords anywhere. \b so 'created_at' does not trip 'create'.
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", lowered):
            return GuardResult(False, sql, f"Forbidden keyword detected: {kw.upper()}")

    # 4. Every table referenced must be on the allowlist.
    referenced = set(re.findall(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)", lowered))
    # Subtract CTE names, which are defined inside the query and are not real tables.
    cte_names = set(re.findall(r"(?:with|,)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s*\(", lowered))
    unknown = referenced - ALLOWED_TABLES - cte_names
    if unknown:
        return GuardResult(False, sql, f"Query references unknown tables: {sorted(unknown)}")

    warnings = []

    # 5. Warn on a missing LIMIT for a non-aggregated query. Not fatal -- the
    #    executor caps rows anyway -- but worth surfacing in the UI.
    if " group by " not in lowered and " limit " not in lowered:
        warnings.append("No GROUP BY and no LIMIT: the row cap will be applied.")

    # 6. SELECT * on the fact table pulls 20 columns nobody asked for.
    if re.search(r"select\s+\*", lowered):
        warnings.append("SELECT * returns every column; prefer naming the columns you need.")

    return GuardResult(True, cleaned, "", warnings)


def execute(
    sql: str,
    con,
    max_rows: int = None,
) -> pd.DataFrame:
    """
    Validate, then run. Raises ValueError if the guard rejects the query.

    `con` must already be a read-only connection (warehouse.connect defaults to it).
    """
    max_rows = max_rows or config.MAX_ROWS_RETURNED
    guard = validate(sql)
    if not guard.ok:
        raise ValueError(f"Query blocked by SQL guard: {guard.reason}")

    # Wrap in an outer LIMIT so even a valid query cannot return unbounded rows.
    wrapped = f"SELECT * FROM ({guard.sql}) AS _guarded LIMIT {max_rows}"
    df = con.execute(wrapped).df()

    if len(df) == max_rows:
        # The caller must know the result was cut off, or they will report a
        # partial aggregate as if it were the whole thing.
        df.attrs["truncated"] = True
    return df
