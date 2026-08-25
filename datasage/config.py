"""
config.py
---------
One place for every path and tunable setting. Nothing else in the codebase should
build a file path by hand -- if it does, deployment on a different machine breaks.
"""

import os

# Project root = one directory above this package.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(ROOT, "data", "raw")            # dirty source files land here
WAREHOUSE_PATH = os.path.join(ROOT, "data", "northpeak.duckdb")  # the analytical DB
METRICS_PATH = os.path.join(ROOT, "semantic", "metrics.yml")     # metric registry
DOCS_DIR = os.path.join(ROOT, "semantic", "docs")      # business docs for retrieval
EVAL_PATH = os.path.join(ROOT, "eval", "questions.yml")

# --- LLM settings -----------------------------------------------------------
# The app must run with NO key at all (deterministic fallback planner). A missing
# key degrades the narration quality; it never crashes the app. That is the whole
# point of separating "compute the number" from "write the sentence".
LLM_PROVIDER = os.getenv("DATASAGE_LLM_PROVIDER", "gemini")  # gemini | anthropic | none
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GEMINI_MODEL = os.getenv("DATASAGE_GEMINI_MODEL", "gemini-2.0-flash")
ANTHROPIC_MODEL = os.getenv("DATASAGE_ANTHROPIC_MODEL", "claude-sonnet-4-5")

# --- Safety limits ----------------------------------------------------------
MAX_ROWS_RETURNED = 5000        # hard cap so a bad query cannot blow up memory
SQL_TIMEOUT_SECONDS = 20        # DuckDB query watchdog
MIN_SEGMENT_ORDERS = 30         # below this, we refuse to call a change significant


def llm_available() -> bool:
    """True only if a provider AND its key are both configured."""
    if LLM_PROVIDER == "gemini":
        return bool(GEMINI_API_KEY)
    if LLM_PROVIDER == "anthropic":
        return bool(ANTHROPIC_API_KEY)
    return False
