"""
registry.py
-----------
Loads semantic/metrics.yml and exposes it to the rest of the app.

Everything that needs to know "what does revenue mean" comes through here.
No SQL fragment for a KPI should ever be typed anywhere else in the codebase.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import yaml

from . import config


@dataclass
class Metric:
    """One business metric, fully specified."""

    key: str
    label: str
    sql: str
    grain: str              # 'additive' or 'non_additive'
    fmt: str                # 'currency' | 'integer' | 'percent'
    definition: str
    owner: str = ""
    caveats: List[str] = None

    @property
    def is_additive(self) -> bool:
        """Additive metrics can be summed across dimensions; ratios cannot."""
        return self.grain == "additive"


class MetricRegistry:
    """In-memory view of the semantic layer."""

    def __init__(self, raw: Dict):
        self.raw = raw
        self.default_table = raw.get("default_table", "fact_sales")
        self.dimensions = raw.get("dimensions", {})
        self.synonyms = {k.lower(): v for k, v in raw.get("synonyms", {}).items()}
        self.metrics: Dict[str, Metric] = {}
        for key, m in raw.get("metrics", {}).items():
            self.metrics[key] = Metric(
                key=key,
                label=m.get("label", key),
                sql=m["sql"],
                grain=m.get("grain", "additive"),
                fmt=m.get("format", "number"),
                definition=m.get("definition", "").strip(),
                owner=m.get("owner", ""),
                caveats=m.get("caveats", []) or [],
            )

    def get(self, key: str) -> Optional[Metric]:
        """Look up a metric by key, or by a synonym the user typed."""
        if not key:
            return None
        k = key.strip().lower()
        if k in self.metrics:
            return self.metrics[k]
        if k in self.synonyms:                 # 'sales' -> 'net_revenue'
            return self.metrics.get(self.synonyms[k])
        return None

    def resolve_from_text(self, text: str) -> Optional[Metric]:
        """
        Find a metric mentioned anywhere in a free-text question.

        Longest synonym first, so 'average order value' wins over 'value' and
        we do not match a short word inside a longer phrase.
        """
        t = text.lower()
        for phrase in sorted(self.synonyms, key=len, reverse=True):
            if phrase in t:
                return self.metrics.get(self.synonyms[phrase])
        for key in self.metrics:
            if key.replace("_", " ") in t:
                return self.metrics[key]
        return None

    def dimension_column(self, name: str) -> Optional[str]:
        """Map a dimension name ('region') to its physical column."""
        d = self.dimensions.get(name.strip().lower())
        return d["column"] if d else None

    def prompt_block(self) -> str:
        """
        Render the registry as the text block injected into the LLM prompt.

        The model sees the definition but writes SQL using the metric's sql
        expression verbatim -- it is being told the answer, not asked to derive it.
        """
        lines = ["AVAILABLE METRICS (use these expressions exactly):"]
        for m in self.metrics.values():
            lines.append(f"  {m.key}: {m.sql}   -- {m.label}, {m.grain}")
        lines.append("\nAVAILABLE DIMENSIONS:")
        for name, d in self.dimensions.items():
            lines.append(f"  {name} -> column {d['column']}  ({d['description']})")
        return "\n".join(lines)


@lru_cache(maxsize=1)
def load_registry(path: str = None) -> MetricRegistry:
    """Load and cache the registry. Cached because the UI re-reads it on every rerun."""
    path = path or config.METRICS_PATH
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return MetricRegistry(raw)


def format_value(value, fmt: str) -> str:
    """Format a number for display according to the metric's declared format."""
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if fmt == "currency":
        if abs(v) >= 1e7:
            return f"Rs {v/1e7:,.2f} Cr"     # Indian crore, matches the business audience
        if abs(v) >= 1e5:
            return f"Rs {v/1e5:,.2f} L"      # lakh
        return f"Rs {v:,.0f}"
    if fmt == "percent":
        return f"{v*100:,.1f}%"
    if fmt == "integer":
        return f"{v:,.0f}"
    return f"{v:,.2f}"
