"""
narrate.py
----------
Turns a completed analysis into English.

THE ONE RULE
  The model receives a FACT SHEET of numbers that have already been computed and
  verified. It is instructed to reuse those numbers verbatim and forbidden to
  derive new ones. Then `check_numbers_are_grounded` scans the generated text and
  flags any figure that does not appear in the fact sheet.

  That check is the difference between a tool an analyst can put their name on and
  a tool that occasionally invents a plausible number. It is also the honest
  answer to "how do you stop hallucination?" -- you do not stop the model
  hallucinating, you make hallucinations detectable and then you catch them.

  When no API key is configured, `template_narrative` produces the same content
  from a template. Less fluent, equally correct, and it means the deployed demo
  never shows a blank panel.
"""

import re
from typing import Dict, List, Optional

from . import llm
from .decomposition import DecompositionResult
from .registry import format_value

NARRATION_SYSTEM = """You are a senior business analyst writing for an executive audience.

Absolute rules:
1. Use ONLY the numbers given in the FACTS block. Never calculate a new number,
   never estimate, never round to a different figure than the one supplied.
2. If a fact is not in the FACTS block, do not state it.
3. Distinguish clearly between what the arithmetic shows (attribution) and what
   might have caused it (hypothesis). Decomposition is not causation.
4. When the CONTEXT block contains a documented policy or process change that
   lines up with the finding, mention it as a candidate explanation and name the
   source document. Do not present it as proven cause.
5. If a statistical test says a change is not significant, say so plainly. Never
   describe an insignificant movement as a decline or an improvement.
6. Write 120-180 words. Plain English. No bullet lists, no headings.
"""


def build_fact_sheet(
    result: DecompositionResult,
    stats_results: Optional[List] = None,
    currency_fmt: str = "currency",
) -> str:
    """
    Assemble every verified number into the block the model is allowed to use.

    Formatted the same way the UI formats them, so the narrative and the dashboard
    cannot quote the same quantity two different ways.
    """
    lines = [
        f"Metric: net revenue",
        f"Prior period: {result.prior_period}",
        f"Current period: {result.current_period}",
        f"Prior total: {format_value(result.prior_total, currency_fmt)}",
        f"Current total: {format_value(result.current_total, currency_fmt)}",
        f"Total change: {format_value(result.total_change, currency_fmt)}",
    ]
    if result.total_pct_change is not None:
        lines.append(f"Total change percent: {result.total_pct_change*100:.1f}%")

    lines.append("\nLargest contributors to the change:")
    for c in result.contributions[:5]:
        pct = f"{c.pct_change*100:+.1f}%" if c.pct_change is not None else "n/a"
        lines.append(
            f"  - {c.slice_label}: {format_value(c.abs_change, currency_fmt)} "
            f"({pct} of its own base), {c.contribution_share*100:.1f}% of total movement, "
            f"{c.prior_n} to {c.current_n} orders"
        )

    e = result.effects
    if e and not e.get("suppressed"):
        lines.append(f"\nDriver breakdown for {e['focus_slice']} (these four sum exactly to the change):")
        names = {
            "volume_effect": "Volume (order count)",
            "basket_effect": "Basket (units per order)",
            "mix_effect": "Mix (shift between categories)",
            "rate_effect": "Rate (price within categories)",
        }
        for k, label in names.items():
            if k in e:
                lines.append(f"  - {label}: {format_value(e[k], currency_fmt)}")

        d = result.effect_detail
        if d:
            lines.append(
                f"  Orders: {d.get('orders_prior', 0):,.0f} to {d.get('orders_current', 0):,.0f}"
            )
            lines.append(
                f"  Units per order: {d.get('units_per_order_prior', 0):.2f} to "
                f"{d.get('units_per_order_current', 0):.2f}"
            )
            lines.append(
                f"  Average selling price per unit: "
                f"{format_value(d.get('blended_asp_prior', 0), currency_fmt)} to "
                f"{format_value(d.get('blended_asp_current', 0), currency_fmt)}"
            )

    if stats_results:
        lines.append("\nStatistical tests:")
        for t in stats_results:
            lines.append(f"  - {t.test_name}: {t.verdict}")

    if result.notes:
        lines.append("\nCaveats that must be reflected in the narrative:")
        for n in result.notes:
            lines.append(f"  - {n}")

    return "\n".join(lines)


def template_narrative(result: DecompositionResult, stats_results: Optional[List] = None) -> str:
    """
    Deterministic narrative used when no model is available.

    Reads more mechanically than the model version, but every sentence is
    generated from a verified number, so it is never wrong.
    """
    fmt = "currency"
    direction = "fell" if result.total_change < 0 else "rose"
    pct = f" ({result.total_pct_change*100:+.1f}%)" if result.total_pct_change is not None else ""

    parts = [
        f"Net revenue {direction} from {format_value(result.prior_total, fmt)} in "
        f"{result.prior_period} to {format_value(result.current_total, fmt)} in "
        f"{result.current_period}, a change of {format_value(result.total_change, fmt)}{pct}."
    ]

    if result.contributions:
        top = result.contributions[0]
        parts.append(
            f"The largest single contributor was {top.slice_label}, which accounts for "
            f"{abs(top.contribution_share)*100:.0f}% of all movement in the period "
            f"({format_value(top.abs_change, fmt)}, on {top.prior_n} to {top.current_n} orders)."
        )

    e = result.effects
    if e and not e.get("suppressed"):
        ranked = sorted(
            [(k, v) for k, v in e.items() if k.endswith("_effect")],
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        readable = {
            "volume_effect": "fewer orders",
            "basket_effect": "a change in units per order",
            "mix_effect": "a shift in category mix toward different-priced products",
            "rate_effect": "a change in selling price within categories",
        }
        lead_k, lead_v = ranked[0]
        second_k, second_v = ranked[1]
        parts.append(
            f"Decomposing that movement, the dominant driver is "
            f"{readable.get(lead_k, lead_k)} at {format_value(lead_v, fmt)}, followed by "
            f"{readable.get(second_k, second_k)} at {format_value(second_v, fmt)}."
        )

    if stats_results:
        # Verdicts are complete sentences already, so they are appended as their
        # own sentences rather than spliced into one. Concatenating them behind a
        # lead-in phrase produced things like "Statistically, The average is...".
        sig = [t for t in stats_results if t.significant]
        insig = [t for t in stats_results if not t.significant]
        if sig:
            parts.append("On the statistical tests:")
            parts.extend(t.verdict for t in sig[:2])
        if insig:
            parts.append("Against that:")
            parts.extend(t.verdict for t in insig[:1])

    parts.append(
        "This breakdown is an attribution of the arithmetic, not a causal finding. "
        "Confirm against the policy log before acting on it."
    )
    return " ".join(parts)


def extract_numbers(text: str) -> List[str]:
    """
    Pull every number-like token out of a piece of text.

    Used by the grounding check below. Normalised to bare digits so that
    'Rs 1,23,456' and '123456' compare equal.
    """
    raw = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return [r.replace(",", "").rstrip(".") for r in raw]


def check_numbers_are_grounded(narrative: str, fact_sheet: str, tolerance: float = 0.02) -> Dict:
    """
    Flag any number in the narrative that does not appear in the fact sheet.

    Matching is approximate because the model legitimately rounds: "6.1%" for
    "6.13%" is fine, an invented "8.4%" is not. Anything within `tolerance`
    relative difference of a fact-sheet number counts as grounded.

    Small integers (0-100) are excluded from the check because they show up as
    ordinary prose ("the four drivers", "in Q2") and would produce constant false
    positives. This is a real limitation, and it is the first thing to fix if the
    check ever misses something -- see README, Known limitations.
    """
    fact_numbers = [float(n) for n in extract_numbers(fact_sheet) if n not in ("", "-", ".")]
    ungrounded = []

    for token in extract_numbers(narrative):
        if token in ("", "-", "."):
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if abs(value) <= 100 and float(value).is_integer():
            continue                       # ordinary prose integers, skip
        # Compare MAGNITUDES. A fact sheet records a decline as -3.17, while
        # correct English says "fell by 3.17" -- the sign lives in the verb, not
        # the numeral. Matching on signed values flagged every well-written
        # sentence about a decline as a hallucination.
        matched = any(
            abs(abs(value) - abs(f)) <= max(abs(f) * tolerance, 0.01) for f in fact_numbers
        )
        if not matched:
            ungrounded.append(token)

    return {
        "grounded": len(ungrounded) == 0,
        "ungrounded_numbers": ungrounded,
        "checked": True,
    }


def narrate(
    result: DecompositionResult,
    question: str = "",
    doc_context: str = "",
    stats_results: Optional[List] = None,
) -> Dict:
    """
    Produce the final narrative plus its grounding verdict.

    Returns: narrative, source ('llm' or 'template'), grounding, fact_sheet.
    The UI shows the grounding verdict to the user. Hiding a failed check would
    defeat the point of running it.
    """
    fact_sheet = build_fact_sheet(result, stats_results)

    # Do not narrate an analysis that failed its own reconciliation check.
    if not result.is_trustworthy:
        return {
            "narrative": (
                "The decomposition did not reconcile, so no narrative was generated. "
                + " ".join(result.notes)
            ),
            "source": "blocked",
            "grounding": {"grounded": True, "ungrounded_numbers": [], "checked": False},
            "fact_sheet": fact_sheet,
        }

    prompt = f"""QUESTION: {question or 'What changed and why?'}

FACTS (every number you may use):
{fact_sheet}

CONTEXT retrieved from the company's business documentation:
{doc_context or '(none retrieved)'}

Write the analysis."""

    resp = llm.complete(prompt, system=NARRATION_SYSTEM, temperature=0.2, max_tokens=700)

    if not resp.ok or not resp.text:
        return {
            "narrative": template_narrative(result, stats_results),
            "source": "template",
            "grounding": {"grounded": True, "ungrounded_numbers": [], "checked": False},
            "fact_sheet": fact_sheet,
            "llm_error": resp.error,
        }

    grounding = check_numbers_are_grounded(resp.text, fact_sheet)
    return {
        "narrative": resp.text,
        "source": "llm",
        "grounding": grounding,
        "fact_sheet": fact_sheet,
    }
