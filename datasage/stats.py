"""
stats.py
--------
Answers the question every driver analysis must survive: "is that a real change,
or is it noise?"

Without this file the tool is a very confident random-number generator. A 12%
quarter-on-quarter swing on 40 orders of heavy-tailed revenue is not a finding.

Three tests, each for a different shape of question:
  1. bootstrap_mean_difference -- did average order value really move?
     Revenue is right-skewed (a few huge orders dominate), so a t-test's
     normality assumption is shaky. The bootstrap makes no such assumption.
  2. poisson_rate_test         -- did order COUNT really fall?
     Counts over a fixed window are Poisson-ish, so we compare rates properly
     instead of eyeballing "761 vs 603".
  3. trend_test                -- is a time series actually trending?
     Mann-Kendall, which is rank based and therefore robust to outliers.

All three return a plain-English verdict, because a p-value alone gets
misread by every stakeholder who has ever seen one.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy import stats as sps


@dataclass
class TestResult:
    """A statistical verdict in a form the narration layer can use directly."""

    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float]        # the practical magnitude, not just significance
    ci_low: Optional[float]
    ci_high: Optional[float]
    significant: bool
    verdict: str                        # plain English, safe to show a stakeholder
    n_prior: int = 0
    n_current: int = 0


def bootstrap_mean_difference(
    prior: np.ndarray,
    current: np.ndarray,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> TestResult:
    """
    Bootstrap confidence interval for the difference in means.

    Method: resample both groups with replacement n_boot times, recompute the
    difference each time, then read the 2.5th and 97.5th percentiles. If that
    interval excludes zero, the difference is significant at alpha.

    Why bootstrap and not a t-test: order values are heavily right-skewed, and a
    t-test on skewed data with unequal variance gives an over-confident interval.
    """
    prior = np.asarray(prior, dtype=float)
    current = np.asarray(current, dtype=float)
    prior = prior[~np.isnan(prior)]
    current = current[~np.isnan(current)]

    if len(prior) < 10 or len(current) < 10:
        return TestResult(
            "bootstrap_mean_difference", np.nan, np.nan, None, None, None, False,
            f"Not enough data to test ({len(prior)} vs {len(current)} observations; "
            f"need at least 10 in each).",
            len(prior), len(current),
        )

    rng = np.random.default_rng(seed)     # seeded so the same answer appears twice
    observed = current.mean() - prior.mean()

    # Vectorised resampling: draw all bootstrap indices at once rather than looping.
    boot_prior = rng.choice(prior, size=(n_boot, len(prior)), replace=True).mean(axis=1)
    boot_current = rng.choice(current, size=(n_boot, len(current)), replace=True).mean(axis=1)
    diffs = boot_current - boot_prior

    ci_low, ci_high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    significant = bool(ci_low > 0 or ci_high < 0)   # interval excludes zero

    # Two-sided bootstrap p-value: how often does the resampled difference land
    # on the opposite side of zero from what we observed?
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    p = float(min(p, 1.0))

    # Cohen's d for effect size. Significance says "real"; effect size says "big".
    pooled_sd = np.sqrt((prior.var(ddof=1) + current.var(ddof=1)) / 2)
    d = float(observed / pooled_sd) if pooled_sd > 0 else 0.0

    direction = "lower" if observed < 0 else "higher"
    if significant:
        verdict = (
            f"The average is {abs(observed):,.0f} {direction} and this is statistically "
            f"significant (95% CI {ci_low:,.0f} to {ci_high:,.0f}, p={p:.4f})."
        )
    else:
        verdict = (
            f"The average moved by {observed:,.0f}, but the 95% interval "
            f"({ci_low:,.0f} to {ci_high:,.0f}) includes zero. Not distinguishable "
            f"from noise -- do not report this as a real change."
        )

    return TestResult(
        "bootstrap_mean_difference", float(observed), p, d,
        float(ci_low), float(ci_high), significant, verdict,
        len(prior), len(current),
    )


def poisson_rate_test(
    count_prior: int,
    exposure_prior: float,
    count_current: int,
    exposure_current: float,
    alpha: float = 0.05,
) -> TestResult:
    """
    Test whether an event RATE changed, given possibly unequal exposure windows.

    `exposure` is the number of days (or customers, or whatever the denominator
    is). This matters: Q1 has 90 days and Q2 has 91, so comparing raw counts
    quietly builds in a 1% bias. Small, but it is exactly the kind of detail an
    interviewer probes.

    Uses a binomial exact test on the split of total events between the two
    periods, which is the standard conditional test for two Poisson rates.
    """
    if exposure_prior <= 0 or exposure_current <= 0:
        return TestResult("poisson_rate_test", np.nan, np.nan, None, None, None, False,
                          "Exposure must be positive.", count_prior, count_current)

    total = count_prior + count_current
    if total < 20:
        return TestResult("poisson_rate_test", np.nan, np.nan, None, None, None, False,
                          f"Only {total} events in total -- too few to test a rate change.",
                          count_prior, count_current)

    # Under the null of equal rates, the share of events falling in the current
    # period is exposure_current / total_exposure.
    expected_share = exposure_current / (exposure_prior + exposure_current)
    res = sps.binomtest(count_current, total, expected_share, alternative="two-sided")
    p = float(res.pvalue)

    rate_prior = count_prior / exposure_prior
    rate_current = count_current / exposure_current
    rate_ratio = (rate_current / rate_prior) if rate_prior > 0 else np.nan

    # Confidence interval on the rate ratio via the CI on the event share.
    ci = res.proportion_ci(confidence_level=1 - alpha)
    def share_to_ratio(s):
        """Convert a share of events into a rate ratio."""
        if s <= 0 or s >= 1:
            return np.nan
        return (s / (1 - s)) * (exposure_prior / exposure_current)

    ci_low, ci_high = share_to_ratio(ci.low), share_to_ratio(ci.high)
    significant = bool(p < alpha)

    pct = (rate_ratio - 1) * 100
    if significant:
        verdict = (
            f"Order rate changed by {pct:+.1f}% ({rate_prior:.2f} to {rate_current:.2f} "
            f"per unit of exposure). Significant, p={p:.4f}."
        )
    else:
        verdict = (
            f"Order rate moved {pct:+.1f}%, but p={p:.4f}. Consistent with normal "
            f"fluctuation -- treat as flat."
        )

    return TestResult(
        "poisson_rate_test", float(rate_ratio), p, float(pct),
        float(ci_low) if ci_low == ci_low else None,
        float(ci_high) if ci_high == ci_high else None,
        significant, verdict, int(count_prior), int(count_current),
    )


def trend_test(series: List[float], alpha: float = 0.05) -> TestResult:
    """
    Mann-Kendall test: is there a monotonic trend in this time series?

    Rank based, so one freak month does not manufacture a trend. Used on the
    monthly series behind any "revenue is declining" claim, because two points
    make a line but they do not make a trend.
    """
    y = np.asarray([v for v in series if v == v], dtype=float)
    n = len(y)
    if n < 6:
        return TestResult("mann_kendall", np.nan, np.nan, None, None, None, False,
                          f"Only {n} periods -- need at least 6 to claim a trend.", n, n)

    # S = count of concordant pairs minus discordant pairs.
    s = 0
    for i in range(n - 1):
        s += np.sign(y[i + 1:] - y[i]).sum()

    # Variance of S under the null of no trend (no-ties formula).
    var_s = n * (n - 1) * (2 * n + 5) / 18.0

    # Continuity correction, then a normal approximation.
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0
    p = float(2 * (1 - sps.norm.cdf(abs(z))))

    # Sen's slope: the median of all pairwise slopes. Robust to outliers.
    slopes = [
        (y[j] - y[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)
    ]
    sen_slope = float(np.median(slopes))

    significant = bool(p < alpha)
    direction = "downward" if sen_slope < 0 else "upward"
    if significant:
        verdict = (
            f"Significant {direction} trend across {n} periods "
            f"(Sen's slope {sen_slope:,.0f} per period, p={p:.4f})."
        )
    else:
        verdict = (
            f"No statistically significant trend across {n} periods (p={p:.4f}). "
            f"The movement is within normal variation."
        )

    return TestResult("mann_kendall", float(z), p, sen_slope, None, None,
                      significant, verdict, n, n)
