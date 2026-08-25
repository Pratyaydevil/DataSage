"""
test_datasage.py
----------------
The tests that matter. Not coverage theatre -- each one pins down a property the
project's claims depend on.

Run:  pytest tests/ -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasage.clean import CleaningReport, clean_order_items, clean_orders
from datasage.decomposition import (
    _shapley_three_factor,
    contribution_analysis,
    four_factor_decomposition,
)
from datasage.narrate import check_numbers_are_grounded
from datasage.registry import load_registry
from datasage.sql_guard import validate
from datasage.stats import bootstrap_mean_difference, poisson_rate_test


# ===========================================================================
# The decomposition maths. If these break, every number the tool reports is
# suspect, so they are the first tests in the file.
# ===========================================================================
class TestShapley:
    def test_three_factor_reconciles_exactly(self):
        """The three effects must sum to the total change in the product."""
        x0, y0, z0 = 100.0, 3.5, 42.0
        x1, y1, z1 = 85.0, 3.9, 31.0
        eff = _shapley_three_factor(x0, y0, z0, x1, y1, z1)
        total = x1 * y1 * z1 - x0 * y0 * z0
        assert eff["x_effect"] + eff["y_effect"] + eff["z_effect"] == pytest.approx(total, rel=1e-12)

    def test_order_independence(self):
        """
        Shapley is symmetric: swapping which factor we call 'x' and which we call
        'y' must swap their effects, not change their magnitudes. This is the
        property the naive sequential decomposition does NOT have, and the whole
        reason for using Shapley.
        """
        a = _shapley_three_factor(10.0, 2.0, 5.0, 8.0, 3.0, 4.0)
        b = _shapley_three_factor(2.0, 10.0, 5.0, 3.0, 8.0, 4.0)   # x and y swapped
        assert a["x_effect"] == pytest.approx(b["y_effect"])
        assert a["y_effect"] == pytest.approx(b["x_effect"])
        assert a["z_effect"] == pytest.approx(b["z_effect"])

    def test_zero_change_gives_zero_effects(self):
        eff = _shapley_three_factor(5.0, 6.0, 7.0, 5.0, 6.0, 7.0)
        assert all(v == pytest.approx(0.0) for v in eff.values())


def _make_lines(rows):
    """Small helper to build order-line frames for the decomposition tests."""
    return pd.DataFrame(
        rows, columns=["order_id", "category", "quantity", "line_revenue"]
    )


class TestFourFactor:
    def test_pure_volume_change_isolates_to_volume(self):
        """
        Halve the number of orders while holding basket size and price constant.
        The entire change must land on the volume effect and nowhere else.
        """
        prior = _make_lines([
            ("o1", "A", 2, 200.0), ("o2", "A", 2, 200.0),
            ("o3", "A", 2, 200.0), ("o4", "A", 2, 200.0),
        ])
        current = _make_lines([("o1", "A", 2, 200.0), ("o2", "A", 2, 200.0)])
        d = four_factor_decomposition(prior, current)

        assert d["total_change"] == pytest.approx(-400.0)
        assert d["volume_effect"] == pytest.approx(-400.0)
        assert d["basket_effect"] == pytest.approx(0.0, abs=1e-9)
        assert d["mix_effect"] == pytest.approx(0.0, abs=1e-9)
        assert d["rate_effect"] == pytest.approx(0.0, abs=1e-9)

    def test_pure_rate_change_isolates_to_rate(self):
        """Same orders, same units, same mix -- only the price per unit drops."""
        prior = _make_lines([("o1", "A", 2, 200.0), ("o2", "A", 2, 200.0)])
        current = _make_lines([("o1", "A", 2, 100.0), ("o2", "A", 2, 100.0)])
        d = four_factor_decomposition(prior, current)

        assert d["rate_effect"] == pytest.approx(-200.0)
        assert d["volume_effect"] == pytest.approx(0.0, abs=1e-9)
        assert d["basket_effect"] == pytest.approx(0.0, abs=1e-9)
        assert d["mix_effect"] == pytest.approx(0.0, abs=1e-9)

    def test_pure_mix_shift_isolates_to_mix(self):
        """
        Same order count, same total units, same price within each category --
        buyers simply move from the expensive category to the cheap one.
        """
        prior = _make_lines([("o1", "EXPENSIVE", 2, 200.0), ("o2", "CHEAP", 2, 20.0)])
        current = _make_lines([("o1", "CHEAP", 2, 20.0), ("o2", "CHEAP", 2, 20.0)])
        d = four_factor_decomposition(prior, current)

        assert d["mix_effect"] == pytest.approx(d["total_change"], rel=1e-9)
        assert d["volume_effect"] == pytest.approx(0.0, abs=1e-9)
        assert d["rate_effect"] == pytest.approx(0.0, abs=1e-9)

    def test_always_reconciles_on_random_data(self):
        """
        Property test: for 200 random scenarios the four effects must sum to the
        actual change. A decomposition that only reconciles on tidy examples is
        not a decomposition.
        """
        rng = np.random.default_rng(7)
        for _ in range(200):
            def rand_lines(n_orders):
                rows = []
                for i in range(n_orders):
                    for _ in range(rng.integers(1, 4)):
                        cat = rng.choice(["A", "B", "C"])
                        qty = int(rng.integers(1, 6))
                        rows.append((f"o{i}", cat, qty, float(qty * rng.uniform(5, 500))))
                return _make_lines(rows)

            prior = rand_lines(int(rng.integers(5, 40)))
            current = rand_lines(int(rng.integers(5, 40)))
            d = four_factor_decomposition(prior, current)
            summed = (d["volume_effect"] + d["basket_effect"]
                      + d["mix_effect"] + d["rate_effect"])
            assert summed == pytest.approx(d["total_change"], rel=1e-7, abs=1e-6)

    def test_empty_period_does_not_crash(self):
        """A slice that went to zero is a finding, not a division-by-zero."""
        prior = _make_lines([("o1", "A", 2, 200.0)])
        current = _make_lines([])
        d = four_factor_decomposition(prior, current)
        assert d["total_change"] == pytest.approx(-200.0)


class TestContribution:
    def test_contributions_sum_to_total(self):
        df = pd.DataFrame({
            "region": ["N", "S", "N", "S"],
            "quarter": ["Q1", "Q1", "Q2", "Q2"],
            "revenue": [100.0, 200.0, 80.0, 260.0],
        })
        r = contribution_analysis(df, "region", "revenue", "quarter", "Q1", "Q2")
        assert r.total_change == pytest.approx(40.0)
        assert sum(c.abs_change for c in r.contributions) == pytest.approx(40.0)
        assert r.is_trustworthy

    def test_slice_missing_in_one_period_is_kept(self):
        """A segment that churned to zero must appear, not be silently dropped."""
        df = pd.DataFrame({
            "region": ["N", "S", "N"],
            "quarter": ["Q1", "Q1", "Q2"],
            "revenue": [100.0, 200.0, 100.0],
        })
        r = contribution_analysis(df, "region", "revenue", "quarter", "Q1", "Q2")
        labels = {c.slice_label for c in r.contributions}
        assert "S" in labels
        south = next(c for c in r.contributions if c.slice_label == "S")
        assert south.current_value == pytest.approx(0.0)
        assert south.abs_change == pytest.approx(-200.0)

    def test_zero_base_gives_none_not_infinity(self):
        df = pd.DataFrame({
            "region": ["N", "N"], "quarter": ["Q1", "Q2"], "revenue": [0.0, 500.0],
        })
        r = contribution_analysis(df, "region", "revenue", "quarter", "Q1", "Q2")
        assert r.contributions[0].pct_change is None


# ===========================================================================
# SQL guard
# ===========================================================================
class TestSqlGuard:
    @pytest.mark.parametrize("sql", [
        "SELECT segment, SUM(line_revenue) FROM fact_sales GROUP BY 1",
        "WITH t AS (SELECT segment FROM fact_sales) SELECT * FROM t",
        "SELECT created_at FROM orders LIMIT 5",     # 'create' must not trip on 'created_at'
    ])
    def test_allows_safe_queries(self, sql):
        assert validate(sql).ok

    @pytest.mark.parametrize("sql,fragment", [
        ("SELECT 1; DROP TABLE orders", "Multiple statements"),
        ("DROP TABLE fact_sales", "Only SELECT"),
        ("DELETE FROM orders WHERE 1=1", "Only SELECT"),
        ("SELECT * FROM secret_table", "unknown tables"),
        ("SELECT * FROM fact_sales UNION SELECT * FROM pg_user", "unknown tables"),
    ])
    def test_blocks_unsafe_queries(self, sql, fragment):
        g = validate(sql)
        assert not g.ok
        assert fragment.lower() in g.reason.lower()

    def test_comment_payload_is_neutralised(self):
        """
        The payload after '--' is a comment. The guard strips comments before
        checking, so this is ACCEPTED -- and what executes is only the SELECT.
        The comment can never run, so blocking it would be a false positive.
        """
        g = validate("SELECT order_id FROM fact_sales -- ; DELETE FROM orders")
        assert g.ok
        assert "delete" not in g.sql.lower()


# ===========================================================================
# Cleaning
# ===========================================================================
class TestCleaning:
    def test_mixed_date_formats_all_parse(self):
        rep = CleaningReport()
        df = pd.DataFrame({
            "order_id": ["a", "b", "c"],
            "order_date": ["2026-04-01", "02/04/2026", "03-Apr-2026"],
            "status": ["completed"] * 3,
        })
        out = clean_orders(df, rep)
        assert out["order_date"].notna().all()
        # 02/04/2026 is DD/MM, so it must be 2 April, never 4 February.
        assert out["order_date"].iloc[1].month == 4
        assert out["order_date"].iloc[1].day == 2

    def test_currency_strings_become_numbers(self):
        rep = CleaningReport()
        df = pd.DataFrame({
            "order_id": ["a", "b"], "product_id": ["p", "p"],
            "quantity": [1, 2], "unit_price": ["Rs 15,813.28", "Rs 1,000.00"],
            "discount_pct": [0.1, np.nan],
        })
        out = clean_order_items(df, rep)
        assert out["unit_price"].iloc[0] == pytest.approx(15813.28)
        assert out["discount_pct"].iloc[1] == 0.0          # filled with zero, not the mean

    def test_returns_are_flagged_not_deleted(self):
        rep = CleaningReport()
        df = pd.DataFrame({
            "order_id": ["a", "b"], "product_id": ["p", "p"],
            "quantity": [5, -2], "unit_price": ["100", "100"], "discount_pct": [0.0, 0.0],
        })
        out = clean_order_items(df, rep)
        assert len(out) == 2                               # nothing dropped
        assert out["is_return"].tolist() == [False, True]
        assert out["line_revenue"].iloc[1] == pytest.approx(-200.0)


# ===========================================================================
# Statistics
# ===========================================================================
class TestStats:
    def test_identical_samples_are_not_significant(self):
        rng = np.random.default_rng(1)
        x = rng.normal(100, 20, 400)
        y = rng.normal(100, 20, 400)
        assert not bootstrap_mean_difference(x, y).significant

    def test_large_real_difference_is_significant(self):
        rng = np.random.default_rng(2)
        x = rng.normal(100, 10, 400)
        y = rng.normal(70, 10, 400)
        r = bootstrap_mean_difference(x, y)
        assert r.significant
        assert r.ci_high < 0                                # interval entirely below zero

    def test_tiny_sample_refuses_to_test(self):
        r = bootstrap_mean_difference([1, 2, 3], [4, 5, 6])
        assert not r.significant
        assert "not enough data" in r.verdict.lower()

    def test_rate_test_accounts_for_unequal_exposure(self):
        """
        Same counts over different windows is a real rate change; identical rates
        over different windows is not. The test must tell them apart.
        """
        same_rate = poisson_rate_test(90, 90, 91, 91)        # 1.0/day both periods
        assert not same_rate.significant
        changed = poisson_rate_test(300, 90, 150, 91)
        assert changed.significant


# ===========================================================================
# Hallucination grounding check
# ===========================================================================
class TestGrounding:
    def test_invented_number_is_caught(self):
        facts = "Total change: Rs -3.17 Cr\nOrders: 761 to 603"
        bad = "Revenue fell by Rs 8.42 Cr driven by a collapse in orders."
        r = check_numbers_are_grounded(bad, facts)
        assert not r["grounded"]
        assert "8.42" in r["ungrounded_numbers"]

    def test_grounded_narrative_passes(self):
        facts = "Total change: Rs -3.17 Cr\nOrders: 761 to 603"
        good = "Revenue fell by Rs 3.17 Cr as orders went from 761 to 603."
        assert check_numbers_are_grounded(good, facts)["grounded"]

    def test_reasonable_rounding_is_allowed(self):
        facts = "Total change percent: -6.13%"
        assert check_numbers_are_grounded("Revenue fell 6.1%.", facts)["grounded"]


# ===========================================================================
# Semantic layer
# ===========================================================================
class TestRegistry:
    def test_synonyms_resolve(self):
        reg = load_registry()
        assert reg.get("sales").key == "net_revenue"
        assert reg.get("turnover").key == "net_revenue"
        assert reg.resolve_from_text("show me our basket size").key == "aov"

    def test_ratio_metrics_are_marked_non_additive(self):
        reg = load_registry()
        assert not reg.get("aov").is_additive
        assert not reg.get("gross_margin_pct").is_additive
        assert reg.get("net_revenue").is_additive

    def test_longest_synonym_wins(self):
        """'average order value' must beat a shorter accidental match."""
        reg = load_registry()
        assert reg.resolve_from_text("what is average order value by region").key == "aov"
