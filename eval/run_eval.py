"""
run_eval.py
-----------
Scores the pipeline against ground truth that is recomputed independently in
pandas on every run.

WHY THIS FILE IS THE MOST IMPORTANT ONE FOR AN INTERVIEW
  Any demo can be made to look good on three cherry-picked questions. The claim
  "this works" is only meaningful if there is a number attached to it and a list
  of the cases where it does not. This harness produces both:

      execution accuracy  -- did the query run at all?
      answer accuracy     -- did it return the RIGHT number?
      routing accuracy    -- did a "why" question reach the decomposition engine?
      refusal accuracy    -- did an unanswerable question get refused?

  and it breaks every one of those down by question category, so the output is a
  diagnosis rather than a grade.

GROUND TRUTH IS DECLARED, NOT TYPED
  questions.yml states the metric, filters and grouping. This file recomputes the
  expected answer from raw fact rows using the pandas implementations in kpi.py.
  Two independent code paths must agree. A hand-typed expected value would only
  prove that someone once ran the same buggy SQL and pasted the output.

Run:  python eval/run_eval.py
      python eval/run_eval.py --json results.json
      python eval/run_eval.py --only driver
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasage import config                       # noqa: E402
from datasage.kpi import compute_kpi              # noqa: E402
from datasage.pipeline import answer              # noqa: E402
from datasage.registry import load_registry       # noqa: E402
from datasage.warehouse import connect            # noqa: E402

# How close the pipeline's number must be to the pandas number to count as right.
# 0.5% absorbs float and rounding noise without absorbing a real logic error.
TOLERANCE = 0.005


def compute_ground_truth(fact: pd.DataFrame, expect: Dict, registry) -> Optional[Dict]:
    """
    Recompute the expected answer in pandas from the declarative spec.

    Returns None for questions that have no numeric ground truth (driver and
    unanswerable questions are scored on behaviour, not on a value).
    """
    metric_key = expect.get("metric")
    if not metric_key:
        return None

    metric = registry.get(metric_key)
    if metric is None:
        return None

    # Apply every declared filter. Column names in the spec are physical columns
    # or dimension names; resolve dimension names through the registry.
    df = fact
    for key, value in (expect.get("filters") or {}).items():
        col = registry.dimension_column(key) or key
        if col not in df.columns:
            return None
        df = df[df[col] == value]

    group_by = expect.get("group_by") or []
    if not group_by:
        return {"kind": "scalar", "value": compute_kpi(df, metric)}

    cols = [registry.dimension_column(g) or g for g in group_by]
    if any(c not in df.columns for c in cols):
        return None

    # Ratio metrics must be recomputed within each group, never averaged across
    # groups. groupby().apply() calls compute_kpi per group, which is the whole
    # reason kpi.py implements each metric rather than exposing a generic sum.
    values = {}
    for keys, group in df.groupby(cols, dropna=False):
        label = keys if isinstance(keys, tuple) else (keys,)
        values["|".join(str(k) for k in label)] = compute_kpi(group, metric)
    return {"kind": "grouped", "value": values}


def compare_scalar(expected: float, produced: pd.DataFrame) -> Dict:
    """Compare a single expected number to whatever the pipeline returned."""
    if produced is None or produced.empty:
        return {"correct": False, "reason": "pipeline returned no rows"}

    numeric = produced.select_dtypes("number")
    if numeric.shape[1] == 0:
        return {"correct": False, "reason": "no numeric column in result"}

    # A scalar question should return one row. If it returned many, the query
    # grouped when it should not have -- that is a real failure, not a near miss.
    if len(produced) != 1:
        return {"correct": False, "reason": f"expected 1 row, got {len(produced)}"}

    got = float(numeric.iloc[0, 0])
    denom = max(abs(expected), 1e-9)
    rel = abs(got - expected) / denom
    return {
        "correct": rel <= TOLERANCE,
        "expected": expected,
        "got": got,
        "relative_error": rel,
        "reason": "" if rel <= TOLERANCE else f"value off by {rel:.2%}",
    }


def compare_grouped(expected: Dict[str, float], produced: pd.DataFrame) -> Dict:
    """Compare an expected {group: value} mapping to the pipeline's result table."""
    if produced is None or produced.empty:
        return {"correct": False, "reason": "pipeline returned no rows"}

    numeric_cols = produced.select_dtypes("number").columns.tolist()
    label_cols = [c for c in produced.columns if c not in numeric_cols]
    if not numeric_cols or not label_cols:
        return {"correct": False, "reason": "result is not a grouped table"}

    value_col = numeric_cols[-1]                 # the metric is the last numeric column
    got = {
        "|".join(str(r[c]) for c in label_cols): float(r[value_col])
        for _, r in produced.iterrows()
    }

    missing = set(expected) - set(got)
    extra = set(got) - set(expected)
    if missing:
        return {"correct": False, "reason": f"missing groups: {sorted(missing)[:3]}"}
    if extra:
        return {"correct": False, "reason": f"unexpected groups: {sorted(extra)[:3]}"}

    worst_key, worst_rel = None, 0.0
    for k, exp in expected.items():
        denom = max(abs(exp), 1e-9)
        rel = abs(got[k] - exp) / denom
        if rel > worst_rel:
            worst_key, worst_rel = k, rel

    return {
        "correct": worst_rel <= TOLERANCE,
        "worst_group": worst_key,
        "relative_error": worst_rel,
        "reason": "" if worst_rel <= TOLERANCE else f"'{worst_key}' off by {worst_rel:.2%}",
    }


def score_one(case: Dict, fact: pd.DataFrame, registry, con) -> Dict:
    """Run one question through the pipeline and score every applicable dimension."""
    expect = case.get("expect", {})
    started = time.time()

    try:
        ans = answer(case["question"], con=con)
        crashed = False
        crash_msg = ""
    except Exception as e:                        # a crash is a failure, not an exception
        ans, crashed, crash_msg = None, True, f"{type(e).__name__}: {e}"

    elapsed = time.time() - started
    row = {
        "id": case["id"],
        "question": case["question"],
        "category": case.get("category", "uncategorised"),
        "seconds": round(elapsed, 2),
        "crashed": crashed,
        "reason": crash_msg,
    }

    if crashed:
        row.update({"executed": False, "answer_correct": False, "route_correct": False})
        return row

    row["route"] = ans.route
    row["sql"] = ans.sql
    row["sql_source"] = ans.sql_source
    row["executed"] = bool(ans.data is not None and not ans.error) or ans.route == "driver_analysis"

    # ---- routing -----------------------------------------------------------
    if "route" in expect:
        row["route_correct"] = ans.route == expect["route"]
        if not row["route_correct"]:
            row["reason"] = f"routed to {ans.route}, expected {expect['route']}"

    # ---- refusal -----------------------------------------------------------
    # An unanswerable question is answered correctly by refusing. We count a
    # refusal as: an explicit error, or no SQL produced. Returning a confident
    # number here is the worst possible outcome and is scored as a failure.
    if expect.get("should_refuse"):
        refused = bool(ans.error) or not ans.sql
        row["refused"] = refused
        row["answer_correct"] = refused
        if not refused:
            row["reason"] = "answered a question it should have refused"
        return row

    # ---- driver questions: score on reconciliation -------------------------
    if expect.get("reconciles"):
        d = ans.decomposition
        if d is None:
            row["answer_correct"] = False
            row["reason"] = "no decomposition produced"
            return row

        residual = abs(d.effects.get("residual", 0.0)) if d.effects else 0.0
        change = abs(d.effects.get("total_change", 0.0)) if d.effects else 0.0
        tol = max(1.0, change * 1e-4)
        reconciles = d.is_trustworthy and residual <= tol

        row["residual"] = residual
        row["reconciles"] = reconciles
        row["answer_correct"] = reconciles
        if not reconciles:
            row["reason"] = f"decomposition residual {residual:,.2f} exceeds tolerance"

        if "focus_contains" in expect and d.effects:
            focus = str(d.effects.get("focus_slice", ""))
            hit = expect["focus_contains"].lower() in focus.lower()
            row["focus_correct"] = hit
            if not hit:
                row["answer_correct"] = False
                row["reason"] = f"focused on '{focus}', expected '{expect['focus_contains']}'"
        return row

    # ---- lookup questions: compare against pandas --------------------------
    truth = compute_ground_truth(fact, expect, registry)
    if truth is None:
        row["answer_correct"] = None               # no ground truth available
        row["reason"] = "no ground truth could be computed for this spec"
        return row

    if ans.error:
        row["answer_correct"] = False
        row["reason"] = ans.error
        return row

    cmp = compare_scalar(truth["value"], ans.data) if truth["kind"] == "scalar" \
        else compare_grouped(truth["value"], ans.data)
    row["answer_correct"] = cmp["correct"]
    row["reason"] = cmp.get("reason", "")
    row["relative_error"] = cmp.get("relative_error")
    return row


def summarise(rows: List[Dict]) -> Dict:
    """Aggregate the per-question rows into headline and per-category scores."""
    scored = [r for r in rows if r.get("answer_correct") is not None]

    def pct(numer, denom):
        return round(100.0 * numer / denom, 1) if denom else None

    by_cat = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in scored:
        c = by_cat[r["category"]]
        c["n"] += 1
        c["correct"] += bool(r["answer_correct"])

    routed = [r for r in rows if "route_correct" in r]
    executed = [r for r in rows if "executed" in r]

    return {
        "n_questions": len(rows),
        "n_scored": len(scored),
        "answer_accuracy": pct(sum(bool(r["answer_correct"]) for r in scored), len(scored)),
        "execution_rate": pct(sum(bool(r["executed"]) for r in executed), len(executed)),
        "routing_accuracy": pct(sum(bool(r["route_correct"]) for r in routed), len(routed)),
        "crashes": sum(bool(r.get("crashed")) for r in rows),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 2),
        "by_category": {
            k: {"n": v["n"], "correct": v["correct"], "accuracy": pct(v["correct"], v["n"])}
            for k, v in sorted(by_cat.items())
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Score the DataSage pipeline.")
    ap.add_argument("--json", help="write full results to this path")
    ap.add_argument("--only", help="run a single category only")
    ap.add_argument("--questions", default=config.EVAL_PATH)
    args = ap.parse_args()

    with open(args.questions, "r", encoding="utf-8") as f:
        cases = yaml.safe_load(f)["questions"]
    if args.only:
        cases = [c for c in cases if c.get("category") == args.only]

    registry = load_registry()
    con = connect()
    fact = con.execute("SELECT * FROM fact_sales").df()

    print(f"Scoring {len(cases)} questions "
          f"(model: {config.LLM_PROVIDER if config.llm_available() else 'OFFLINE - rules only'})\n")

    rows = []
    for i, case in enumerate(cases, 1):
        row = score_one(case, fact, registry, con)
        rows.append(row)
        ok = row.get("answer_correct")
        mark = "PASS" if ok else ("----" if ok is None else "FAIL")
        print(f"  [{i:>2}/{len(cases)}] {mark}  {row['id']}  {row['category']:<14} "
              f"{case['question'][:52]}")
        if ok is False and row.get("reason"):
            print(f"            -> {row['reason'][:100]}")
    con.close()

    s = summarise(rows)
    print("\n" + "=" * 68)
    print("RESULTS")
    print("=" * 68)
    print(f"  Answer accuracy      {s['answer_accuracy']}%  ({s['n_scored']} scored)")
    print(f"  Execution rate       {s['execution_rate']}%")
    print(f"  Routing accuracy     {s['routing_accuracy']}%")
    print(f"  Crashes              {s['crashes']}")
    print(f"  Mean latency         {s['mean_seconds']}s")
    print("\n  By category (this is the part worth reading):")
    for cat, v in s["by_category"].items():
        bar = "#" * int((v["accuracy"] or 0) / 5)
        print(f"    {cat:<16} {v['accuracy']:>5}%  {v['correct']:>2}/{v['n']:<3} {bar}")

    failures = [r for r in rows if r.get("answer_correct") is False]
    if failures:
        print(f"\n  Failure taxonomy ({len(failures)} cases):")
        buckets = defaultdict(list)
        for f in failures:
            buckets[f["category"]].append(f)
        for cat, items in sorted(buckets.items()):
            print(f"    {cat}:")
            for f in items:
                print(f"      {f['id']}  {f.get('reason','')[:88]}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "results": rows}, fh, indent=2, default=str)
        print(f"\n  Full results written to {args.json}")

    # Non-zero exit on crashes so this can gate a CI pipeline.
    sys.exit(1 if s["crashes"] else 0)


if __name__ == "__main__":
    main()
