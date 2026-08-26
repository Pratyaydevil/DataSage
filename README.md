# DataSage
deploy =https://web-production-937a0.up.railway.app/

**Business intelligence with its working shown.**

Most "AI analytics" tools answer *what* a number is. DataSage answers *why it moved* —
and shows the arithmetic, the statistical test, and the source document behind
every sentence it writes.

Ask: *"Which customer segment experienced the largest decline in revenue this
quarter and why?"* — and it retrieves the official metric definitions, queries the
warehouse, ranks every segment by its contribution to the change, decomposes that
change into four named drivers that reconcile to the rupee, tests whether the
movement is statistically real, and only then writes a paragraph about it.

---

## The one architectural decision that matters

**The language model never computes a number.**

It writes SQL, and it writes English. Every figure that reaches the user was
computed by DuckDB or pandas and then reconciled against an independent
implementation. A model allowed to do arithmetic will eventually produce a
confident, plausible, wrong number that nobody can detect after the fact. Keep it
out of the maths and the failure mode becomes "bad SQL" — which the guard catches,
the eval measures, and you can quote a number for.

A second check enforces this at output time: `narrate.check_numbers_are_grounded`
scans the generated prose and flags any figure that does not trace back to the
verified fact sheet. The verdict is shown in the UI, not hidden.

---

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Build the dataset and warehouse (about 40 seconds)
python data/generate_data.py
python -m datasage.warehouse

# 3. Run the dashboard
streamlit run app/streamlit_app.py     # → http://localhost:8501
```

Or with the Makefile:

```bash
make setup      # install + generate data + build warehouse
make app        # dashboard on :8501
make api        # FastAPI on :8000, docs at /docs
make test       # 33 unit tests
make eval       # score the pipeline on 50 questions
```

**No API key is required.** With no key the app uses the deterministic rules
planner and template narration. Every number is still computed and verified —
only the prose is less fluent. To enable model-written SQL and narration:

```bash
cp .env.example .env       # then add GEMINI_API_KEY, and export it
export GEMINI_API_KEY=...
```

### Docker

```bash
docker compose up --build      # dashboard :8501, API :8000
```

The dataset and warehouse are built into the image, so containers boot in about a
second with data already present.

---

## Uploading your own data

The **Upload data** tab accepts CSV, Excel or Parquet — one row per order line.

It does not try to guess what your columns mean. It profiles the file, suggests a
mapping from your columns onto the roles the engine needs, and asks you to confirm.
That step is the point, not friction around it: the decomposition cannot compute a
mix effect without being told which column is the product category, and a wrong
guess produces a confident wrong number rather than an error.

```
upload → profile → suggest mapping → you confirm → clean → warehouse → every tab
```

**Capabilities degrade, they do not silently default.** Skip the cost column and
gross-profit metrics are hidden. Skip the category column and the mix/rate split
switches off while volume and basket keep working. Each is reported as available
or unavailable after the build.

**Your vocabulary is preserved.** If your column is called `Territory`, it maps to
the `region` role — and "net revenue by Territory" still works, because the
original names are stored as query aliases. Discarding them would mean silently
returning an ungrouped total for a perfectly reasonable question.

**Date ambiguity is surfaced, not guessed.** `03/04/2026` is 3 April in most of the
world and 4 March in the US. The app looks for evidence — any day component above
12 settles it — and when the column is genuinely ambiguous it *asks you* rather
than defaulting. Getting this wrong moves revenue between quarters with no error
message anywhere.

Required: an order/transaction ID, a date, and either a revenue column or both
quantity and unit price. Everything else is optional.

## The workflow

```
CSV / Excel  ──►  Cleaning  ──►  DuckDB warehouse  ──►  Semantic layer
  (dirty)         (audited)        (fact_sales)         (metrics.yml)
                                                              │
                                        ┌─────────────────────┴──────────┐
                                        ▼                                ▼
                                  route: lookup                route: driver_analysis
                                        │                                │
                            NL → SQL → guard → execute        contribution ranking
                                        │                                │
                            pandas cross-check                4-factor decomposition
                                        │                                │
                                        │                     statistical validation
                                        └────────────┬───────────────────┘
                                                     ▼
                                          RAG over business docs
                                                     ▼
                                      narration from verified numbers only
                                                     ▼
                                          grounding check → UI
```

**Routing is deliberate.** *"What was revenue in Q2?"* and *"Why did revenue fall
in Q2?"* are different computations. A single text-to-SQL path answers the second
badly — it returns a number when the user asked for a mechanism.

---

## The centrepiece: four-factor decomposition

Revenue is rewritten as a product of four business-meaningful factors:

```
Revenue = Orders × UnitsPerOrder × BlendedASP
                                       └── splits into Mix and Rate
```

| Driver | Means | Owner |
|---|---|---|
| **Volume** | Fewer orders came in | Growth |
| **Basket** | Each order carried fewer units | Sales Ops |
| **Mix** | Buyers shifted to cheaper lines | Product |
| **Rate** | Same goods sold for less | Pricing |

These have completely different fixes, and a blended average hides which one you
have.

**Why Shapley, not the textbook split.** The usual decomposition — hold factor A
at the old level, factor B at the new level — gives a *different answer depending
on which factor you attribute first*, and dumps the interaction term onto whichever
one you did last. The Shapley value averages over all orderings, so the split is
order-independent and the four effects sum **exactly** to the total change. There
is a unit test asserting that swapping two factors swaps their effects.

Real output on the demo dataset, explaining SMB / West between 2026-Q1 and Q2:

```
Volume  -9,928,199    orders 761 → 603
Basket  +2,752,835    units per order 4.04 → 4.31
Mix    -22,847,380    Hardware unit share 29.4% → 10.4%
Rate    -6,930,658    ASP down 13-16% within every category
─────────────────────────────────────────────
Sum    -36,953,402    residual: 0.000000
```

**Honest caveat, stated in the code and in the UI:** Shapley is order-independent
but it is still an *attribution*, not a causal estimate. It tells you the
arithmetic of what moved, not what caused it. That is exactly why step 5 of the
analyst playbook is to check the retrieved policy log before writing a causal
sentence.

---

## Is it real? Statistical validation

A 12% swing on 40 orders of heavy-tailed revenue is not a finding. Three tests
gate every claim:

- **Bootstrap CI** on the difference in means — revenue is right-skewed, so a
  t-test's normality assumption is shaky.
- **Poisson rate test** with unequal exposure — Q1 has 90 days and Q2 has 91.
  Comparing raw counts quietly builds in a 1% bias.
- **Mann-Kendall** for trend — rank-based, so one freak month cannot manufacture
  a trend.

Slices with fewer than 30 orders get their breakdown **suppressed**, not reported
with a caveat. On a control slice that did not move, the tool says so:

> *"The average moved by −2,692, but the 95% interval (−12,273 to 7,107) includes
> zero. Not distinguishable from noise — do not report this as a real change."*

---

## The semantic layer

`semantic/metrics.yml` pins every business term to exactly one SQL expression.
The model picks a *key*; the registry supplies the *expression*. It cannot invent
a definition of revenue.

This is what makes answers reproducible. "Revenue" is ambiguous — gross or net of
returns? including cancelled orders? before or after discount? — and a tool that
answers differently on Tuesday than on Monday is unusable.

Ratio metrics are marked `non_additive` so nothing averages an AOV across regions.

---

## Evaluation

```bash
python eval/run_eval.py
```

Ground truth is **declared, not typed**. `eval/questions.yml` states the metric,
filters and grouping; the harness recomputes each answer independently in pandas
and compares. Two independent code paths must agree — a hand-typed expected value
would only prove someone once ran the same buggy SQL and pasted the output.

Current scores (rules planner, no API key):

```
Answer accuracy      100.0%  (50 scored)
Routing accuracy     100.0%
Crashes                   0

  driver           100.0%   7/7
  filtered_agg     100.0%   5/5
  grouped_agg      100.0%   7/7
  multi_filter     100.0%   6/6
  ratio_metric     100.0%   6/6
  simple_agg       100.0%   5/5
  synonym          100.0%   5/5
  time_filter      100.0%   6/6
  unanswerable     100.0%   3/3
```

### Read that number sceptically

**100% here does not mean the system is 100% accurate.** It means a deterministic
rules planner scores 100% on 50 questions written by the same person who wrote the
planner, in the shapes the planner covers. That is a regression suite, not an
unbiased accuracy estimate. The honest interpretation:

- It proves the SQL path, the metric registry and the decomposition **reconcile
  correctly and have not regressed**.
- It does **not** estimate performance on unseen phrasings, or on the LLM path,
  which handles everything the rules decline.
- The genuinely unbiased version needs questions written by someone else, ideally
  after the planner was frozen. That is the next thing to build.

### The eval earned its place — it found three real bugs

Each of these passed manual testing and failed the harness:

| Bug | Cause |
|---|---|
| *"How many orders came from the West region?"* returned 25 rows | The account-manager hint `"am"` matched the substring in **c-am-e**, grouping by all 25 managers. Fixed with word-boundary matching. |
| *"Why did SMB revenue fall in the West region?"* explained all of West | The question contains the word "region" but not "segment", so dimension selection picked plain region. Fixed by checking named *values* before dimension *words*. |
| *"What will revenue be next quarter?"* returned a historical total | The rules planner matched "revenue" and answered. There is no forecasting model, so this now refuses. |

The unit tests found two more: a category that vanished entirely was being
attributed to **Rate** (a price crash to zero) instead of **Mix**, and the
grounding check flagged every well-written sentence about a decline because the
fact sheet stores −3.17 while correct English says "fell by 3.17".

---

## Safety and guardrails

Three independent layers, because any single one can be bypassed:

1. **`sql_guard.validate`** — statement allowlist, keyword denylist, table
   allowlist, comment stripping, single-statement enforcement.
2. **Read-only connection** — even a prompt injection that produces `DROP TABLE`
   fails at the connection layer.
3. **Row cap and timeout** — a cross join cannot exhaust the container.

*Why not just the read-only user?* Because that stops damage, not nonsense. A
`SELECT` against the wrong table is perfectly legal and completely wrong. The
parser layer is for correctness; the read-only layer is for safety.

---

## Project structure

```
datasage/
├── data/
│   ├── generate_data.py        synthetic dataset with a PLANTED root cause
│   └── raw/                    dirty CSV + Excel drop zone
├── datasage/
│   ├── config.py               all paths and settings in one place
│   ├── clean.py                cleaning rules + auditable CleaningReport
│   ├── ingest.py               upload profiling, role mapping, warehouse build
│   ├── warehouse.py            ingest → clean → DuckDB → fact_sales view
│   ├── registry.py             loads the semantic layer
│   ├── sql_guard.py            validates every generated query
│   ├── llm.py                  provider wrapper, degrades without a key
│   ├── nl2sql.py               rules planner first, model second
│   ├── rag.py                  retrieval over business documentation
│   ├── kpi.py                  pandas KPI implementations + cross-check
│   ├── decomposition.py     ★  Shapley four-factor engine
│   ├── stats.py                bootstrap, Poisson rate, Mann-Kendall
│   ├── charts.py               Plotly figures incl. the waterfall
│   ├── narrate.py              narration + hallucination grounding check
│   └── pipeline.py             the orchestrator
├── semantic/
│   ├── metrics.yml             THE semantic layer
│   └── docs/                   5 business documents for retrieval
├── app/streamlit_app.py        5-tab dashboard incl. upload + mapping
├── api/main.py                 FastAPI service
├── eval/                       50 questions + scoring harness
├── tests/                      33 unit tests
└── Dockerfile, docker-compose.yml, render.yaml, Procfile
```

---

## Deployment

| Target | How |
|---|---|
| **Render** | Push to GitHub, point Render at the repo. `render.yaml` provisions it. |
| **Hugging Face Spaces** | New Space → Docker SDK → push. Set `GEMINI_API_KEY` as a Space secret. |
| **Fly.io** | `fly launch` — it reads the Dockerfile. |
| **Railway / Heroku** | Uses the `Procfile`. |
| **Local** | `docker compose up --build` |

Set `GEMINI_API_KEY` as a platform secret. Never commit it — `.gitignore`
excludes `.env`.

### About Power BI

Power BI is deliberately **not** the deployed rendering layer. A `.pbix` cannot
sit behind a public URL without a Power BI tenant and a paid licence, so making it
the live layer would break the "deployable" requirement. The deployed charts are
Plotly, which serialises to JSON and renders in the container.

If you want the Power BI artefact for a portfolio, connect Power BI Desktop
directly to `data/northpeak.duckdb` via the DuckDB ODBC driver, or export
`fact_sales` to Parquet. Keep it as a separate static deliverable — screenshots
plus the `.pbix` in the repo — not as a dependency of the running app.

---

## Known limitations

Stated plainly, because a project that hides these gets found out in the interview:

1. **The eval is a regression suite, not an accuracy estimate.** See above.
2. **The grounding check skips integers under 100**, because they appear as
   ordinary prose ("the four drivers", "in Q2") and would produce constant false
   positives. A model could therefore smuggle in a small invented integer. The fix
   is positional parsing rather than bag-of-numbers matching.
3. **Decomposition is attribution, not causation.** It reconciles arithmetically.
   It cannot tell you the pricing policy *caused* the decline — only that the rate
   effect is where the money went.
4. **Mix and rate depend on the category grain.** Decomposing at a finer grain
   (SKU rather than category) moves value between the two terms. The split is
   only meaningful relative to a stated grain.
5. **The retrieval corpus is small** — 26 chunks over 5 documents. TF-IDF is the
   right tool at this size and beats dense embeddings on exact-term matches like
   "AOV" or "West region". At a few hundred documents that stops being true;
   switch backends when the eval says so, not before.
6. **The synthetic dataset has a planted answer.** That is the point — it makes
   the decomposition verifiable — but it means the engine has never been tested
   against a messy real-world cause that is genuinely ambiguous.
7. **No authentication on the API.** It assumes a gateway in front of it.
8. **Uploads must be a single flat file** — one row per order line. Multi-table
   uploads needing joins are not supported; do the join upstream.
9. **The metric registry is fixed for uploads.** Your file is mapped onto the
   built-in metric definitions rather than letting you define new ones. Custom
   metrics per upload is the obvious next feature.

---

## Questions you will get, and where the answer lives

| Question | Answer |
|---|---|
| "How do you stop it hallucinating numbers?" | You do not stop it — you make hallucinations *detectable*. `narrate.py`, and the model never computes. |
| "Why Shapley?" | Order-independence. `decomposition.py` docstring, and `test_order_independence`. |
| "How do you know the SQL is right?" | Independent pandas recomputation (`kpi.verify_against_pandas`) plus the eval harness. |
| "What if someone injects a DROP TABLE?" | Three layers. `sql_guard.py`. |
| "What is your accuracy?" | 100% on the regression suite — and here is why that number is weaker than it looks. |
| "Where does it fail?" | Known limitations, above. All seven. |
