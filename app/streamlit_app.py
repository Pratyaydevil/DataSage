"""
streamlit_app.py
----------------
The DataSage user interface.

Layout reasoning: the answer comes first, the evidence second, the machinery
third. A reader who trusts the tool stops after the narrative; a reader who does
not can keep scrolling until they hit the SQL and the reconciliation figures.
Nothing is hidden behind a toggle that a sceptical analyst would need.

Run:  streamlit run app/streamlit_app.py
"""

import os
import sys

import pandas as pd
import streamlit as st

# Make the package importable when Streamlit is launched from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasage import config                                    # noqa: E402
from datasage import ingest                                     # noqa: E402
from datasage.decomposition import effects_as_frame            # noqa: E402
from datasage.kpi import kpi_summary                           # noqa: E402
from datasage.pipeline import answer                           # noqa: E402
from datasage.registry import format_value, load_registry      # noqa: E402
from datasage.warehouse import connect                         # noqa: E402

st.set_page_config(
    page_title="DataSage",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Typography and spacing. Only what the Streamlit theme cannot express:
# a monospace treatment for figures, so numbers align and read as data.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
      html, body, [class*="css"] { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
      .ds-eyebrow { font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:.14em;
                    text-transform:uppercase; color:#8FA5BE; margin-bottom:2px; }
      .ds-figure  { font-family:'IBM Plex Mono',monospace; font-size:26px; font-weight:500;
                    color:#E6EDF5; line-height:1.15; }
      .ds-delta-neg { color:#D3455B; font-family:'IBM Plex Mono',monospace; font-size:12px; }
      .ds-delta-pos { color:#2FA37C; font-family:'IBM Plex Mono',monospace; font-size:12px; }
      .ds-card { background:#14263A; border:1px solid #20374F; border-radius:6px;
                 padding:14px 16px; height:100%; }
      .ds-answer { background:#14263A; border-left:3px solid #E8A33D; border-radius:4px;
                   padding:18px 22px; font-size:15px; line-height:1.65; color:#E6EDF5; }
      .ds-badge { display:inline-block; font-family:'IBM Plex Mono',monospace; font-size:10px;
                  letter-spacing:.08em; text-transform:uppercase; padding:3px 8px;
                  border-radius:3px; margin-right:6px; }
      .ds-ok   { background:#16362B; color:#2FA37C; border:1px solid #2FA37C40; }
      .ds-warn { background:#3A2A16; color:#E8A33D; border:1px solid #E8A33D40; }
      .ds-bad  { background:#3A1A22; color:#D3455B; border:1px solid #D3455B40; }
      div[data-testid="stMetricValue"] { font-family:'IBM Plex Mono',monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resources. Streamlit reruns the whole script on every interaction, so
# without these the warehouse would be reopened and the doc index rebuilt on
# every keystroke.
# ---------------------------------------------------------------------------
UPLOAD_DB = os.path.join(os.path.dirname(config.WAREHOUSE_PATH), "uploaded.duckdb")


def active_db() -> str:
    """
    Which warehouse the app is currently reading.

    Held in session state so an upload swaps the data source for this user only.
    Every query in the app goes through here rather than reading
    config.WAREHOUSE_PATH directly -- otherwise a tab would quietly keep showing
    demo numbers after the user uploaded their own file.
    """
    return st.session_state.get("active_db", config.WAREHOUSE_PATH)


@st.cache_resource
def _open(db_path: str):
    """Cached read-only connection, keyed on path so each warehouse gets its own."""
    return connect(db_path, read_only=True)


def get_connection():
    return _open(active_db())


@st.cache_data(ttl=600)
def load_fact(quarters: tuple, db: str):
    """Load fact rows for the selected quarters. Cached on quarters AND warehouse."""
    con = _open(db)
    placeholders = ", ".join("?" for _ in quarters)
    return con.execute(
        f"SELECT * FROM fact_sales WHERE order_quarter IN ({placeholders})", list(quarters)
    ).df()


@st.cache_data(ttl=600)
def available_quarters(db: str):
    con = _open(db)
    return [r[0] for r in con.execute(
        "SELECT DISTINCT order_quarter FROM fact_sales ORDER BY 1"
    ).fetchall()]


def badge(text: str, kind: str = "ok") -> str:
    return f'<span class="ds-badge ds-{kind}">{text}</span>'


# ---------------------------------------------------------------------------
# Warehouse presence check. A missing database is the single most likely first
# run failure, so it gets an explicit instruction rather than a stack trace.
# ---------------------------------------------------------------------------
if not os.path.exists(config.WAREHOUSE_PATH):
    st.error("The warehouse has not been built yet.")
    st.code("python data/generate_data.py\npython -m datasage.warehouse", language="bash")
    st.stop()

registry = load_registry()
quarters = available_quarters(active_db())

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="ds-eyebrow">DataSage</div>', unsafe_allow_html=True)
    st.markdown("### Business intelligence with its working shown")

    st.divider()
    st.markdown('<div class="ds-eyebrow">Comparison window</div>', unsafe_allow_html=True)
    current_q = st.selectbox("Current period", quarters, index=len(quarters) - 1)
    prior_options = [q for q in quarters if q < current_q] or quarters[:-1]
    prior_q = st.selectbox("Prior period", prior_options, index=len(prior_options) - 1)

    st.divider()
    st.markdown('<div class="ds-eyebrow">Model status</div>', unsafe_allow_html=True)
    if config.llm_available():
        st.markdown(badge(f"{config.LLM_PROVIDER} connected", "ok"), unsafe_allow_html=True)
        st.caption("The model writes SQL and prose. It never computes a figure.")
    else:
        st.markdown(badge("no api key — offline mode", "warn"), unsafe_allow_html=True)
        st.caption(
            "Rules planner and template narration are in use. Every number is still "
            "computed and verified; only the wording is less fluent."
        )

    st.divider()
    st.caption(
        "Numbers come from DuckDB and pandas. Definitions come from the metric "
        "registry. The model only writes sentences about figures that already exist."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="ds-eyebrow">NorthPeak Retail · analytics workspace</div>',
            unsafe_allow_html=True)
st.title("Ask a business question")

tab_ask, tab_dash, tab_upload, tab_quality, tab_semantic = st.tabs(
    ["Ask", "Dashboard", "Upload data", "Data quality", "Semantic layer"]
)

# ===========================================================================
# TAB 1 — ASK
# ===========================================================================
with tab_ask:
    examples = [
        "Which customer segment experienced the largest decline in revenue this quarter and why?",
        "Why did SMB revenue fall in the West region in 2026-Q2?",
        "What is net revenue by region?",
        "Show average order value by segment for 2026-Q2",
        "Gross margin by category",
    ]
    picked = st.selectbox("Try an example, or type your own below", [""] + examples)
    question = st.text_input(
        "Your question",
        value=picked,
        placeholder="e.g. Why did revenue decline in the West region last quarter?",
    )

    if st.button("Analyse", type="primary") and question.strip():
        with st.spinner("Retrieving definitions, querying, testing, decomposing..."):
            ans = answer(question.strip(), con=get_connection())

        if ans.error:
            st.error(ans.error)
        else:
            # -------- The answer, first --------
            st.markdown('<div class="ds-eyebrow">Answer</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="ds-answer">{ans.narrative}</div>', unsafe_allow_html=True)

            # -------- Provenance badges --------
            marks = [badge(f"route: {ans.route}", "ok")]
            if ans.sql_source:
                marks.append(badge(f"sql: {ans.sql_source}", "ok" if ans.sql_source != "failed" else "bad"))
            marks.append(badge(f"prose: {ans.narrative_source}", "ok"))
            if ans.grounding.get("checked"):
                ok = ans.grounding.get("grounded")
                marks.append(badge(
                    "every figure traced to source" if ok else "ungrounded figures found",
                    "ok" if ok else "bad",
                ))
            if ans.verification.get("applicable"):
                ok = ans.verification.get("agrees")
                marks.append(badge(
                    "sql matches pandas" if ok else "sql/pandas mismatch", "ok" if ok else "bad"
                ))
            st.markdown(" ".join(marks), unsafe_allow_html=True)

            for w in ans.warnings:
                st.warning(w)

            st.divider()

            # -------- Charts --------
            if "waterfall" in ans.figures:
                st.markdown('<div class="ds-eyebrow">Driver decomposition</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(ans.figures["waterfall"], width='stretch')
                st.caption(
                    "The four bars sum exactly to the change between the two totals. "
                    "This is a Shapley decomposition, so the split does not depend on "
                    "the order the factors are attributed in."
                )

            c1, c2 = st.columns(2)
            with c1:
                if "contribution" in ans.figures:
                    st.plotly_chart(ans.figures["contribution"], width='stretch')
            with c2:
                if "mix" in ans.figures:
                    st.plotly_chart(ans.figures["mix"], width='stretch')

            if "trend" in ans.figures:
                st.plotly_chart(ans.figures["trend"], width='stretch')
            if "main" in ans.figures:
                st.plotly_chart(ans.figures["main"], width='stretch')

            # -------- Statistical tests --------
            if ans.stats:
                st.markdown('<div class="ds-eyebrow">Is it real?</div>', unsafe_allow_html=True)
                for t in ans.stats:
                    kind = "ok" if t.significant else "warn"
                    label = "significant" if t.significant else "not significant"
                    st.markdown(
                        f'{badge(label, kind)} **{t.test_name}** — {t.verdict}',
                        unsafe_allow_html=True,
                    )

            # -------- Evidence --------
            st.divider()
            e1, e2 = st.columns(2)

            with e1:
                st.markdown('<div class="ds-eyebrow">Business context retrieved</div>',
                            unsafe_allow_html=True)
                if not ans.doc_sources:
                    st.caption("No documentation passed the relevance threshold.")
                for d in ans.doc_sources:
                    with st.expander(f"{d['doc']} › {d['heading']}  ·  {d['score']:.3f}"):
                        st.markdown(d["text"])

            with e2:
                st.markdown('<div class="ds-eyebrow">Query and reconciliation</div>',
                            unsafe_allow_html=True)
                if ans.sql:
                    st.code(ans.sql, language="sql")
                if ans.verification.get("applicable"):
                    v = ans.verification
                    st.markdown(
                        f"SQL result `{v['sql_value']:,.2f}` versus independent pandas "
                        f"recomputation `{v['pandas_value']:,.2f}` — relative difference "
                        f"`{v['relative_difference']:.2e}`."
                    )
                if ans.decomposition and ans.decomposition.effects.get("residual") is not None:
                    st.markdown(
                        f"Decomposition residual: "
                        f"`{ans.decomposition.effects['residual']:,.6f}` "
                        f"(the four drivers reconcile to the total change)."
                    )

            if ans.data is not None and not ans.data.empty:
                st.markdown('<div class="ds-eyebrow">Result rows</div>', unsafe_allow_html=True)
                st.dataframe(ans.data, width='stretch', hide_index=True)

            if ans.decomposition and ans.decomposition.contributions:
                st.markdown('<div class="ds-eyebrow">Contribution table</div>',
                            unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame([{
                        "slice": c.slice_label,
                        "prior": c.prior_value,
                        "current": c.current_value,
                        "change": c.abs_change,
                        "own growth": c.pct_change,
                        "share of movement": c.contribution_share,
                        "orders before": c.prior_n,
                        "orders after": c.current_n,
                    } for c in ans.decomposition.contributions]),
                    width='stretch',
                    hide_index=True,
                    column_config={
                        "prior": st.column_config.NumberColumn(format="%.0f"),
                        "current": st.column_config.NumberColumn(format="%.0f"),
                        "change": st.column_config.NumberColumn(format="%.0f"),
                        "own growth": st.column_config.NumberColumn(format="%.1f%%"),
                        "share of movement": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )

# ===========================================================================
# TAB 2 — DASHBOARD
# ===========================================================================
with tab_dash:
    fact = load_fact((prior_q, current_q), active_db())
    kpis = kpi_summary(fact, registry, current_period=current_q, prior_period=prior_q)

    st.markdown(
        f'<div class="ds-eyebrow">{current_q} versus {prior_q}</div>', unsafe_allow_html=True
    )
    cols = st.columns(len(kpis))
    for col, k in zip(cols, kpis):
        with col:
            delta_html = ""
            if k.delta_pct is not None:
                cls = "ds-delta-pos" if k.delta_pct >= 0 else "ds-delta-neg"
                delta_html = f'<div class="{cls}">{k.delta_pct*100:+.1f}% vs {prior_q}</div>'
            st.markdown(
                f'<div class="ds-card"><div class="ds-eyebrow">{k.label}</div>'
                f'<div class="ds-figure">{k.formatted}</div>{delta_html}</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    con = get_connection()

    d1, d2 = st.columns(2)
    with d1:
        df = con.execute(
            "SELECT segment, region, SUM(line_revenue) AS revenue FROM fact_sales "
            "WHERE order_quarter = ? GROUP BY 1,2 ORDER BY 3 DESC", [current_q]
        ).df()
        st.markdown('<div class="ds-eyebrow">Revenue by segment and region</div>',
                    unsafe_allow_html=True)
        st.dataframe(
            df, width='stretch', hide_index=True,
            column_config={"revenue": st.column_config.ProgressColumn(
                "revenue", format="%.0f", min_value=0, max_value=float(df["revenue"].max()))},
        )
    with d2:
        df2 = con.execute(
            "SELECT category, SUM(line_revenue) AS revenue, "
            "SUM(line_gross_profit)/NULLIF(SUM(line_revenue),0) AS margin "
            "FROM fact_sales WHERE order_quarter = ? GROUP BY 1 ORDER BY 2 DESC", [current_q]
        ).df()
        st.markdown('<div class="ds-eyebrow">Category performance</div>', unsafe_allow_html=True)
        st.dataframe(
            df2, width='stretch', hide_index=True,
            column_config={
                "revenue": st.column_config.NumberColumn(format="%.0f"),
                "margin": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

    monthly = con.execute(
        "SELECT order_month, SUM(line_revenue) AS revenue FROM fact_sales GROUP BY 1 ORDER BY 1"
    ).df()
    from datasage.charts import trend_line
    st.plotly_chart(
        trend_line(monthly, "order_month", "revenue", "Net revenue by month"),
        width='stretch',
    )

# ===========================================================================
# TAB 3 — UPLOAD DATA
# ===========================================================================
with tab_upload:
    st.markdown('<div class="ds-eyebrow">Bring your own data</div>', unsafe_allow_html=True)
    st.write(
        "Upload a CSV or Excel file with one row per order line. You then map your "
        "columns onto the roles the engine needs. That mapping step is not "
        "bureaucracy: the decomposition cannot compute a mix effect without being "
        "told which column is the product category, and guessing wrong produces a "
        "confident wrong number rather than an error."
    )

    if st.session_state.get("active_db") and st.session_state["active_db"] != config.WAREHOUSE_PATH:
        c1, c2 = st.columns([3, 1])
        with c1:
            st.success(f"Currently analysing your uploaded data ({st.session_state.get('upload_rows', 0):,} rows).")
        with c2:
            if st.button("Back to demo data"):
                st.session_state.pop("active_db", None)
                st.session_state.pop("upload_df", None)
                st.cache_data.clear()
                st.rerun()

    uploaded = st.file_uploader(
        "CSV, Excel or Parquet",
        type=["csv", "tsv", "xlsx", "xls", "parquet"],
        help="One row per order line. Wide, denormalised exports work best.",
    )

    if uploaded is not None:
        raw = uploaded.getvalue()

        sheet = None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            sheets = ingest.excel_sheet_names(raw)
            if len(sheets) > 1:
                sheet = st.selectbox("Which sheet?", sheets)

        try:
            df_up = ingest.read_upload(raw, uploaded.name, sheet=sheet)
        except Exception as e:
            st.error(f"Could not read the file: {type(e).__name__}: {e}")
            st.stop()

        st.markdown(
            f'<div class="ds-eyebrow">{len(df_up):,} rows · {len(df_up.columns)} columns</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(df_up.head(8), width='stretch', hide_index=True)

        # ---------- profile ----------
        profiles = ingest.profile_dataframe(df_up)
        with st.expander("Column profile", expanded=False):
            st.dataframe(
                pd.DataFrame([{
                    "column": p.name, "looks like": p.inferred_kind,
                    "distinct": p.unique, "null %": p.null_pct,
                    "examples": ", ".join(p.sample[:3]),
                } for p in profiles]),
                width='stretch', hide_index=True,
            )

        # ---------- mapping ----------
        st.divider()
        st.markdown('<div class="ds-eyebrow">Map your columns</div>', unsafe_allow_html=True)
        st.caption("Suggestions are matched on column names and types. Check them — nothing is applied until you build.")

        suggested = ingest.suggest_mapping(profiles)
        options = ["— not in my data —"] + [p.name for p in profiles]
        mapping = {}

        req = [r for r in ingest.ROLES if r.required]
        opt = [r for r in ingest.ROLES if not r.required]

        st.markdown("**Required**")
        for role in req:
            idx = options.index(suggested[role.key]) if suggested.get(role.key) in options else 0
            pick = st.selectbox(
                f"{role.label} — {role.description}",
                options, index=idx, key=f"map_{role.key}",
            )
            mapping[role.key] = None if pick == options[0] else pick

        st.markdown("**Optional** — each one you skip disables a specific capability")
        mcols = st.columns(2)
        for i, role in enumerate(opt):
            with mcols[i % 2]:
                idx = options.index(suggested[role.key]) if suggested.get(role.key) in options else 0
                pick = st.selectbox(
                    f"{role.label}", options, index=idx, key=f"map_{role.key}",
                    help=f"{role.description} Enables: {role.enables}.",
                )
                mapping[role.key] = None if pick == options[0] else pick

        # ---------- date format ----------
        date_choice = "auto"
        if mapping.get("order_date"):
            detected, evidence = ingest.infer_date_format(df_up[mapping["order_date"]])
            st.divider()
            st.markdown('<div class="ds-eyebrow">Date format</div>', unsafe_allow_html=True)
            if detected == "ambiguous":
                st.warning(
                    "This column is ambiguous: 03/04/2026 could be 3 April or 4 March. "
                    "Getting it wrong moves revenue between quarters with no error message."
                )
                date_choice = st.radio(
                    "How should these dates be read?",
                    ["dayfirst", "monthfirst"],
                    format_func=lambda x: "Day first — 03/04 is 3 April" if x == "dayfirst"
                    else "Month first — 03/04 is 4 March",
                    horizontal=True,
                )
            else:
                st.info(f"Detected **{detected}**. {evidence}")

        # ---------- validation ----------
        ok, msgs = ingest.validate_mapping(mapping)
        st.divider()
        for m in msgs:
            (st.error if m.startswith("Required") or "cannot be derived" in m else st.info)(m)

        if st.button("Build warehouse from this file", type="primary", disabled=not ok):
            with st.spinner("Cleaning, deriving periods and building the warehouse..."):
                res = ingest.build_from_upload(df_up, mapping, UPLOAD_DB, date_format=date_choice)

            if not res.ok:
                st.error(res.error)
            else:
                st.session_state["active_db"] = res.db_path
                st.session_state["upload_rows"] = res.rows
                st.cache_data.clear()
                st.cache_resource.clear()

                st.success(f"Built. {res.rows:,} usable rows are now live in every tab.")
                for m in res.messages:
                    st.warning(m)

                st.markdown('<div class="ds-eyebrow">What this data can support</div>',
                            unsafe_allow_html=True)
                cap_cols = st.columns(4)
                caps = list(res.capabilities.items())
                for i, (name, available) in enumerate(caps):
                    with cap_cols[i % 4]:
                        st.markdown(
                            badge(name.replace("_", " "), "ok" if available else "bad"),
                            unsafe_allow_html=True,
                        )
                if res.unavailable_metrics:
                    st.caption(
                        "Hidden metrics (the columns they need were not mapped): "
                        + ", ".join(res.unavailable_metrics)
                    )

                if res.report is not None:
                    st.markdown('<div class="ds-eyebrow">Cleaning audit</div>',
                                unsafe_allow_html=True)
                    st.dataframe(res.report.to_frame(), width='stretch', hide_index=True)

                st.info("Head to the Ask tab — your data is loaded.")

    else:
        st.caption(
            "No file yet, so the built-in NorthPeak demo dataset is active. "
            "It contains a deliberately planted revenue decline, which is what "
            "makes the decomposition verifiable."
        )


# ===========================================================================
# TAB 4 — DATA QUALITY
# ===========================================================================
with tab_quality:
    st.markdown('<div class="ds-eyebrow">Cleaning audit</div>', unsafe_allow_html=True)
    st.write(
        "Every transformation applied between the raw files and the warehouse. "
        "This exists so that a figure which disagrees with another system can be "
        "traced to a rule rather than argued about."
    )
    if active_db() != config.WAREHOUSE_PATH:
        st.info(
            "You are analysing an uploaded file. Its cleaning audit was shown on the "
            "Upload data tab at build time."
        )
        st.stop()

    from datasage.warehouse import load_raw
    from datasage.clean import (CleaningReport, clean_customers, clean_order_items,
                                clean_orders, clean_products)

    @st.cache_data(ttl=3600)
    def cleaning_audit():
        rep = CleaningReport()
        c, o, i, p = load_raw()
        clean_customers(c, rep); clean_orders(o, rep)
        clean_order_items(i, rep); clean_products(p, rep)
        return rep.to_frame()

    st.dataframe(cleaning_audit(), width='stretch', hide_index=True)

    st.markdown('<div class="ds-eyebrow">Rules applied inside fact_sales</div>',
                unsafe_allow_html=True)
    st.markdown(
        "- Cancelled orders are excluded from revenue entirely.\n"
        "- Returns are retained with negative quantity, so revenue is net.\n"
        "- Order lines whose price failed the outlier check are excluded.\n"
        "- Customers with no region are labelled `Unknown` and stay in company "
        "totals, but must not be read as a geography."
    )

# ===========================================================================
# TAB 5 — SEMANTIC LAYER
# ===========================================================================
with tab_semantic:
    st.markdown('<div class="ds-eyebrow">Metric registry</div>', unsafe_allow_html=True)
    st.write(
        "The model cannot invent a definition. It selects a key from this registry, "
        "and the expression below is what executes."
    )
    for m in registry.metrics.values():
        with st.expander(f"{m.label}  ·  `{m.key}`  ·  {m.grain}"):
            st.code(m.sql, language="sql")
            st.markdown(m.definition)
            if m.owner:
                st.caption(f"Owner: {m.owner}")
            for c in m.caveats:
                st.warning(c)
