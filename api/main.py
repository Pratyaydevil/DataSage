"""
main.py
-------
FastAPI wrapper around the same pipeline the Streamlit app uses.

Why both a UI and an API: the Streamlit app is for a human exploring; the API is
for anything else -- a scheduled report, a Slack bot, a Power BI custom
connector, or an integration test. Both call `pipeline.answer`, so there is
exactly one implementation of the analysis and no chance of the two surfaces
disagreeing about a number.

Run:  uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasage import config                                # noqa: E402
from datasage.kpi import kpi_summary                       # noqa: E402
from datasage.pipeline import answer                       # noqa: E402
from datasage.rag import get_retriever                     # noqa: E402
from datasage.registry import load_registry                # noqa: E402
from datasage.warehouse import connect                     # noqa: E402

app = FastAPI(
    title="DataSage API",
    version="1.0.0",
    description=(
        "Business intelligence with its working shown. Every figure returned by "
        "this API was computed by SQL or pandas and reconciled; the language model "
        "only writes prose about numbers that already exist."
    ),
)

# CORS is open here because the service is intended to sit behind a gateway that
# handles auth. If you deploy this directly to the internet, restrict origins and
# put an API key in front of it -- there is no authentication in this layer.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_connection = None


def get_con():
    """One shared read-only connection, opened lazily on first use."""
    global _connection
    if _connection is None:
        _connection = connect(read_only=True)
    return _connection


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Why did SMB revenue fall in the West region in 2026-Q2?"])


class DriverEffect(BaseModel):
    driver: str
    effect: float
    plain_english: str


class AskResponse(BaseModel):
    question: str
    route: str
    narrative: str
    narrative_source: str
    sql: Optional[str] = None
    sql_source: Optional[str] = None
    rows: List[Dict[str, Any]] = []
    drivers: List[DriverEffect] = []
    contributions: List[Dict[str, Any]] = []
    statistics: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    verification: Dict[str, Any] = {}
    grounding: Dict[str, Any] = {}
    reconciliation_residual: Optional[float] = None
    warnings: List[str] = []
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Liveness probe. Also reports whether a model key is present."""
    ready = os.path.exists(config.WAREHOUSE_PATH)
    return {
        "status": "ok" if ready else "warehouse_missing",
        "warehouse": config.WAREHOUSE_PATH,
        "llm_configured": config.llm_available(),
        "llm_provider": config.LLM_PROVIDER if config.llm_available() else None,
    }


@app.get("/metrics")
def metrics():
    """The semantic layer, so a caller can see exactly how each KPI is defined."""
    reg = load_registry()
    return {
        "metrics": [
            {
                "key": m.key,
                "label": m.label,
                "sql": m.sql,
                "grain": m.grain,
                "definition": m.definition,
                "owner": m.owner,
                "caveats": m.caveats,
            }
            for m in reg.metrics.values()
        ],
        "dimensions": reg.dimensions,
        "synonyms": reg.synonyms,
    }


@app.get("/kpis")
def kpis(
    current: str = Query(..., description="Current period, e.g. 2026-Q2"),
    prior: Optional[str] = Query(None, description="Prior period for comparison"),
):
    """Headline KPI strip for a period, with optional prior-period comparison."""
    con = get_con()
    periods = [p for p in (current, prior) if p]
    placeholders = ", ".join("?" for _ in periods)
    fact = con.execute(
        f"SELECT * FROM fact_sales WHERE order_quarter IN ({placeholders})", periods
    ).df()
    if fact.empty:
        raise HTTPException(404, f"No data for period(s): {periods}")

    results = kpi_summary(fact, load_registry(), current_period=current, prior_period=prior)
    return {
        "current_period": current,
        "prior_period": prior,
        "kpis": [
            {
                "key": k.key, "label": k.label, "value": k.value, "formatted": k.formatted,
                "prior_value": k.prior_value, "delta": k.delta, "delta_pct": k.delta_pct,
            }
            for k in results
        ],
    }


@app.get("/search")
def search_docs(q: str = Query(..., min_length=2), k: int = Query(4, ge=1, le=10)):
    """Retrieval-only endpoint over the business documentation."""
    hits = get_retriever().search(q, k=k)
    return {
        "query": q,
        "results": [
            {"doc": h.chunk.doc, "heading": h.chunk.heading,
             "score": round(h.score, 4), "text": h.chunk.text}
            for h in hits
        ],
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    The main endpoint. Runs the full pipeline and returns the answer plus every
    piece of evidence behind it.

    Note the response includes `warnings`, `grounding` and
    `reconciliation_residual`. Those are not decoration: a caller that ignores
    them can end up reporting a figure the system itself flagged as unreliable.
    """
    try:
        a = answer(req.question, con=get_con())
    except Exception as e:
        raise HTTPException(500, f"Pipeline error: {type(e).__name__}: {e}")

    drivers: List[DriverEffect] = []
    contributions: List[Dict[str, Any]] = []
    residual = None

    if a.decomposition is not None:
        from datasage.decomposition import effects_as_frame
        eff = effects_as_frame(a.decomposition)
        drivers = [DriverEffect(**r) for r in eff.to_dict("records")]
        contributions = [
            {
                "slice": c.slice_label, "prior": c.prior_value, "current": c.current_value,
                "change": c.abs_change, "own_growth": c.pct_change,
                "share_of_movement": c.contribution_share,
                "orders_prior": c.prior_n, "orders_current": c.current_n,
            }
            for c in a.decomposition.contributions
        ]
        if a.decomposition.effects:
            residual = a.decomposition.effects.get("residual")

    return AskResponse(
        question=a.question,
        route=a.route,
        narrative=a.narrative,
        narrative_source=a.narrative_source,
        sql=a.sql or None,
        sql_source=a.sql_source or None,
        rows=a.data.to_dict("records") if a.data is not None else [],
        drivers=drivers,
        contributions=contributions,
        statistics=[
            {
                "test": t.test_name, "statistic": t.statistic, "p_value": t.p_value,
                "significant": t.significant, "verdict": t.verdict,
                "ci_low": t.ci_low, "ci_high": t.ci_high,
            }
            for t in a.stats
        ],
        sources=[
            {"doc": d["doc"], "heading": d["heading"], "score": round(d["score"], 4)}
            for d in a.doc_sources
        ],
        verification=a.verification,
        grounding=a.grounding,
        reconciliation_residual=residual,
        warnings=a.warnings,
        error=a.error or None,
    )
