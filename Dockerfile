# Single-stage build. The image only needs Python and a handful of wheels --
# no system database, because DuckDB is in-process. That is what keeps this
# deployable on a 512MB free tier.
FROM python:3.11-slim

# Never write .pyc files, never buffer stdout (so container logs appear live).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, in their own layer. Docker caches this layer, so editing
# application code does not trigger a full reinstall on every rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the dataset and warehouse AT IMAGE BUILD TIME, not at container start.
# The container then boots in about a second with data already present, which
# matters on hosts that health-check a new instance within 30 seconds.
RUN python data/generate_data.py && python -m datasage.warehouse

EXPOSE 8501

# Streamlit needs to listen on all interfaces to be reachable from outside the
# container, and $PORT is injected by most PaaS hosts.
ENV PORT=8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",8501)}/_stcore/health')"

CMD streamlit run app/streamlit_app.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0
