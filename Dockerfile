# Single-stage build. The image only needs Python and a handful of wheels --
# no system database, because DuckDB is in-process. That is what keeps this
# deployable on a small free-tier container.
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
RUN chmod +x start.sh

# Build the dataset and warehouse AT IMAGE BUILD TIME, not at container start.
# The container then boots in about a second with data already present, which
# matters on hosts that health-check a new instance within 30 seconds.
RUN python data/generate_data.py && python -m datasage.warehouse

# Documentation only. The actual port is whatever the platform injects as $PORT;
# see start.sh. Deliberately NOT setting `ENV PORT=8501` here: a baked-in value
# competes with the platform's injected one and makes failures harder to read.
EXPOSE 8501

# No HEALTHCHECK instruction. Railway, Render and Fly run their own probe against
# the path configured in railway.json (/_stcore/health), and the Docker-level
# check added nothing except a line of fragile nested quoting that broke the build.

# Exec form: no shell wrapper, so SIGTERM reaches the app cleanly on redeploy.
CMD ["./start.sh"]
