#!/bin/sh
# start.sh -- container entrypoint.
#
# WHY THIS FILE EXISTS
#   Railway (and several buildpacks) can inject STREAMLIT_SERVER_PORT holding the
#   LITERAL, unexpanded string "$PORT". Streamlit reads an environment variable
#   for every config key, so that literal string reaches the port parser and kills
#   the container on boot with:
#
#       Error: Invalid value for '--server.port' (env var: 'STREAMLIT_SERVER_PORT'):
#       '$PORT' is not a valid integer.
#
#   Clearing those variables here makes the command-line flags below the single
#   source of truth, which is the only arrangement that behaves identically on
#   Railway, Render, Fly, Spaces and a laptop.
#
#   Doing this in a script rather than inline in CMD also means the expansion
#   happens in a real shell every time, regardless of whether the platform
#   overrides the start command.

set -e

# Drop anything the platform may have injected in unexpanded form.
unset STREAMLIT_SERVER_PORT
unset STREAMLIT_SERVER_ADDRESS

# Fall back to 8501 for local runs where no platform injects a port.
PORT="${PORT:-8501}"

# Guard against PORT itself arriving empty or unexpanded. Without this the
# container would fail with the same unhelpful parser error it was meant to fix.
case "$PORT" in
    '' | *[!0-9]*)
        echo "WARNING: PORT='$PORT' is not a number. Falling back to 8501."
        PORT=8501
        ;;
esac

echo "DataSage starting on port ${PORT}"

# Build the warehouse if the image did not ship with one. Normally this is a
# no-op because the Dockerfile builds it at image-build time, but it makes the
# script safe to run on a platform that mounts an empty volume over /app/data.
if [ ! -f "data/northpeak.duckdb" ]; then
    echo "No warehouse found. Generating data and building it now..."
    python data/generate_data.py
    python -m datasage.warehouse
fi

# exec replaces the shell with Streamlit, so signals (SIGTERM on redeploy) reach
# the app directly instead of being swallowed by the wrapper process.
exec streamlit run app/streamlit_app.py \
    --server.port="${PORT}" \
    --server.address=0.0.0.0 \
    --server.headless=true
