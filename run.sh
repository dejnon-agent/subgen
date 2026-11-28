#!/bin/sh
# Start the web UI. Env: PORT (4330), HOST (0.0.0.0), SUBGEN_DATA (./data), YT_DLP, SUBGEN_NO_SUGGEST=1.
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
exec .venv/bin/python app/server.py "$@"
