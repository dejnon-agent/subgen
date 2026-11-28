#!/bin/sh
# One-time setup: a Python virtual environment with the pipeline's dependencies. Needs Python 3.10+ on Apple Silicon.
# Nothing else is installed. ffmpeg is optional (see README).
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "subgen needs Python 3.10 or newer (found: $("$PY" --version 2>&1 || echo none))."
  echo "Get it from https://www.python.org/downloads/macos/ (no Xcode needed), or set PYTHON=/path/to/python3."
  exit 1
fi
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Warning: subgen currently supports Apple Silicon Macs only (MLX)."
fi
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo
echo "Done. Start the app with: ./run.sh"
