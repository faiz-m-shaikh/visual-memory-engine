#!/usr/bin/env bash
# Installs whatever is missing, builds the interface and serves the app on one port.
set -euo pipefail
cd "$(dirname "$0")/.."

python="${PYTHON:-python3}"
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
  echo "Python 3.11 or newer is required. Set PYTHON to point at one." >&2
  exit 1
fi

if [ ! -x backend/.venv/bin/vme ]; then
  echo "Installing the backend (PyTorch makes this a large download)..."
  "$python" -m venv backend/.venv
  backend/.venv/bin/pip install --quiet --upgrade pip
  backend/.venv/bin/pip install --quiet -e backend
fi

if [ ! -d frontend/node_modules ]; then
  echo "Installing the frontend..."
  npm --prefix frontend ci --no-fund --no-audit
fi
npm --prefix frontend run build --silent

echo "Open http://127.0.0.1:${VME_PORT:-8765}"
exec backend/.venv/bin/vme serve
