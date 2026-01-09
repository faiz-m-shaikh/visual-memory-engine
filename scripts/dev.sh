#!/usr/bin/env bash
# Runs the API and the Vite dev server together. Ctrl-C stops both.
set -euo pipefail
cd "$(dirname "$0")/.."

backend/.venv/bin/vme serve &
trap 'kill $! 2>/dev/null; wait' EXIT
npm --prefix frontend run dev
