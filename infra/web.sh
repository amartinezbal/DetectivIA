#!/usr/bin/env bash
# Start the game in the browser: the API (port 8000) and the web page (port 5173).
# The characters' model must be running too: ./infra/ollama/serve.sh in another terminal.
# Ctrl-C stops both.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run uvicorn detectivia_backend.main:app --port "${BACKEND_PORT:-8000}" &
backend=$!
trap 'kill "$backend" 2>/dev/null || true' EXIT

cd frontend
[ -d node_modules ] || pnpm install
echo
echo "  DetectivIA: open http://localhost:5173"
echo
VITE_BACKEND_URL="http://localhost:${BACKEND_PORT:-8000}" pnpm dev
