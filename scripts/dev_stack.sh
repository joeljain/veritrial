#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
UVICORN_APP="${UVICORN_APP:-src.service.api:app}"

check_port() {
  local port="$1"
  local label="$2"
  if lsof -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Error: $label port $port is already in use." >&2
    exit 1
  fi
}

check_port "$BACKEND_PORT" "Backend (FastAPI)"
check_port "$FRONTEND_PORT" "Frontend (Vite)"

if [[ ! -x "$ROOT_DIR/.venv/bin/uvicorn" ]]; then
  echo "Error: .venv/bin/uvicorn not found at $ROOT_DIR/.venv/bin/uvicorn" >&2
  exit 1
fi

if [[ ! -d "$ROOT_DIR/frontend/node_modules" ]]; then
  echo "Error: frontend/node_modules missing. Run 'cd frontend && npm install' first." >&2
  exit 1
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  echo ""
  echo "Shutting down VeriTrial dev stack..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" >/dev/null 2>&1; then
    kill "$FRONTEND_PID" >/dev/null 2>&1 || true
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
  exit "$exit_code"
}

trap cleanup EXIT INT TERM

echo "Starting VeriTrial FastAPI backend on http://127.0.0.1:${BACKEND_PORT} (preload=${VERITRIAL_PRELOAD:-1}) ..."
(
  cd "$ROOT_DIR"
  export VERITRIAL_PRELOAD="${VERITRIAL_PRELOAD:-1}"
  if [[ -d "$HOME/.cache/huggingface/hub" ]]; then
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  fi
  exec "$ROOT_DIR/.venv/bin/uvicorn" "$UVICORN_APP" --reload --host 127.0.0.1 --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

echo "Starting Vite workbench on http://localhost:${FRONTEND_PORT} ..."
(
  cd "$ROOT_DIR/frontend"
  exec npm run dev -- --port "$FRONTEND_PORT"
) &
FRONTEND_PID=$!

wait "$BACKEND_PID" "$FRONTEND_PID"
