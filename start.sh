#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

BACKEND_HOST="${SIGNAI_HOST:-127.0.0.1}"
BACKEND_PORT="${SIGNAI_PORT:-8000}"
FRONTEND_PORT="5173"

echo "=================================================="
echo "  SignAI — Real-Time Sign Language Recognition"
echo "=================================================="
echo "Project root: $PROJECT_ROOT"

# Resolve Python interpreter (prefer project .venv inheriting Anaconda packages)
PYTHON_BIN=""
if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
else
  BASE_PYTHON="$(command -v /opt/anaconda3/bin/python3 || command -v python3 || true)"
  if [[ -z "$BASE_PYTHON" ]]; then
    echo "Error: Python 3 not found. Install Anaconda or Python 3.10+ first."
    exit 1
  fi
  echo "Creating project .venv (inheriting existing Anaconda packages)..."
  "$BASE_PYTHON" -m venv --system-site-packages "$PROJECT_ROOT/.venv"
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
fi

# Verify FastAPI is available in the selected Python environment
if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, torch, mediapipe, cv2" 2>/dev/null; then
  echo "Installing missing backend Python packages into .venv..."
  "$PYTHON_BIN" -m pip install -r "$PROJECT_ROOT/requirements.txt"
fi

# Verify Node.js and frontend dependencies
if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm not found. On macOS, run: brew install node"
  exit 1
fi

if [[ ! -d "$PROJECT_ROOT/frontend/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  (cd "$PROJECT_ROOT/frontend" && npm install)
fi

export PYTHONPATH="$PROJECT_ROOT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/signai-matplotlib}"
mkdir -p "$MPLCONFIGDIR"

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Shutting down SignAI services..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

echo "Starting FastAPI backend on http://127.0.0.1:${BACKEND_PORT} ..."
(
  cd "$PROJECT_ROOT"
  exec "$PYTHON_BIN" -m uvicorn backend.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

# Wait for backend readiness (up to 30s)
echo "Waiting for PyTorch model & MediaPipe initialization..."
READY=0
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Error: Backend exited unexpectedly."
    exit 1
  fi
  sleep 0.5
done

if [[ "$READY" -ne 1 ]]; then
  echo "Warning: Backend health check timed out; starting frontend anyway."
else
  echo "Backend ready!"
fi

echo "Starting Vite React frontend on http://localhost:${FRONTEND_PORT} ..."
(
  cd "$PROJECT_ROOT/frontend"
  exec npm run dev
) &
FRONTEND_PID=$!

echo ""
echo "SignAI is running:"
echo "  Frontend UI : http://localhost:${FRONTEND_PORT}"
echo "  Backend API : http://127.0.0.1:${BACKEND_PORT}/api/health"
echo "  Press Ctrl+C to stop both services."
echo ""

wait "$BACKEND_PID" "$FRONTEND_PID"
