#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_UVICORN="$BACKEND_DIR/.venv/bin/uvicorn"

export PYTORCH_ENABLE_MPS_FALLBACK=1

if [[ "${1:-}" == "--dev" ]]; then
  echo "啟動開發模式 (Backend :8000 + Vite :5173)..."
  cd "$BACKEND_DIR"
  "$VENV_UVICORN" app.main:app --host 127.0.0.1 --port 8000 --reload &
  BACK_PID=$!
  trap 'kill $BACK_PID 2>/dev/null || true' EXIT INT TERM

  cd "$FRONTEND_DIR"
  (sleep 2 && open "http://127.0.0.1:5173") &
  npm run dev
  exit 0
fi

if [[ ! -f "$FRONTEND_DIR/dist/index.html" ]]; then
  echo "正在建置前端介面 (frontend/dist)..."
  cd "$FRONTEND_DIR"
  npm run build
fi

# The UI can offer reconnect even when the library volume is unavailable.
drumforge_responds() {
  local reply
  reply="$(curl -sS --noproxy '*' --max-time 3 http://127.0.0.1:8000/api/health 2>/dev/null)" || return 1
  [[ "$reply" == *'"status":"ok"'* || "$reply" == *'"code":"storage_offline"'* ]]
}

if drumforge_responds; then
  echo "偵測到 DrumForge AI 服務已在執行，正在開啟瀏覽器..."
  open "http://127.0.0.1:8000"
  exit 0
fi

echo "正在啟動 DrumForge AI 本機服務 (http://127.0.0.1:8000)..."
cd "$BACKEND_DIR"
"$VENV_UVICORN" app.main:app --host 127.0.0.1 --port 8000 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 40); do
  if drumforge_responds; then
    echo "服務就緒，正在開啟瀏覽器..."
    open "http://127.0.0.1:8000"
    break
  fi
  sleep 0.25
done

echo "提示：請保持此視窗開啟，按 Ctrl+C 可停止服務。"
wait "$SERVER_PID"
