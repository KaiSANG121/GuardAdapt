#!/usr/bin/env bash
set -euo pipefail

source /home/kaisang/GuardAdapt/env.sh
export HF_HUB_OFFLINE=1

OUT_DIR="/home/kaisang/GuardAdapt/outputs"
PID_FILE="${OUT_DIR}/serve_nexarm_pi05.pid"
LOG_FILE="${OUT_DIR}/serve_nexarm_pi05.log"
CAL_DIR="/home/kaisang/GuardAdapt/checkpoints/nexarm_guardadapt_cal"
HOST="${1:-127.0.0.1}"
PORT="${2:-8765}"

mkdir -p "$OUT_DIR"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(tr -d "[:space:]" < "$PID_FILE")"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Policy server already running (PID=$OLD_PID). Checking /health..."
    curl -sS --max-time 3 "http://${HOST}:${PORT}/health" && echo ""
    exit 0
  fi
fi

nohup setsid /home/kaisang/GuardAdapt/.venv/bin/python -u \
  /home/kaisang/GuardAdapt/real_robot/serve_nexarm_pi05.py \
  --host "$HOST" --port "$PORT" \
  --cal-dir "$CAL_DIR" \
  > "$LOG_FILE" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched policy server PID=$PID, waiting for /health..."

for _ in $(seq 1 90); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: Policy server exited prematurely. Log:"
    tail -n 30 "$LOG_FILE"
    exit 1
  fi
  if resp="$(curl -sS --max-time 2 "http://${HOST}:${PORT}/health" 2>/dev/null)"; then
    echo "READY: $resp"
    exit 0
  fi
  sleep 1
done

echo "ERROR: Timed out waiting for /health. Log:"
tail -n 30 "$LOG_FILE"
exit 1
