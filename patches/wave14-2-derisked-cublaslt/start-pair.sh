#!/usr/bin/env bash
# Sanitized dual-Spark launcher for Wave 14.2 (jayleaton/deepseek-v41-tensorfold-spark)
# + Vision sidecar + Mia EXL3 v3 2.5bpw DERISKED.
#
# Required env overrides for your cluster:
#   WORKER       SSH target for rank 1 over your 200GbE link (e.g. "user@10.0.0.10")
#   WORKER_DIR   Path to jayleaton-w14 checkout on Worker (default: "$HOME/jayleaton-w14")
#   MODEL_DIR    Path to DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw on Head
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

WORKER="${WORKER:?set WORKER (e.g. user@spark-worker)}"
WORKER_DIR="${WORKER_DIR:-\$HOME/jayleaton-w14}"
MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to local EXL3 v3 2.5bpw model directory}"
VISION_IMAGE="${VISION_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
VISION_PORT="${VISION_PORT:-18950}"
API_PORT="${API_PORT:-8000}"
R0_NAME="${R0_NAME:-dsv41-w14-r0}"
R1_NAME="${R1_NAME:-dsv41-w14-r1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE="${1:-start}"

stop_pair() {
  docker rm -f "$R0_NAME" >/dev/null 2>&1 || true
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" "docker rm -f '$R1_NAME' >/dev/null 2>&1 || true"
}

start_vision() {
  docker rm -f dsv41-vision >/dev/null 2>&1 || true
  docker run -d --restart unless-stopped --name dsv41-vision --gpus all --ipc=host --network host \
    -e VISION_PRELOAD=1 -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=131072 -e MALLOC_TRIM_THRESHOLD_=131072 \
    -v "$MODEL_DIR:/model:ro" -v "$PWD/scripts/vision:/vision:ro" \
    "$VISION_IMAGE" python3 /vision/vision_encoder.py \
    --model /model --host 127.0.0.1 --port "$VISION_PORT" --max-images 50 --max-rows 40000 --cache-mib 0 --preload >/dev/null
  for _ in $(seq 1 90); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', int('$VISION_PORT')), 1); s.close()" 2>/dev/null; then
      echo "vision sidecar ready on 127.0.0.1:$VISION_PORT"
      return 0
    fi
    sleep 1
  done
  docker logs --tail 30 dsv41-vision >&2 || true
  echo "vision sidecar failed to start" >&2
  return 1
}

case "$MODE" in
  stop)
    stop_pair
    docker rm -f dsv41-vision >/dev/null 2>&1 || true
    exit 0
    ;;
  vision)
    start_vision
    exit 0
    ;;
  start|restart)
    stop_pair
    start_vision
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" "cd $WORKER_DIR && bash scripts/run-zig.sh 1 --detach"
    bash scripts/run-zig.sh 0 --detach
    start=$SECONDS
    until curl -sf --max-time 5 "http://127.0.0.1:${API_PORT}/health" | grep -q '"status": "ok"'; do
      if [[ "$(docker inspect -f '{{.State.Running}}' "$R0_NAME" 2>/dev/null || echo false)" != true ]]; then
        echo "rank 0 exited early" >&2
        docker logs --tail 40 "$R0_NAME" >&2 || true
        exit 1
      fi
      if [[ "$(ssh -o BatchMode=yes "$WORKER" "docker inspect -f '{{.State.Running}}' '$R1_NAME' 2>/dev/null || echo false")" != true ]]; then
        echo "rank 1 exited early" >&2
        ssh -o BatchMode=yes "$WORKER" "docker logs --tail 40 '$R1_NAME'" >&2 || true
        exit 1
      fi
      (( SECONDS - start < WAIT_TIMEOUT )) || { echo "timeout after ${WAIT_TIMEOUT}s" >&2; exit 1; }
      sleep 5
    done
    echo "Wave 14.2 pair healthy after $((SECONDS - start))s"
    ;;
  *)
    echo "usage: $0 [start|restart|stop|vision]" >&2
    exit 2
    ;;
esac
