#!/usr/bin/env bash
# RoboColiseum hosted mode launcher: N Auriga agent processes, each = official tunnel client + its own
# episode GPU and loopback port range (python -m auriga.apps.robocoliseum_hosted agent).
#
# usage: scripts/robocoliseum_hosted.sh --state-file JOB.env --official-scripts DIR --config CONFIG.json \
#          --native-root GENIE_ROOT --runs-root DIR --gpus 0,1[,..] [--agents-per-gpu 1] [--base-port 47900] \
#          [--python PY] [--dry-run] [-- extra agent flags, e.g. --endpoint-env X --api-key-env Y]
#
# Agent i runs on GPU gpus[i / agents-per-gpu] with slot auriga_<i> (its agent_id is persisted per job and
# slot by the official agent_identity.py, so a relaunch inside the 30 s reconnect window reattaches), ports
# [base-port + 100*i, +20). K = number of agents must be <= PARALLELISM from the state file. The script stays
# in the foreground until every agent exits (drain -> 0); Ctrl-C/SIGTERM stops the agents it started.
# Credentials stay in the state file (mode 0600); nothing secret is printed or passed as an argument. With
# --host-file-guard (one agent) pass the model key as --api-key-file, so this script's environment never holds it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${AURIGA_PYTHON:-python}"
STATE= OFFICIAL= CONFIG= NATIVE= RUNS= GPUS= PER_GPU=1 BASE_PORT=47900 DRY=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --state-file) STATE="$2"; shift 2;;
    --official-scripts) OFFICIAL="$2"; shift 2;;
    --config) CONFIG="$2"; shift 2;;
    --native-root) NATIVE="$2"; shift 2;;
    --runs-root) RUNS="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --agents-per-gpu) PER_GPU="$2"; shift 2;;
    --base-port) BASE_PORT="$2"; shift 2;;
    --python) PY="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --) shift; EXTRA=("$@"); break;;
    *) echo "unknown argument: $1" >&2; exit 64;;
  esac
done
for name in STATE OFFICIAL CONFIG NATIVE RUNS GPUS; do
  [ -n "${!name}" ] || { echo "missing --$(echo "$name" | tr 'A-Z_' 'a-z-')" >&2; exit 64; }
done
# Absolute paths: the agents run from the Auriga checkout.
STATE="$(realpath -m "$STATE")" OFFICIAL="$(realpath -m "$OFFICIAL")" CONFIG="$(realpath -m "$CONFIG")"
NATIVE="$(realpath -m "$NATIVE")" RUNS="$(realpath -m "$RUNS")"
[ -f "$STATE" ] || { echo "state file not found: $STATE" >&2; exit 64; }
if [ "$(stat -c %a "$STATE")" != "600" ]; then echo "state file must be mode 0600: $STATE" >&2; exit 64; fi
IFS=, read -r -a GPU_LIST <<< "$GPUS"
K=$(( ${#GPU_LIST[@]} * PER_GPU ))
# PARALLELISM via the official reader (values never printed).
PARALLELISM=$("$PY" - "$OFFICIAL" "$STATE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
from common import read_state
print(int(read_state(sys.argv[2]).get("PARALLELISM") or 0))
EOF
)
if [ "$PARALLELISM" -lt 1 ] || [ "$K" -gt "$PARALLELISM" ]; then
  echo "requested $K agents but the job's PARALLELISM is $PARALLELISM" >&2; exit 64
fi
GUARD=0
for arg in "${EXTRA[@]}"; do [ "$arg" = "--host-file-guard" ] && GUARD=1; done
if [ "$GUARD" = 1 ] && [ "$K" -gt 1 ]; then
  # Agents of one user read each other's live sessions; the host guard refuses that (one agent per user).
  echo "--host-file-guard serves one agent per user (requested $K)" >&2; exit 64
fi
mkdir -p "$RUNS/agents"
COMMON=(--config "$CONFIG" --native-root "$NATIVE" --runs-root "$RUNS")
echo "hosted: K=$K agents (parallelism $PARALLELISM) on GPUs $GPUS, ports from $BASE_PORT, runs $RUNS"
if [ "$GUARD" = 1 ] && [ "$DRY" = 0 ]; then
  # The agent closes the state and key files before its own scan; a separate check here would find them open.
  # It renders every robot (and runs the host guard) before it dials, like this check.
  echo "hosted: --host-file-guard: the agent runs the configuration check itself before dialing"
else
  CHECK_EXTRA=()
  for arg in "${EXTRA[@]}"; do
    case "$arg" in --api-key-file) SKIP=1; continue;; esac
    if [ "${SKIP:-0}" = 1 ]; then SKIP=0; continue; fi
    CHECK_EXTRA+=("$arg")
  done
  (cd "$ROOT" && "$PY" -m auriga.apps.robocoliseum_hosted check "${COMMON[@]}" --port "$BASE_PORT" \
      ${CHECK_EXTRA[@]+"${CHECK_EXTRA[@]}"}) > "$RUNS/agents/check.json"
  echo "hosted: configuration check passed ($RUNS/agents/check.json)"
fi
[ "$DRY" = 1 ] && exit 0
PIDS=()
cleanup() { [ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for i in $(seq 0 $((K - 1))); do
  gpu="${GPU_LIST[$((i / PER_GPU))]}"
  slot="auriga_$i"
  (cd "$ROOT" && exec "$PY" -u -m auriga.apps.robocoliseum_hosted agent "${COMMON[@]}" --official-scripts "$OFFICIAL" \
      --state-file "$STATE" --slot "$slot" --gpu "$gpu" --port $((BASE_PORT + 100 * i)) "${EXTRA[@]}") \
      >> "$RUNS/agents/$slot.log" 2>&1 &
  PIDS+=($!)
  echo "hosted: started $slot pid ${PIDS[-1]} gpu $gpu log $RUNS/agents/$slot.log"
done
STATUS=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || STATUS=$?
done
PIDS=()
exit "$STATUS"
