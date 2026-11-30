#!/bin/bash
# Start the hosted agents of one robocoliseum.ai job and its replay collector (operator host).
# Installed as ~/hosted/start_job.sh; deploy/robocoliseum-hosted/README.md ("Run a job", "Online replay").
#
#   start_job.sh <JOB id prefix> <TAG> <ROUTE> [AGENTS]
#     JOB id prefix  matches exactly one ~/jobs/job-<JOB>.env (the job's official state file; never printed)
#     TAG            image tag auriga-rc-hosted:<TAG>; the collector runs from that image's own Auriga tree
#                    (copied out of the image to $AURIGA_OPERATOR_ROOT/hosted-collector/<TAG>; no container is
#                    started for it)
#     ROUTE          muze | primary | micu: the model route of every agent (one route per start; to switch routes,
#                    stop the job's agents and start again). The key is read from the operator profile into
#                    ~/hosted/<ROUTE>.key (mode 0600, never echoed); each agent gets its own copy, which it seals
#     AGENTS         number of agent containers (default 4, at most the job's PARALLELISM)
#   env AURIGA_OPERATOR_ROOT (required)  the operator's working directory; holds hosted-collector/<TAG>
#   env AURIGA_PYTHON (required)  the interpreter of the pinned Auriga environment (route probes, the collector)
#   env MUZE_RELAY_BASE_URL, PRIMARY_SINGBOX_BASE_URL  the base URL of the muze or primary route, required when that
#       route is used (micu reads MICU_API_BASE_URL from the operator profile)
#   env REPLAY_THUMBNAILS=off|first|all (default first: the first frame's colour cameras, so the replayer can tell
#       the task instance apart; all adds them to every frame)
#   env FAILOVER_ROUTES=micu[,primary]  in-episode failover alternates of every agent, in order (AURIGA_FAILOVER_ROUTES
#       of the container; each alternate's key goes to /job/failover-<route>.key, mode 0600, never echoed). Each one
#       is probed here and the result printed; an alternate that fails the probe is given anyway (the agent gates it
#       itself). Empty (default): no in-episode failover, as before
#   env AGENT_ARGS="--mujoco-timeout-s-per-row 2.5"  further agent flags (word-split; flags only, no quoting), the
#       same for every agent. supervise_job_v2.sh takes the same AGENT_ARGS, so a restarted agent keeps them
#
# Refuses to run while any container of this job is running: the job directories, sealed files, model keys and the
# collector of a live job are never touched (unsealing a live job makes its host guard refuse every new episode).
# Stop the job's agents first (docker stop -t 700 auriga-hosted-job<JOB>-<i>).
#
# Replay: one host process (systemd --user unit auriga-replay-<JOB>) listens on one unix socket per agent,
# ~/hosted/job-<JOB>/agent-<i>/replay/collector.sock, and stores packages under ~/hosted/replay/<JOB>/ (mode 0700, not
# mounted in any container). Each container mounts only its socket directory at /replay and runs
# `agent --replay-export unix:///replay/collector.sock`; the agent seals that directory (mode 0) while it runs.
# The packages are replayed by an operator-side replayer (README "Online replay").
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,35p "$0"; exit 64; }
A=${AURIGA_OPERATOR_ROOT:?set AURIGA_OPERATOR_ROOT to the operator working directory (holds hosted-collector/)}
PY=${AURIGA_PYTHON:?set AURIGA_PYTHON to the Auriga environment interpreter}
for p in "$A" "$PY"; do case "$p" in /*) ;; *) echo "AURIGA_OPERATOR_ROOT and AURIGA_PYTHON must be absolute: $p" >&2; exit 64;; esac; done
PREFIX=$1; TAG=$2; ROUTE=$3; AGENTS=${4:-4}
THUMBS=${REPLAY_THUMBNAILS:-first}
case "$THUMBS" in off|first|all) ;; *) echo "REPLAY_THUMBNAILS must be off, first or all" >&2; exit 64;; esac
case "$AGENTS" in ''|*[!0-9]*) echo "AGENTS must be a number" >&2; exit 64;; esac
shopt -s nullglob
files=(~/jobs/job-"$PREFIX"*.env)
[ ${#files[@]} -eq 1 ] || { echo "job prefix $PREFIX matches ${#files[@]} state files in ~/jobs" >&2; exit 64; }
JOBFILE=${files[0]}; JOB=$(basename "$JOBFILE" .env); JOB=${JOB#job-}

# A live job is never touched.
running=$(docker ps --format '{{.Names}}' | grep -E "^auriga-hosted-job${JOB}-[0-9]+\$" || true)
if [ -n "$running" ]; then
  echo "job $JOB has running agent containers; refusing (stop them first with docker stop -t 700):" >&2
  echo "$running" >&2
  exit 65
fi

PAR=$(sed -n 's/^PARALLELISM=["'"'"']\{0,1\}\([0-9]*\).*/\1/p' "$JOBFILE" | head -1)
if [ -n "$PAR" ] && [ "$AGENTS" -gt "$PAR" ]; then echo "AGENTS $AGENTS > job PARALLELISM $PAR" >&2; exit 64; fi
docker image inspect auriga-rc-hosted:$TAG >/dev/null 2>&1 || { echo "image auriga-rc-hosted:$TAG is missing" >&2; exit 64; }
# A full disk fails every episode (ENOSPC reads as a model route outage).
AVAIL=$(df -B1G --output=avail "$HOME" | tail -1 | tr -d ' ')
[ "${AVAIL:-0}" -ge "${MIN_FREE_GB:-50}" ] || { echo "only ${AVAIL}G free on $HOME (need ${MIN_FREE_GB:-50}G; MIN_FREE_GB overrides)" >&2; exit 64; }

# The collector's source: the image's own Auriga tree (no build context needed; docker create starts nothing).
SRC=$A/hosted-collector/$TAG
# configs/ too: the failover probe below asks for the submission config's model and effort.
if [ ! -f $SRC/auriga/apps/robocoliseum_hosted/replay.py ] || [ ! -f $SRC/configs/robocoliseum-submission-s2.json ]; then
  rm -rf "$SRC.tmp"; mkdir -p "$SRC.tmp"
  cid=$(docker create auriga-rc-hosted:$TAG)
  docker cp "$cid:/opt/auriga/auriga" "$SRC.tmp/auriga" >/dev/null && docker cp "$cid:/opt/auriga/configs" "$SRC.tmp/configs" >/dev/null \
    && docker rm "$cid" >/dev/null \
    || { docker rm "$cid" >/dev/null 2>&1 || true; echo "cannot copy the Auriga tree out of auriga-rc-hosted:$TAG" >&2; exit 1; }
  [ -f $SRC.tmp/auriga/apps/robocoliseum_hosted/replay.py ] || { echo "auriga-rc-hosted:$TAG has no replay collector" >&2; exit 64; }
  rm -rf "$SRC"; mv "$SRC.tmp" "$SRC"
fi

# A value of the operator profile, written to file descriptor 3 only: whatever .bashrc prints goes to /dev/null,
# and nothing is evaluated here.
profile_value() { bash -ic "printf %s \"\${$1}\" >&3" 3>&1 >/dev/null 2>&1 </dev/null; }
route_setup() {  # route -> KEY_VAR ENDPOINT_VAR BASE, and ~/hosted/<route>.key (0600) from the profile
  case "$1" in
    muze)    KEY_VAR=MUZE_API_KEY;     ENDPOINT_VAR=MUZE_RELAY_BASE_URL;      BASE=${MUZE_RELAY_BASE_URL:-};;
    primary) KEY_VAR=OPENAI_API_KEY;   ENDPOINT_VAR=PRIMARY_SINGBOX_BASE_URL; BASE=${PRIMARY_SINGBOX_BASE_URL:-};;
    micu)    KEY_VAR=MICU_GPT_API_KEY; ENDPOINT_VAR=MICU_API_BASE_URL;        BASE=;;
    *) echo "route must be muze, primary or micu: $1" >&2; exit 64;;
  esac
  if [ "$1" != micu ] && [ -z "$BASE" ]; then echo "set $ENDPOINT_VAR to the base URL of route $1" >&2; exit 64; fi
  local k=$HOME/hosted/$1.key
  ( umask 077; profile_value "$KEY_VAR" > "$k.tmp" || true )
  if [ ! -s "$k.tmp" ]; then rm -f "$k.tmp"; echo "$KEY_VAR is not set in the profile" >&2; exit 64; fi
  chmod 600 "$k.tmp"; mv -f "$k.tmp" "$k"
  if [ "$1" = micu ]; then
    BASE=$(profile_value MICU_API_BASE_URL || true)
    case "$BASE" in https://*|http://127.0.0.1:*) ;; *) echo "MICU_API_BASE_URL is not set in the profile" >&2; exit 64;; esac
  fi
}
# In-episode failover alternates (FAILOVER_ROUTES): their -e flags, probed once here (printed, never gating).
FAILOVER=(); FARGS=()
IFS=, read -ra failover_routes <<< "${FAILOVER_ROUTES:-}"
for r in "${failover_routes[@]}"; do
  [ -n "$r" ] || continue
  [ "$r" != "$ROUTE" ] || { echo "FAILOVER_ROUTES must not repeat ROUTE ($r)" >&2; exit 64; }
  route_setup "$r"
  FARGS+=(-e "$ENDPOINT_VAR=$BASE"); FAILOVER+=("$r")
  if (cd "$SRC" && PYTHONPATH=$SRC timeout 150 $PY -m auriga.apps.robocoliseum_hosted.route_health \
        --base "$BASE" --key-file "$HOME/hosted/$r.key" --config configs/robocoliseum-submission-s2.json >/dev/null 2>&1); then
    echo "failover route $r: probe ok"
  else
    echo "failover route $r: probe FAILED (given anyway; the agent probes it before any switch)"
  fi
done
[ ${#FAILOVER[@]} -gt 0 ] && FARGS+=(-e "AURIGA_FAILOVER_ROUTES=$(IFS=,; echo "${FAILOVER[*]}")")
read -ra EXTRA <<< "${AGENT_ARGS:-}"
route_setup "$ROUTE"
KEYFILE=$HOME/hosted/$ROUTE.key

# Agent directories (an earlier non-empty runs/ is kept aside), sealed files restored, stale sockets removed.
SOCKETS=()
for i in $(seq 0 $((AGENTS - 1))); do
  J=$HOME/hosted/job-$JOB/agent-$i
  [ -d $J/runs ] && [ -n "$(ls -A $J/runs 2>/dev/null)" ] && mv $J/runs $J/runs-before-$(date +%Y%m%dT%H%M%S)
  mkdir -p $J/job $J/runs $J/ids $J/replay
  chmod 600 $J/job/* 2>/dev/null || true; chmod 700 $J/replay
  if [ -n "$(find $J/replay -mindepth 1 -maxdepth 1 ! -type s -print -quit)" ]; then
    echo "$J/replay must hold only the collector socket" >&2; exit 64
  fi
  find $J/replay -mindepth 1 -maxdepth 1 -type s -delete      # a stale socket would pass the readiness check below
  install -m 600 "$JOBFILE" $J/job/job.env
  install -m 600 "$KEYFILE" $J/job/model.key
  for f in $J/job/failover-*.key; do                          # an alternate of an earlier start that is not given now
    case ",${FAILOVER[*]:-}," in *",$(basename "$f" .key | sed 's/^failover-//'),"*) ;; *) rm -f "$f";; esac
  done
  for r in "${FAILOVER[@]}"; do install -m 600 "$HOME/hosted/$r.key" $J/job/failover-$r.key; done
  SOCKETS+=(--socket "agent-$i=$J/replay/collector.sock")
done

# The collector (host process): write-only, one socket per agent, packages under ~/hosted/replay/<JOB>.
UNIT=auriga-replay-$JOB
mkdir -p $HOME/hosted/replay && chmod 700 $HOME/hosted/replay
if systemctl --user is-active -q $UNIT; then systemctl --user stop $UNIT; fi
systemctl --user reset-failed $UNIT 2>/dev/null || true
systemd-run --user --unit $UNIT --setenv=PYTHONPATH=$SRC --working-directory=$SRC \
  $PY -m auriga.apps.robocoliseum_hosted.replay collect --out $HOME/hosted/replay/$JOB "${SOCKETS[@]}" >/dev/null
for i in $(seq 0 $((AGENTS - 1))); do
  S=$HOME/hosted/job-$JOB/agent-$i/replay/collector.sock
  for _ in $(seq 1 50); do [ -S $S ] && break; sleep .2; done
  [ -S $S ] || { echo "collector socket $S did not appear (journalctl --user -u $UNIT)" >&2; exit 1; }
done
systemctl --user is-active -q $UNIT || { echo "collector $UNIT is not running (journalctl --user -u $UNIT)" >&2; exit 1; }
echo "collector $UNIT -> ~/hosted/replay/$JOB (source $SRC)"

for i in $(seq 0 $((AGENTS - 1))); do
  J=$HOME/hosted/job-$JOB/agent-$i
  docker rm auriga-hosted-job$JOB-$i >/dev/null 2>&1 || true      # a stopped container of an earlier start only
  docker run -d --name auriga-hosted-job$JOB-$i --restart no \
    --network host --init --user "$(id -u):$(id -g)" --read-only \
    --tmpfs /tmp:rw,exec,mode=1777,size=4g --tmpfs /home/auriga:rw,exec,mode=1777,size=1g \
    --cap-drop ALL --security-opt no-new-privileges \
    -e AURIGA_MODEL_ROUTE=$ROUTE -e $ENDPOINT_VAR=$BASE "${FARGS[@]}" \
    -e AURIGA_SLOT=auriga_$i -e AURIGA_PORT=$((47900 + 100 * i)) \
    -v $J/job:/job -v $J/runs:/runs -v $J/ids:/ids -v $J/replay:/replay auriga-rc-hosted:$TAG \
    agent --replay-export unix:///replay/collector.sock --replay-thumbnails $THUMBS "${EXTRA[@]}" >/dev/null
  echo "started agent $i (route $ROUTE, failover ${FAILOVER[*]:-none}, agent args ${EXTRA[*]:-none})"
done
sleep 60
for i in $(seq 0 $((AGENTS - 1))); do
  echo "== agent $i"; docker logs --tail 6 auriga-hosted-job$JOB-$i 2>&1 | grep -v -i "token\|key" | cut -c1-200
done
