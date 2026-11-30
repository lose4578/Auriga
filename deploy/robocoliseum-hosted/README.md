# Hosted agent container (robocoliseum.ai submission)

This directory packages [hosted mode](../../docs/development/robocoliseum-hosted.md) as a docker image. Each
container runs one agent with `--host-file-guard`, and the actor runs without its sandbox
([submission compliance](../../docs/design/robocoliseum-submission-compliance.md#without-the-sandbox)). The
container is the OS boundary that the guard alone cannot give. Its filesystem is the image plus three mounts:

| Path | What it holds |
| --- | --- |
| `/opt/auriga` | `scripts/rc2_submission_tree.py --out` export: `SUBMISSION_TREE.json`, no `HARNESS_PRIVATE`, read-only |
| `/opt/genie-policy-root` | `--native-out` policy-host root: `app/robot_cfg`, `utils/IK-SDK`, presets reduced to `task_name`/`sub_task_name` |
| `/opt/official-scripts` | official `challenge-route-inference/scripts` (`tunnel_client.py`, `agent_identity.py`, `common.py` ...) |
| `/usr/local/lib/python3.12/site-packages` | dependencies of the pinned Auriga environment (`requirements.lock.txt`, websockets 15.0.1, ik_solver 0.4.3). Auriga itself is not installed |
| `/job` (mount) | `job.env` (the job state file) and `model.key`, both mode 0600 and owned by the container user. The agent sets them to mode 0 while it runs |
| `/runs` (mount) | `agent.json` and the session directories |
| `/ids` (mount) | the official `agent_<job>_<slot>.id`, so a restarted container keeps its agent id |

The image has no Genie checkout, no asset release, no run history and no credentials. The episode tree is the
only Auriga tree in it. The container user is the host uid that owns `/job`, never root, because root reads files
whatever their mode.

## Build

On the build host, from a checkout of this branch. `$CONTEXT` is a missing or empty directory, `$GENIE` a Genie Sim
v3.7 checkout, `$OFFICIAL` the official `challenge-route-inference/scripts` directory and `$AURIGA_PYTHON` the
interpreter of the pinned Auriga environment:

```bash
deploy/robocoliseum-hosted/prepare_context.sh --out "$CONTEXT" --rev HEAD \
  --genie "$GENIE" --official "$OFFICIAL" --python "$AURIGA_PYTHON"
docker build --network host --build-arg AURIGA_REV=$(git rev-parse HEAD) \
  -t auriga-rc-hosted:$(git rev-parse --short HEAD) "$CONTEXT"
```

`prepare_context.sh` checks that the environment's site-packages match every pin in the lock file. It copies them
without the editable Auriga install (its finder points at a host checkout), pip, wheel and bytecode. The image
build is offline: nothing is installed from a package index during the build.

The image is about 1.3 GB on disk (342 MB compressed). To move it to another host, run `docker save
auriga-rc-hosted:<tag> | ssh <host> docker load`.

## Check without a job

```bash
docker run --rm --network none --init --user "$(id -u):$(id -g)" --read-only \
  --tmpfs /tmp:rw,exec,mode=1777,size=4g --tmpfs /home/auriga:rw,exec,mode=1777,size=1g \
  --cap-drop ALL --security-opt no-new-privileges -v /tmp/check-runs:/runs auriga-rc-hosted:<tag> check
```

This renders every served robot and runs the host guard over the container's `/`. It prints one record per
robot, and every record must show `"passed": true` with `"finding_count": 0`. The check renders without the model
route, so no key is needed. The agent repeats the check with the route before it dials.

## Offline mock session (no platform)

`mock_session.py` plays the gateway side on the host's loopback: warmup and ready, queued, session_open, data
frames, an `episode_done` notice, session_close and drain. It sends synthetic G2 OmniPicker frames (about 1.9 MB,
three 640x480 JPEG views with depth) and records each answer's latency. Run it with the Auriga environment's
Python, then start the agent container against it. Use the commands in "Run a job" below, with this `job` directory
and the route's base URL variable:

```bash
M=<scratch directory>; mkdir -p $M/job $M/runs $M/ids   # $M/job/model.key: see below
"$AURIGA_PYTHON" deploy/robocoliseum-hosted/mock_session.py \
  --official "$CONTEXT/official-scripts" --job-dir $M/job --record $M/mock-record.json --port 47811
```

## Run a job

The owner logs in and creates the job with the official skills (`challenge-*`). Nothing here logs in or
creates a job. Start the agents only after the job exists, from the job's state file (`JOB_UUID`, `JOB_TOKEN`,
`TUNNEL_ENDPOINT`, `PARALLELISM`).

For each agent `i` (`0 .. K-1`, with `K <= PARALLELISM`):

```bash
J=$HOME/hosted/job-123/agent-$i; mkdir -p $J/job $J/runs $J/ids
install -m 600 ~/jobs/job-123.env $J/job/job.env            # one copy per container: each one seals its own
( umask 077; bash -ic 'printf %s "$MUZE_API_KEY" >&3' 3>$J/job/model.key >/dev/null 2>&1 </dev/null )
                                                             # never echo the key; .bashrc output goes to /dev/null
docker run -d --name auriga-hosted-job123-$i --restart no \
  --network host --init --user "$(id -u):$(id -g)" --read-only \
  --tmpfs /tmp:rw,exec,mode=1777,size=4g --tmpfs /home/auriga:rw,exec,mode=1777,size=1g \
  --cap-drop ALL --security-opt no-new-privileges \
  -e MUZE_RELAY_BASE_URL=<relay base URL> \
  -e AURIGA_SLOT=auriga_$i -e AURIGA_PORT=$((47900 + 100 * i)) \
  -v $J/job:/job -v $J/runs:/runs -v $J/ids:/ids auriga-rc-hosted:<tag>
```

- Model routes (`AURIGA_MODEL_ROUTE`; the key of that route goes in `model.key`). Every route serves the same
  episode config (`gpt-6.2-astra`, effort high, Responses API), and the route probe tests exactly that on the chosen
  route:

  | Route | `-e` flags | Key in `model.key` |
  | --- | --- | --- |
  | primary | `-e AURIGA_MODEL_ROUTE=primary -e PRIMARY_SINGBOX_BASE_URL=<relay base URL>` | `OPENAI_API_KEY` |
  | muze (image default) | `-e MUZE_RELAY_BASE_URL=<relay base URL>` | `MUZE_API_KEY` |
  | micu | `-e AURIGA_MODEL_ROUTE=micu -e MICU_API_BASE_URL=<provider base URL>` | `MICU_GPT_API_KEY` |

  The micu `docker run` line, otherwise identical to the one above:

  ```bash
  ( umask 077; bash -ic 'printf %s "$MICU_GPT_API_KEY" >&3' 3>$J/job/model.key >/dev/null 2>&1 </dev/null )
  docker run -d --name auriga-hosted-job123-$i --restart no \
    --network host --init --user "$(id -u):$(id -g)" --read-only \
    --tmpfs /tmp:rw,exec,mode=1777,size=4g --tmpfs /home/auriga:rw,exec,mode=1777,size=1g \
    --cap-drop ALL --security-opt no-new-privileges \
    -e AURIGA_MODEL_ROUTE=micu -e MICU_API_BASE_URL=<provider base URL> \
    -e AURIGA_SLOT=auriga_$i -e AURIGA_PORT=$((47900 + 100 * i)) \
    -v $J/job:/job -v $J/runs:/runs -v $J/ids:/ids auriga-rc-hosted:<tag>
  ```

  A provider route that is not a loopback relay is reachable by the actor (unsandboxed, `--network host`) anyway,
  as it can reach the internet. The episodes' model proxy and the probe connect directly (no environment proxy). The
  entry point passes `--model-route <route>`, which is recorded in `agent.json`, every `hosted-session.json` (per
  episode) and every replay package (`model_route`), so results can be split by route. With `--network host` the
  container reaches the host's loopback relays and the platform tunnel.
- [`start_job.sh`](start_job.sh) (installed on the operator host as `~/hosted/start_job.sh`) does all of this per
  agent: `start_job.sh <JOB prefix> <TAG> <ROUTE> [AGENTS]`, one route (`muze`, `primary` or `micu`) for every agent
  of that start. It needs `AURIGA_OPERATOR_ROOT` (the operator's working directory), `AURIGA_PYTHON` (the Auriga
  environment's interpreter) and, for the muze and primary routes, the route's base URL variable in its environment,
  and stops with a message naming the missing one. It writes the key file `~/hosted/<ROUTE>.key` (0600, from the
  operator profile through a file descriptor, never echoed or evaluated; each agent gets its own copy, which it
  seals), starts the replay collector (from the image's own Auriga tree, copied to
  `$AURIGA_OPERATOR_ROOT/hosted-collector/<TAG>`) and one container per agent with `--replay-export` and
  `--replay-thumbnails first` (`REPLAY_THUMBNAILS=off|first|all`). It refuses to run while any
  `auriga-hosted-job<JOB>-<i>` container is running, so a live job's directories, sealed files, keys and collector
  are never touched. `FAILOVER_ROUTES=micu` gives every agent in-episode failover alternates (key in
  `/job/failover-<route>.key`, `AURIGA_FAILOVER_ROUTES`; each alternate is probed once and the result printed), and
  `AGENT_ARGS="--mujoco-timeout-s-per-row 2.5"` adds agent flags; [`supervise_job_v2.sh`](supervise_job_v2.sh)
  (which needs `AURIGA_PYTHON` and `AURIGA_CHECKOUT`, a checkout for its route probes) takes the same two variables,
  so a restarted agent keeps them. Both default to empty (the earlier behaviour). Without the supervisor, check the
  route first (`python -m auriga.apps.robocoliseum_hosted.route_health --base <url> --key-file <file>`, the same
  request as the agent's probe). To change the route, stop the job's agents (`docker stop -t 700 ...`), then start
  again with the new route; an agent that exited 3 (route-down pause) is restarted the same way.
- The entry point passes `--host-file-guard`, `--profiles`, the submission config
  `configs/robocoliseum-submission-s2.json`, `--api-key-file /job/model.key` and `--state-dir /ids`. Further agent
  flags go after the image name: `... auriga-rc-hosted:<tag> agent --downlink-mbps 20`.
- Parallelism is one container per agent, and each container serves one session at a time. Give each container its
  own state-file copy, `/runs`, `/ids`, slot and port range (`[port, port+20)` on the host network). `PARALLELISM`
  is the job's limit on containers, and no container checks the others. Do not run two containers on one `/job`
  directory: the second one finds the files at mode 0. IK is CPU only (`ik_solver`), so no `--gpus` is needed.
- Logs: `docker logs -f auriga-hosted-job123-$i` (tunnel states, sessions); `$J/runs/auriga_$i/agent.json` (phase,
  exit code, guard record, source revision); each session directory holds `hosted-session.json` (routing, launch
  with `submission_guard.host_guard`, counts, events, process exit). After an episode the agent sets its files
  (`policy/`, `policy-process.log`, ...) to mode 0, and `chmod -R u+rwX` opens them after the job.
- Model route: the agent probes `gpt-6.2-astra`/`high` on the configured route every 300 s. While the route is down
  (`MODEL_ROUTE_DOWN` in the log, `route_health` in `agent.json`) it starts no episode, and after 15 min down it
  exits with code 3 (`PAUSED_ROUTE_DOWN`) so the job pauses: the platform keeps cases queued while no agent is
  connected, and the case in flight loses one retry. Restart the container once the route answers;
  `agent --no-pause-on-route-down` keeps it connected instead. A model call the running episode completed in the
  last 10 min keeps the route up and the agent connected whatever the probe says. `MODEL_SILENT` warns that most
  answers of the running episode were keepalive holds. Probe flags (after `agent`): `--route-probe-interval-s`,
  `--route-probe-down-interval-s`, `--route-probe-failures`, `--route-down-pause-s`, `--route-episode-ok-window-s`.
- Stop: the agent exits by itself after `drain`, with code 0. To stop early, run `docker stop -t 700
  auriga-hosted-job123-$i`. SIGTERM finalizes the open session within the agent's shutdown wait (at most 635 s
  with the defaults, 655 s with `--replay-export`) and restores the `/job` and `/replay` modes. After a SIGKILL,
  run `chmod 600 $J/job/*` (the next agent reopens a `/replay` directory left at mode 0 itself; `chmod 700
  $J/replay` does the same by hand). A restart within 30 s with the same `/ids` reattaches to the session. Never
  restart after `drain`.
- Results come from the platform (`challenge-poll-result`). Nothing here reads them, and the platform reports no
  per-episode score; see "Online replay" for local scores of the live episodes.

## Online replay

`agent --replay-export unix:///replay/collector.sock` (default off; `start_job.sh` sets it) posts one package per
finished episode to a host collector (`python -m auriga.apps.robocoliseum_hosted.replay collect --out
~/hosted/replay/<JOB> --socket agent-<i>=<dir>/collector.sock ...`). A package (`<utc>-agent-<i>-s<session>-e<episode>
-<session id>.json.zst`, plus `index.jsonl`) holds the routing (request `task_name`, the resolved Auriga `run.task`
preset, embodiment, runtime), the model and its route, what the requests say about the episode (`task_name`,
`episode_idx`, `prompt`, robot), per frame the request state without images (joint, end-effector, chassis states;
camera sizes; calibration of the first frame), the exact reply bytes and their kind (episode answer, keepalive,
relay hold, terminal, resend) with timing, and the outcome the agent knows (final state, end reason, process exit,
launch error, model-call counters, a credential-filtered log tail). `--replay-thumbnails first|all` adds 160 px JPEG
thumbnails of the colour cameras.

Why a unix socket: the host guard refuses a launch while an earlier episode's data is readable in the container, and
the actor runs unsandboxed with the container user's rights. The package is built in the agent's memory (a
non-dumpable process) and never written in the container. Only the socket directory is mounted (`-v
<agent>/replay:/replay`, holding nothing but the socket; the agent refuses a directory with anything else), the
agent seals it (mode 0) like `/job`, and opens it only to connect, under a lock that every episode launch takes as
well and only while no episode process of the agent is alive (after the episode is retired, before it is sealed and
before the next one starts). The socket directory is also a host guard path, so each launch's guard record shows
it unreachable, and the guard scan runs under the same lock. The collector only accepts `POST /v1/episodes`; every
other method answers 405, and the packages live in a host directory (mode 0700) mounted in no container. A loopback
TCP collector would be reachable by any actor on the host network, so it is only for tests.

An export stays off the next episode's start: the package is built in memory and the episode's log tail and model
counters are read, then the episode's files are sealed, then the retiring thread connects (5 s at most). The upload
runs in its own thread, which no launch waits for, and `--replay-timeout-s` (default 20 s) bounds it as a whole: a
watchdog closes the socket at that deadline whatever the collector does. The outcome (`stored`, `failed` with
`deadline`, `skipped`; `sending` while it runs) is recorded as `replay_export` in the episode entry of
`hosted-session.json` and changes nothing else.

The packages are replayed by an operator-side replayer that is not part of this repository. It runs the official
`geniesim benchmark run <preset> --benchmark.instance_ids=<i> --benchmark.num_episode=1
--benchmark.pause_physics_during_inference=<true|false>` (Genie v37) against a CoRobot server that answers the n-th
request with the n-th recorded reply, compares the local and recorded robot state per frame and writes the local
`evaluate_ret` score with the divergence summary, each simulator run bounded by a timeout. The requests carry no
instance id (`episode_idx` is the simulator's running counter, 0 for one case; no scene or object pose is sent), so
the replayer narrows the candidate instances by the recorded prompt (`llm_task/<sub_task_name of the
preset>/<i>/instructions.json`), then picks by first-frame thumbnail distance (when exported), by the first-frame
robot state when exactly one candidate is within the tolerance (smaller differences are settling noise), or else by
replaying a bounded number of candidates in full and taking the smallest mean joint divergence.

A local score is only as good as the replay. The replay record therefore carries a trust block: the instance
confidence (given, unique by prompt, by thumbnail, by initial state, unique by full divergence, or ambiguous when the
full replays do not single out one instance or the prompt is not in the local v37 inventory), the `pause_physics`
value assumed (the platform's own setting is not in the package; native runtimes take no pause flag), the recorded
answer times (with physics running during inference these shift the replay), dropped frames (a package over the
recorder's 96 MB bound is refused, since its replies would be misaligned) and a reliability flag (true only when the
instance is determined, the simulator scored the run and the mean joint divergence stays within the tolerance). A
wrong instance changes the score, and a rule that picks any smallest first-frame difference can choose the wrong
one, so `--replay-thumbnails first` (the `start_job.sh` default) matters.

## Checks of the image

- `check` (`--network none`): every served robot renders with `file_access: host_guard`, no waivers, guard passed,
  0 findings. As a control, a `problems.json` planted under `/opt`, `/usr/local`, `/var/tmp` and `/dev/shm` is
  refused with 4 findings.
- In-container tests (`--network none`, the checkout mounted read-only, `AURIGA_GENIE36_ROOT` = Genie v3.7):
  `test_robocoliseum_hosted_e2e`, `test_robocoliseum_submission_host_guard`, `test_robocoliseum_hosted_mode` and
  `test_robocoliseum_hosted_protocol`. Two of them need git, which the image lacks
  (`test_the_source_revision_is_recorded`, the export test); both pass on a host checkout.
- Mock-gateway sessions (with the real model and with `--replay-export`): warmup and ready, session_open, every
  frame forwarded to the episode and answered, `episode_done`, session_close, drain, then the agent `DRAINED` with
  exit 0 and the job files restored to 0600 (and `/replay` to 0700); the launch's host guard passed while the sealed
  socket directory was a guard path. Every answer stayed under the 120 s limit: a slow first answer (episode cold
  start plus the first model turn) is answered with the configured keepalive hold rather than missing the limit.

## Remaining risks

- The frames of the mock sessions were synthetic and the robot never moved, so task behaviour and real frame sizes
  and download times are not covered by them. The relay's own hold goes out at most 93 s after a frame arrived, so
  a 6.5 MB frame needs about 2.2 Mbit/s downstream. Otherwise pass `--downlink-mbps`.
- `--network host` shares the host's network namespace: the actor (unsandboxed, the shell runs as this uid inside the
  container) can reach every loopback service of the host and the internet. The file boundary is real, the network
  boundary is not. A bridge network that only allows the relay and the tunnel would close it.
- The host guard does not walk `/usr` (outside `/usr/local`), `/etc` or `/var`. In the image these are the Debian base
  only, and the build adds nothing there except the entry point under `/usr/local/bin`.
- `third_party/roboprobe` (exported unchanged, because every episode's model proxy imports it) holds RoboDojo task
  recipes (`recipes/*.md`, e.g. `stack_bowls`, `match_and_pick_from_conveyor`). They are RoboDojo text, not Genie
  checker content, but they are task-keyed and readable to the actor.
- The native root is cut from the Genie v3.7 checkout given to `prepare_context.sh`, and the hosted task inventory
  may differ. An unmatched task name falls back to `<prefix><task_name>` (hosted mode doc).
- The official scripts are the copy given to `prepare_context.sh --official` (sha256 in `official-scripts.sha256` of
  the build context). Rebuild when the platform updates them.
