# RoboColiseum hosted mode

Hosted mode serves a robocoliseum.ai job with Auriga: the platform's simulator sends CoRobot requests through
the job tunnel, and each case runs as a fresh Auriga episode on this host. Code: `auriga/apps/robocoliseum_hosted/`;
launcher: `scripts/robocoliseum_hosted.sh`; tests: `tests/test_robocoliseum_hosted_mode.py`,
`tests/test_robocoliseum_hosted_e2e.py` (including a compliant session behind the host guard and with the waiver,
on a temporary host layout), `tests/test_robocoliseum_submission_host_guard.py`.

Nothing here is used by the local runner (`auriga.apps.robocoliseum`) or by existing experiment configs. The only
change outside the new package is `robocoliseum.hosted_keepalive_control` (default `false`, see below), which hosted
mode turns on in the configs it renders. With it off, the CoRobot server ignores text frames, as before.

## Protocol facts it relies on

From the official Genie Sim skills (`skills/robocoliseum`: `challenge-run-agent/SKILL.md` appendix,
`challenge-route-inference/references/protocol.md`, `scripts/tunnel_client.py`), checked against the scripts:

- Dial `GET <TUNNEL_ENDPOINT>?job=<JOB_UUID>&agent=<agent_id>` with `Authorization: Bearer <JOB_TOKEN>`. Control
  frames are JSON text frames: `warmup` -> `ready`, `queued`, `session_open`, `session_close`, `drain`. Unknown types
  are ignored. Data frames are binary: `uint32 BE sidLen | session_id | payload`, and the reply carries the same
  session id. The warmup round trip has an empty payload.
- One session per tunnel at a time. Parallelism is the number of agent processes, each with its own `agent_id`.
- Liveness: the gateway pings every 20 s with a 45 s read deadline. The client sends an unsolicited pong every 15 s
  and never pings. After an unclean close, a redial with the same `(job, agent_id)` within 30 s restores the session.
  Frames sent while the client is down are dropped, and the simulator resends after its own timeout. After 30 s the
  case loses one of its 3 retries. Never redial after `drain`.
- The simulator waits at most 120 s per answer, and that includes downloading the frame (about 6.5 MB with depth).
  Native MuJoCo Rubik waits 60 s (`embodiments/wuji.REPLY_TIMEOUT_S`).
- A reply with a non-empty top-level `error`, or a text reply, is an inference error. On a handler exception the
  official client sends nothing, and the frame waits for the simulator's timeout.

## Process layout

`scripts/robocoliseum_hosted.sh` starts K agent processes, `python -m auriga.apps.robocoliseum_hosted agent`. K is
the number of GPUs times `--agents-per-gpu` and must not exceed `PARALLELISM`. Each agent has:

- **Transport.** The official `tunnel_client.TunnelClient` handles framing, warmup/ready, pong, reconnect and the
  401/403/404 refusal. The official `agent_identity.load_or_create_agent_id` persists the agent id per job and slot,
  so a relaunch keeps the id. Both are imported from `--official-scripts`, not copied, and their sha256 is recorded
  in `<runs>/<slot>/agent.json`.
- **Episodes.** The frame handler is `session.HostedBackend`. Each session starts its own episode process: the normal
  `python -m auriga.apps.gateway --config <session>/policy-config.json`, on the agent's GPU and on a free loopback port
  in `[port, port+20)`. The relay talks to it over one loopback WebSocket per session.

`route_inference.py worker` with a factory adapter is not used by the launcher. Its `Relay` holds one lock for a
whole frame and takes the same lock in `on_session_close`, which the tunnel client runs on its event loop, so a
`session_close` during a long answer would block the loop and its pong. The adapter
(`route_adapter:create_handler`, with `"validator": "bytes"`) still works for operators who use that manager.

Exit codes are those of `tunnel.sh`: 0 drain, 1 failure, 2 dial refused, 130 interrupted, plus 3 for a pause on a
model route that stays down (`--pause-on-route-down`, [Model route health](#model-route-health)). SIGTERM finalizes the open
session before exiting. At exit the agent waits for every finalizer up to `Settings.shutdown_wait_s()` (an in-flight
frame, a launch still waiting or starting, and two bounded stops; 635 s with the defaults, plus `--replay-timeout-s`
for the last replay upload with `--replay-export`), then SIGKILLs the process
group of any episode still alive (`HostedBackend.kill_remaining`, the episodes' own process groups, recorded as
`killed_episode_groups` in `agent.json`): episodes run in their own sessions and would otherwise outlive the agent.

`python -m auriga.apps.robocoliseum_hosted agent` refuses a state file that is not a regular file of mode 0600 (no
group or other bits), and a websockets other than 15.x (`pip install 'auriga[hosted]'`); the launcher checks the mode
too.

## Session lifecycle

- A frame with a new session id starts a session with its own directory, `<runs>/<slot>/<seq>-<utc>-<session>/`.
  It holds `policy/` (the Auriga run), `memory/` (grasp memory), `private/model-provider` (with an environment model
  route), `policy-config.json`, `policy-process.log` and `hosted-session.json`, the relay record. The relay record
  holds routing, task resolution, launch, counts, events and process exit. None of it is model input.
- The first request routes the robot (below), and the episode process starts in the background. Frames that arrive
  before it listens get the relay's hold and are not forwarded, so the episode's first request is a real one.
- `session_close`, or a frame with a newer session id, finalizes the session in a background thread. That thread
  closes the loopback socket, waits `--exit-grace-s` (default 60 s) for the process to exit, then sends SIGTERM and
  later SIGKILL to its process group. The hook never blocks the tunnel loop. A closed session id never starts
  another episode. Nothing is carried from one session to the next.
- A session normally carries one episode. Protocol section 6 keeps `episode_idx`, `episode_start`, `episode_done`
  and the session lifecycle distinct, so a later episode in the same session is served too. A request that is not
  an `episode_done` notice starts the next episode when the running one already ended (`episode_done` was
  forwarded), when its `(task_name, episode_idx)` differs from the running episode's (the key the episode's Bridge
  enforces), or when it carries `episode_start: true` after the running episode already got a request. The
  running episode process is stopped as at session close, and the next one gets `<session>/episode-<NNN>/`
  (episode 1 stays at the session directory). `hosted-session.json` lists every episode under `episodes`
  (key, task resolution, launch, process exit); the top-level `launch`, `task_resolution` and `process` are the
  latest episode's.
- One episode process per agent at a time: a new episode (of this or the next session) waits up to
  `--previous-exit-wait-s` (default 120 s) for the previous episode process group to exit before it starts. Frames
  meanwhile get startup holds; `launch.previous_still_running` records a timeout.
- A byte-identical repeat of the previous request means the simulator is resending after a lost answer. It gets the
  same answer again and is not forwarded, so the episode's acknowledgement ledger stays exact.
- A failed launch (render, host guard, process start) stops whatever it started and seals its own episode files at
  once (`episodes[].sealed`), before the next frame can start the session's next episode. Sealing is idempotent:
  an episode is sealed once, by its failed launch, its retirement or the session's finalization. Before this, one
  failed launch left its files readable and the host guard refused every later launch of the agent.

### Hold-only policy (Newton `wok_flip`)

A profile may set `hosted_hold_only: true` (beside its `robocoliseum` object, never merged into the Auriga config;
`episode.hold_only_profiles`). The shipped profiles set it only for `g2_crsb_wuji_newton`, whose only task is
`g2crsbwuji_dexmanip_wok_flip`, with `hosted_hold_rows: 75` and `hosted_hold_tasks: ["wok_flip"]`. A session routed
to such a robot whose first request names one of `hosted_hold_tasks` (when set; otherwise every session of the robot)
launches no episode process and calls no model: every frame is answered at once with the hold above (arm joints and
effector joints, no waist/head/wheels) repeated over `hosted_hold_rows` rows (int, 1..600, default 100; one row is one
control step). Another task routed to that robot (e.g. an Isaac Wuji session without depth on its first frame) gets
the event `hold_only_task_mismatch` and is served as usual.

The hold is pinned to the joints measured on the episode's first usable frame (the reset pose) and repeated
unchanged for the whole episode. Re-taking it from every request would sag: a joint target set to the measured
joints settles below it under gravity by the controller's steady-state error, and each re-anchor moves the target
down by that error again (six or eight times per episode). It is re-taken only when the measured arms moved more than
`HOLD_REANCHOR_RAD` (0.25 rad) from it (`hold_only_reanchors`, event `hold_only_reanchor`: a reset the episode key did
not show). A later frame without a usable joint state gets the pinned hold (`hold_only_pinned_unusable`); only a first
frame without one falls back to the relay's hold (on Newton: `{episode_done: true}`, which would again end that
layout at zero steps; the native Newton client always sends finite joints, so this path is not expected). A stale
frame (`--stale-frame-hold`) of a hold-only session gets the same pinned hold, not the relay's one-row hold.

The session record shows `route.hold_only` (`rows`, `reason`, `tasks`), the event `hold_only_policy`, the counts
`hold_only_replies`, `hold_only_reanchors`, `hold_only_pinned_unusable`, reply kind `hold_only`, and one `episodes`
entry per episode (`policy: "hold_only"`, no launch, no process); episode boundaries follow the section 6 rules above
and each episode still leaves its replay package.
`agent.json` lists the hold-only robots (`hold_only`). An invalid value refuses the agent at start (`ConfigError`).

Why (Genie v37 `geniesim_benchmark/newton/{runner,shared_layouts,progress}.py`, engine `wok_evaluation_ros.py`):

- One case runs its 10 layouts as one shared Newton batch (`shared_layouts.run_shared_batch`), one engine, a reset
  per layout. Before every action and after every step the runner waits for the engine's task progress and ends the
  episode at once when it reports `failed` (`runner.run_episode`, also at the loop head before any request).
- The progress producer latches any scoring error as `failed` (`failure_reason: evaluation_error`) and keeps it after
  every reset ("A reset must expose that same sticky observer error in the new epoch"). The evaluator's own drop
  failure (`wok_below_table`) resets with the epoch; the latch does not.
- A failed hosted wok job showed the pattern: episode 0 ran for minutes and stopped about 3 s after our last 75-row
  chunk while the robot held the wok; layouts 1..9 then each started and stopped within 0.01 s with only the
  initial frame and no policy request. The observer video samples the simulation clock only while physics steps, so
  a layout with zero steps has no frame of its reset epoch, and `_finalize_videos` raises
  `layout 1 has no recorded observer frames`: the attempt fails; every retry failed the same way and the case
  exhausted its retries (the job failed). The consumer side (`progress.RosTaskProgress`) has a second latch: a score
  that drops within one epoch or a changed engine session raises `Wuji task progress transport failed` for the rest
  of the batch (seen locally).
- Both latches need the wok moved (lifted, then dropped or scored inconsistently). A robot held at its measured
  joints never touches it: the score stays 0, no failure, each episode steps to `max_steps` 600 with observer frames
  recorded, and the case completes with 0 points instead of failing the job.
- Unconfirmed: the stdout log shows no `[wok-evaluation] terminal observer error` line or `failure_reason`, so the
  exception behind the latch is inferred from timing (it followed the robot moving the wok). An error independent
  of the robot's motion (food-particle NaN, an epoch read race, a contact sampler fault) would latch even with a held
  robot. The engine's own log of that job (`shared/engine.log`, `events.jsonl`) would settle it.

- Local wok failures (unscored, no model call, `Wuji task progress transport failed`) are the consumer latch above
  with the inner error `task progress changed engine session` (each case's `native-process.log`). They occur when
  wok cases start within seconds of each other on separate lanes; the same cases run all 600 steps with task progress
  once they run one after another, also under another policy on the same v37 tree. So the local failure is
  concurrent Newton engines reading each other's progress (inferred from timing; same-host DDS traffic is the likely
  path), not an Auriga adapter fault: local wok cases must run one at a time (or with isolated ROS domains). The
  online hold-only decision is unchanged: whether a scripted or limited wok motion can score without tripping the
  producer's sticky `evaluation_error` latch online cannot be shown offline, and the engine log that would show the
  latch's cause is not available.

It is the policy choosing not to act on this task; it reads only the request's own joint state. Online cost per held
episode: 600 rows / 75 = 8 requests, answered in milliseconds (75-row chunks have already run through the tunnel,
about 95 s between frames at most); the rest is the simulator's own stepping, at most about 1.3 s per row online,
so up to about 13 min per layout and about 2 h per 10-layout case.

## Dex levers (default off)

Five agent flags, all off by default; with none of them, every rendered config and every reply is unchanged. The
three round-1 flags at the end of this section change only the Wuji robots (`embodiment_profile` `g2_crsb_wuji`).

`--mujoco-timeout-s-per-row S` (0.5..10, e.g. 2.5): `robocoliseum.timeout_s_per_row` of the MuJoCo Rubik episodes
(the profile sets 1.0 s with `default_timeout_policy: rows`; a chunk's default timeout is rows x S, clamped to
60..300 s). In the replay packages of hosted Rubik episodes, each episode ended right after the one chunk that ran
slower than 1.0 s per row online: its timeout expired before the rows finished, and the episode then ended. Those
chunks ran at up to about 2.2 s per row, while earlier chunks stayed near or below 1 s per row, so 2.5 s covers
them, still under the 300 s cap. The value
also appears in the robot_action timeout description ("2.5 s per planned native row"). Locally MuJoCo runs about
0.6 s per row, so the flag only affects online runs. The agent records it in `agent.json`, and each launch records it
under `dex_levers`.

`--newton-first-stage`: the Newton robot (`g2_crsb_wuji_newton`, `wok_flip`) runs the first-stage policy and no longer
uses its profile's hold-only policy (`agent.json` `first_stage`, the session record `route.first_stage`, episode
`policy: "first_stage"`):

- The episode launches as usual, with `robocoliseum.first_segment_only` (`robot/backends/robocoliseum/first_segment.py`;
  needs `forward_segments`). After the public step descriptions, the task text asks the model to do step 1 only,
  to confirm a grasp by raising the held object slightly and holding it steady, then to keep the robot still and end
  its work, and to move a holding arm slowly.
- The relay passes every chunk through `replies.limit_carry_speed`. A side whose hand reads closed (mean absolute
  joint value above 0.3 rad, measured in the request or commanded in a row of the chunk) has its arm rows rebuilt from
  the measured joints, with at most `CARRY_MAX_STEP_RAD` = 0.02 rad per joint and row. A hand measured closed
  that the chunk opens releases its object: that arm keeps its position from the opening row to the end of the
  chunk, so nothing is let go while the arm moves. The row count stays the same.
  Counted in `first_stage_limited_replies` and `first_stage_limited_rows`, with reply kind `episode:carry_limited`.
- When the episode ends its own work (its terminal `{episode_done: true}`), the relay does not forward that end. It
  answers that frame and every later frame of the layout with a pinned hold of the last commanded rows (arms and
  hands, 75 rows; state `first_stage_hold`, event `first_stage_hold`, count `first_stage_holds`). The next layout
  launches its own episode.

Why (Genie v37 `engine/newton/wok_evaluation.py`, `wok_evaluation_ros.py`; the platform log and the replay package of
the failed hosted wok job above):

- Scoring is 2 milestones. `stable_lift` requires the rim at least `lift_height_m` above its initial height, hand
  contact, no support contact, and `stable_hold_s` of continuous hold. `food_toss` comes after it. Once earned,
  `_lifted` stays set until the next reset epoch, so holding still afterwards keeps the point.
- Only two things fail an episode. `wok_below_table` resets with the epoch. `evaluation_error` is any exception in
  sampling or scoring, for example non-finite body or particle state (`_array`), time going backwards, or a food
  topology change. The producer latches it (`_latch_error`) and re-publishes it in every later epoch, so the
  runner then ends each later layout at its first frame. The platform log shows exactly that: layout 0 ran,
  and layouts 1..9 each stopped after 0.01 s, ending with `layout 1 has no recorded observer frames`.
- That job's wok episode, read from its replay package (10 frames):
  - Frames 0-2 moved the arm with the hand open.
  - Frame 3 closed the right hand on the handle (measured 0.705).
  - Frame 4 carried the wok at up to 0.075 rad/row.
  - Frame 6 sent 170 rows that swung right joint 1 by about 1.4 rad, at 0.039 rad/row, while opening the hand
    (0.74 to 0.002): a throw.
  - The episode then held still for 3 frames. It stopped about 3 s into the last hold, which fits a scoring error
    caused by the thrown wok and its food. The engine log is not available, so this is inferred.

  Step 1 only, a slow carry and a still hold afterwards keep the policy out of the throw-and-release pattern. They
  still allow the lift milestone, which hold-only can never earn.
- The limiter alone does not stop a throw. Offline, on that episode's frames, it slows the carry chunk (48 of 63 rows)
  and the throw chunk (all 170 rows) to 0.02 rad/row. The throw still travels 1.30 of its 1.40 rad, because the
  hand opens only near the end of the chunk. The step-1-only text is the guard against starting the throw at all;
  the limiter halves its speed and freezes the arm from the opening row.
- Unverified online: the policy has not run on a simulator here. Local wok episodes must run one at a time
  (concurrent Newton engines, iteration 2 note above).

Round-1 dex flags (from an analysis of hosted dexmanip episodes).
Each launch records them under `dex_levers`, and `agent.json` lists the flags that are on:

- `--wuji-hand-preset pinch`: `robocoliseum.hand_synergy_preset` of the Wuji robots (the profiles keep `power`). The
  robot note then gives the pinch contact point, the midpoint of the thumb and index pads at flange
  [0.01, +-0.085, 0.145] m from URDF forward kinematics, instead of the power-grasp point
  (`embodiments/wuji.GRASP_POINT_SENTENCES`). Why: grasp slips were the most common dex failure online.
- `--dex-guidance`: one generic paragraph (`robot/backends/robocoliseum/dex_guidance.py`). The Isaac, MuJoCo and Newton
  Wuji robots get the handling preferences (`s2_handling_guidance` v1). The libuipc robot gets the cloth preferences
  (`s2_cloth_guidance` v1).
- `--dex-persist`: `features.persist_until_terminal` v1 (F3) on the Wuji robots only. It needs
  `features.bounded_continuation` in the base config.

## Model route health

The agent probes the episodes' own model route (`route_health.py`, on with `--endpoint-env`/`--api-key-env`): one
streamed `POST <base>/responses` with the model and effort of the episode config (`model.name`/`model.effort` of
`--config`, e.g. `gpt-6.2-astra` / `high`) and a fixed ping prompt, closed at the first output event. It connects
directly, like the episodes' model proxy (no `HTTP(S)_PROXY`). Every `--route-probe-interval-s` (300 s) while the
route is up and no probe has failed; every `--route-probe-down-interval-s` (60 s) after a failed probe (so an outage
is confirmed about 60 s after the first failure, not 300 s) and while the route is down; and when the running
episode reports model transport trouble (`runtime/model_requests` of its run store: a retry, a scheduled transport
recovery, a blocked transport, a failed call) or the relay logs `MODEL_SILENT`, but never more often than every
`--route-probe-down-interval-s`: a report waits for that and then rides on one probe. HTTP 5xx, 401/403/404/408, a
transport error, a timeout or a `response.failed` event fail a probe; 429 (the shared key is rate limited; the
episodes retry it themselves) and 400/422 (the endpoint refused the probe's request shape) are inconclusive and
change nothing.

- The route is down after `--route-probe-failures` (2) consecutive failures, or after one failure that follows an
  episode report. The agent logs `MODEL_ROUTE_DOWN` and launches no new episode: a new session (or the next episode
  of a session) is routed, then its frames get the relay's startup hold (`counts.route_down_holds`, events
  `route_down_wait`/`route_up_launch`) until a probe succeeds (`MODEL_ROUTE_UP`), and the episode then launches
  with the request of that moment. A running episode is left to its own transport recovery.
- The running episode's own model calls overrule the probe: the monitor reads its `runtime/model_requests` every
  tick, and a completed call (a higher `completed_calls`, or a new `model_call_completed`/first-byte/terminal event)
  within `--route-episode-ok-window-s` (600 s) keeps the breaker closed (failed probes are recorded with
  `episode_ok_s_ago`) and no pause is due; one reported while the route is down closes the breaker
  (`MODEL_ROUTE_UP`, transition `by: episode`). A probe false negative cannot disconnect an episode that is talking
  to its model.
- When the route goes down during a session, the next episode's route-wait holds carry the measured effector
  values of the request, never the previous episode's last effector rows (the simulator has reset the robot).
- `--pause-on-route-down` (default on; `--no-pause-on-route-down`): once the route has been down for
  `--route-down-pause-s` (900 s, the episodes' transport-recovery cap, so a running episode's own recovery runs out
  first), the agent disconnects on purpose and exits with code 3 (`agent.json` phase
  `PAUSED_ROUTE_DOWN`). With no agent connected the platform keeps the job's cases queued instead of dispatching
  them; a disconnect costs the case in flight one of its 3 retries (a redial within 30 s would not). Restart the
  agent (same `--state-dir`/`/ids`, so the same agent id) when the route answers again.
- `agent.json` holds `route_health`: model, effort, policy, the up/down transitions and the last 60 probes (status,
  error class, first event type, seconds; never the key, URL or response text). It is rewritten after each probe.
- `MODEL_SILENT`: a warning when more than half of a running episode's last 20 answers were keepalive holds (the
  model did not answer within the budget); `counts.model_silent_warnings`, event `model_silent`. It re-arms once the
  episode answers again.
- Why: during a relay outage that answered HTTP 503 for the episode model only, episodes spent about an hour in
  transport recovery and exited 1, later ones answered nearly every frame with the 85 s keepalive hold, and the
  cases dispatched meanwhile were lost.

### In-episode route failover (`--failover-route`, default off)

The breaker above only decides whether new episodes start; a running episode used to keep resending to its route
(transport recovery) while its frames got keepalive holds: an outage of the primary route lost the episodes of that
period (most answered `hosted_policy_unavailable` from the start, some were lost mid-episode), and a primary
answering HTTP 429 left every frame on keepalive holds while the breaker treated 429 as inconclusive.

- `--failover-route LABEL:ENDPOINT_ENV:API_KEY_ENV[:KEY_FILE]` (repeatable, in order) renders
  `model.route_failover` into every episode (`routes`, `primary` = `--model-route`, `failures` =
  `--route-failover-failures` 2, `primary_probe_interval_s` = `--route-failover-probe-s` 600). The episode's model
  proxy (`cortex/session/model_proxy.RouteFailover`) counts failed attempts against the route each attempt was sent
  to (HTTP 5xx, 401/403/404/408/429, connect or stream failures); an attempt sent before a switch that fails after it
  is resent on the current route at once and counts nothing. After `failures` consecutive ones, or at once for a
  failure no same-route retry follows (an incomplete stream), the route is marked down and the same body goes to the
  next route in order that is not down, inside the same logical call. When every other route is down the episode
  stays where it is (same-route retries and transport recovery as without failover; one
  `model_route_switch_skipped` event), so it never returns to a route it found down. A same-route retry waits at most
  `retry_delay_cap_s` (5 s), so a long `Retry-After` cannot hold the switch. Each down route is probed every
  `primary_probe_interval_s` with the route-health ping; a served probe (or a served attempt) clears it, a served
  probe of the episodes' own route switches back, one of another route switches only while the current route is
  down. Every switch is a `model_route_switched` event and every probe a `model_route_probe` event in the episode
  ledger (route names, reason, HTTP status; never a key, header or URL). Every model event of a call carries the
  `route` of its latest attempt, and `runtime/model_requests` carries `route_failover` (current route, switches, the
  latest switch, down routes, completed attempts per route).
- The breaker tracks the episodes' own route only: the agent reports an episode success to it only when that route
  served the call (`route_failover.served`) and an episode's transport trouble only when it happened on that route,
  so calls served by an alternate never report the own route up. The agent logs `MODEL_ROUTE_SWITCHED` with the
  number of switches since its last read (from `route_failover.switches`), not only the latest event.
- `KEY_FILE` is read like `--api-key-file` (mode 0600, sealed with `--host-file-guard`) into `API_KEY_ENV`; the
  episode reads the variables through `core/credential_environment`. A missing variable refuses the episode start.
- While the breaker has the episodes' own route down, the agent probes every alternate itself (at most every
  `--route-probe-down-interval-s`; `MODEL_ALTERNATE_UP`/`MODEL_ALTERNATE_DOWN` lines). A new episode then starts on
  the first alternate whose latest probe was served (`start_route`, recorded in the launch record; the routes before
  it begin as down in the episode). With no such alternate, launches wait on holds and `--pause-on-route-down` pauses
  the agent exactly as without failover. One `hosted_policy_unavailable` answer of an episode makes the breaker probe
  the own route now (a failed probe opens it at once, so the next episode starts on a serving alternate); it does not
  switch blindly, since an unavailable episode can also be a launch fault.
- `--route-probe-429-down N` (default 0): N consecutive HTTP 429 probes count as one failed probe
  (`sustained_rate_limit`); without it 429 stays inconclusive.
- Container: `AURIGA_FAILOVER_ROUTES=micu,primary` (with each route's base URL variable and
  `/job/failover-<route>.key`). [`deploy/robocoliseum-hosted/supervise_job_v2.sh`](../../deploy/robocoliseum-hosted/supervise_job_v2.sh)
  restarts exited agents (passing `FAILOVER_ROUTES`; each alternate's probe is logged, and an alternate is given even when it fails
  now, because the agent gates it as above) and only alerts on running agents (`hosted_policy_unavailable`,
  route-down, silent and failure lines per `ALERT_INTERVAL_S`); it never restarts a running container.
- Tests: `tests/test_model_route_failover.py` (503, sustained 429 with `Retry-After: 60`, dropped stream, probe back,
  start route; no return to a down route with two or three routes, a stale failure after a switch, an alternate
  failing after a start on it never reaching the down primary; breaker attribution by route and the switch count in
  the agent log; launches and the pause gated by the alternates' probes; the hosted relay in front of a fake episode
  whose primary fails mid-episode: no keepalive hold, one switch inside the call).

## Embodiment routing

From the first request (`routing.route`):

| Request | Overlay (`embodiments.EMBODIMENTS`) |
| --- | --- |
| `g2a_sim` + `zhiyuan_gripper_omnipicker`, or legacy `G2_omnipicker*` | `g2_omnipicker` (base config unchanged) |
| `g2a_sim` + `zhiyuan_gripper_ctek90d` | `g2_crsb_90d` |
| the same with `states.chassis_states` | `--wbc-embodiment`: `g2_crsb_90d_wbc_chassis` (base control, default) or `g2_crsb_90d_wbc` (arms only) |
| `a2d_sim` + `zhiyuan_gripper_omnipicker` | `g1_omnipicker` |
| `arx_sim` + `arx_gripper` / `agilex_sim` + `agilex_gripper` | `arx` / `agilex` |
| `g2a_sim` + `wuji` | `action_contract` -> `g2_crsb_wuji_mujoco`; `task_progress` -> `_libuipc`; depth or calibration -> `g2_crsb_wuji` (Isaac); none of these -> `_newton` (with or without `end_pose`) |

The wbc default was once arms only: those sessions told the model that base motion is unavailable and that stages
needing the base cannot pass, so the model never called `robot_base_move` and ended the episodes once the targets
were out of reach. The default is now `g2_crsb_90d_wbc_chassis`, the profile every local wbc run uses
(`RecordedWbcRequestTests` replays a recorded hosted wbc request through `HostedBackend`).

The overlays are the Season II local-run entries (the `embodiments.d/*.json` entries of the operator-side RC2
launcher, not part of this repository) and are applied the way that launcher (`rc2_smoke.py`) applies them:

1. Start from the base config's `robocoliseum` section.
2. Fill the G2 deployment defaults (`control_binding`, `ik_solver_config`, `ik_sdk` under `--native-root`) where
   the base config sets none.
3. Apply the overlay, with `{dev}`, `{pkg}` and `{sdk}` filled in.
4. Re-apply the base keys listed in `keep_overrides`.

A robot that matches no row, or that is excluded by `--embodiment`, is refused. No episode starts, and every request
gets its runtime's terminal reply (`refused_replies`): the agent2act termination for main Isaac (an unknown robot is
main Isaac, since every native runtime is `g2a_sim` + `wuji`), `{episode_done: true}` for Newton and Rubik, and a
hold for libuipc, which requires actions. Before dialing, the agent renders every served robot's config (`check`)
and refuses to start if one is invalid. The `route_inference` probe (session `__route_probe__`) raises for a robot
this agent does not serve or a config that does not render, so the manager's warmup fails instead of passing.

The task name: the request's `task_name` is the preset's `benchmark.sub_task_name` (or the native runtime's
`task_name`). `routing.TaskIndex` maps it to the preset file name from `<native-root>/.../config/*.yaml`, restricted
to the routed robot's prefixes. That name becomes `run.task`, which selects the per-family and per-task notes. When
several presets match, the one with the fewest name segments is taken if it is unique (`ambiguous_base`): Season I
`g2op_if_<name>` among its `g2op_robust_<perturbation>_<name>` variants, which the request does not tell apart and
which share the instruction family. If no preset matches, or several match without a unique base, the name becomes
`<prefix><task_name>`. Prefix-scoped notes still apply under it, and per-task notes do not. The session record lists
the candidates. `--task-map` can name the mapping explicitly. `run.seed` and `run.layout_id` keep the base config's values,
because the platform does not send the instance.

## Rendered configuration

`episode.render_config` makes the same overrides as `runner.policy_command` makes for a local case:

- `run.benchmark=true`, no `max_actions` or `wall_budget_s`, fresh `run_dir`.
- `features.grasp_memory_dir` set to a fresh per-session directory.
- `backend.environment=robocoliseum` and `backend.root=--native-root`.
- A loopback `robocoliseum.port`.
- With `--endpoint-env`/`--api-key-env`, the environment model provider from the runner. The key is read from the
  environment at request time and is never written. `JOB_TOKEN` and `CHALLENGE_TOKEN` are removed from the episode
  process environment.

In addition:

- `robocoliseum.hosted_keepalive_control=true`.
- `robocoliseum.keepalive_hold_s` = min(the configured value if > 0, `--answer-budget-s`, reply limit − the
  runtime's download reserve). The defaults give 85 s, and 45 s for Rubik (the local overlay's value). This value
  is model-visible when `keepalive_notice` is on.
- `model.transport_recovery.max_episode_delay_s` is capped at `--transport-recovery-max-episode-delay-s` (900 s;
  `-1` keeps the base value, 3600 s in the submission config). Tradeoff: a hosted episode that waits for its model
  still gets frames, each answered by a keepalive hold that spends the case's steps, so an hour of recovery mostly
  ends at 0 anyway; 900 s still rides out a short outage (60 + 120 + 240 + 480 s of cooldowns), and a longer one is
  the breaker's job. A lower cap ends an episode that might have recovered late.
- `stage_budget='official_step_limits'` is refused, with or without preset `stage_step_limits`. The local runner
  reads those limits per case from the instance's problem file and refuses a template preset
  (`stage_step_limits_preset_in_template`); a hosted session has no case, and a preset would be shown to the model
  as every task's official limits.

**Profiles** (`--profiles`, `Settings.profiles`): with the submission config, pass
`configs/robocoliseum-submission-s2-profiles.json`. The robot's profile is merged over the base file's
`robocoliseum` section before the overlay above (its relative deployment paths are dropped; the overlay sets them),
so the base file's keys re-applied by `keep_overrides` are the robot's own: without it the CTEK robots re-apply the
OmniPicker `contact_geometry='registered'` and fail (`contact_geometry_registered_is_omnipicker_only`). A robot
without a profile is refused (`hosted_profile_missing:<name>`). Keys beside `robocoliseum` in a profile
(`hosted_hold_only`, `hosted_hold_rows`, `hosted_hold_tasks`, `hosted_hold_reason`) are hosted-agent settings, never
part of the episode config ([hold-only policy](#hold-only-policy-newton-wok_flip)).

**Submission guard** (`episode.submission_guard`, applied to every rendered episode config and so also by `check`):

- `robocoliseum.submission_compliance` must be `true` (`configs/robocoliseum-submission-s2.json`, `-s1`). With it,
  the config layer rejects the step-budget disclosures, checker-cadence tools, task-keyed evaluator and mechanism
  notes and launcher task notes ([submission compliance](../design/robocoliseum-submission-compliance.md)). The
  overlays above are validated with it, since the guard checks the rendered config.
- The actor's host file access must be closed (`submission_host_guard.file_access_mode`, recorded as
  `file_access`). Unsandboxed, the actor's terminal runs with this host's file access, which includes `backend.root`
  (a full Genie checkout holds task folders and checker source), this Auriga tree and the job state file.
  - Default: `features.sandbox_enabled=true` from the config (a host where bubblewrap, the user-namespace probe and
    Landlock ABI >= 1 work).
  - `--host-file-guard`: renders `features.sandbox_enabled=false` with `robocoliseum.submission_host_guard=true`
    and `submission_host_guard_runs_root=<--runs-root>`. Before every launch (and once for all robots in `check`)
    the agent runs the host guard (`auriga/core/submission_host_guard.py`) against the rendered config, its episode
    tree (`repo_root`) and the episode directory; the episode process runs it again at `Workbench` start, after it
    moved its credential variables out of its environment and made itself non-dumpable
    (`core/credential_environment.py`). It refuses (`submission_host_guard_refused:<count>:<paths>`) while this
    user can reach (read a file, or enter a directory: a mode-0311 directory is itself a finding) anything a policy
    host does not need. In short: `--native-root` and every other Genie checkout or package directory anywhere on
    the host (the walk starts at `/`, skips only system trees such as `/usr` but `/usr/local`, `/proc`, `/etc`, and
    follows hidden directories, symbolic links, `site-packages` and editable-install targets, without a depth
    limit) may hold only `app/robot_cfg`, `utils/IK-SDK` and preset yaml files with nothing but
    `task_name`/`sub_task_name` lines; no asset release, `problems.json`/`pi_env.py`-like file, archive, earlier run
    record (`evaluation.json`, `events.sqlite`, Codex rollouts, runner logs), `.codex`/`.claude` home, credential
    file (`~/.simubotix-challenge.env`, `*.env`, `.ssh`, `.netrc` ...), `--host-guard-path`, persistent grasp memory
    or Auriga tree that is not a verified export may be reachable; in `--runs-root` only this episode's directory,
    `agent.json`, `hosted-session.json` and `agents/`; and no process environment of this user that defines a
    credential-like name may be readable (`/proc/<pid>/environ`; names only are recorded). The episode tree itself
    must be an unmodified `scripts/rc2_submission_tree.py --out` export (`SUBMISSION_TREE.json` lists every file's
    sha256; sources outside the actor snapshot carry no comments or docstrings; the checker-derived modules, which
    a compliant run never imports, are left out). The full rule list is in
    [submission compliance](../design/robocoliseum-submission-compliance.md#without-the-sandbox).

    The agent with `--host-file-guard` makes itself non-dumpable before it reads a credential, closes the job state
    file and the `--api-key-file` (mode 0 while it runs, restored at exit; after a SIGKILL restore them with
    `chmod 600`), and after each episode closes that episode's files in the session directory (mode 0;
    `episodes[].sealed` in the session record) so the next episode's guard passes. One agent per user: the
    launcher refuses `--host-file-guard` with more than one agent, since agents of one user read each other's live
    sessions. The record (`launch.submission_guard.host_guard`, `agent.json`) lists every finding, the directories
    visited and the seconds the scan took. The guard is a launch attestation, not an OS boundary: the actor keeps
    this user's rights (it could change file modes later) and paths created after the scan are not covered.
  - `--allow-unsandboxed-actor`: renders `features.sandbox_enabled=false` with the local-estimation waiver
    `robocoliseum.submission_allow_unsandboxed_actor=true` (with a compliant config), recorded as
    `file_access: unsandboxed_waiver` and in `waived`. A base config that already carries the waiver is refused
    without this flag (`hosted_unsandboxed_waiver_requires_flag`), so the waiver never reaches a hosted job from a
    config file alone. `--host-file-guard` and `--allow-unsandboxed-actor` are exclusive.
- `--allow-noncompliant-config` waives compliance. Both waivers serve `check` and the offline mock-gateway tests
  only: the `agent` action refuses them, `agent.run` refuses them for any tunnel endpoint that is not a loopback
  address (`hosted_waivers_refused_for_a_platform_job`), and so does the `route_inference` adapter. Every waiver is
  recorded in the session's `launch.submission_guard` and in `agent.json` (`waivers`).

**Source revision.** `agent.json` and every `hosted-session.json` carry `source`: for an export its recorded
revision and the sha256 of its `SUBMISSION_TREE.json`, for a git checkout HEAD plus a dirty flag, the sha256 of
`git diff HEAD` and the untracked names (`episode.source_record`).

## Per-answer budget and the no-error guarantee

All times run from the moment a frame reaches the agent (`session.deadlines`):

- `limit` = 120 s (Rubik: 60 s).
- `soft` = min(`--answer-budget-s` 85, `limit` − download reserve) − download estimate, and at least 5 s. The
  reserve is `--download-reserve-s` 35 for main Isaac (about 6.5 MB with depth) and `--native-download-reserve-s` 15
  for the native runtimes, which send no depth (Rubik: soft 45 s, hard 53 s).
  At `soft` the relay sends the loopback text frame `auriga-hosted/keepalive` once per second. The episode then
  answers its open request with its normal keepalive hold row: one native row and one dispatch, in its own
  `keepalive_rows` and `dispatches`. An actor row already pending still goes first.
- `hard` = min(`soft` + `--hard-grace-s` 8, `limit` − download − 3 s). If the episode has still not answered, the
  relay answers its own hold and abandons the episode by closing the loopback socket, which ends it. Later requests
  get a terminal reply.
- The download estimate is 0 by default, because the reserve covers it. `--downlink-mbps` subtracts
  `bytes*8/rate`. `--capture-clock` subtracts `wall now − params.timestamps.states` when that is between 0 and the
  limit, which needs synchronized clocks. The official client cannot time a frame download itself.

**Simulator clock (`--sim-stamp-deadline` on, `--stale-frame-hold` off by default).** The simulator's 120 s limit
runs from when it sent the request. Each request carries `params.timestamps.states`: the simulator's capture time of
the request's state, integer nanoseconds since the UNIX epoch on its wall clock (main Isaac `time.time_ns()`, Rubik,
Newton, libuipc `captured_wall_time_ns`). The relay takes the frame's delay as this host's wall-clock receive time
minus that stamp (`session.frame_clock`). The delay is not a pure download time: libuipc stamps its snapshot and
renders after it, and a resend keeps the original stamp (corobotpolicy `act()` builds one payload and retries the same
payload) while the simulator restarts its timer; the main Isaac reference client's `recv()` has no timeout at all.
This assumes NTP-synchronized wall clocks on both sides: with the inference host on chrony, recorded replay packages
show the first frame of every session arriving −0.3 to +0.6 s after its stamp, so the clocks agree within about 1 s.

A stamp is used only when the delay lies in [−2 s, 600 s) (a slightly negative delay counts as 0); a missing,
non-integer, future or older stamp is ignored and the static deadlines apply. A simulator clock behind ours makes
every frame look equally late, so while none of the agent's last 300 stamped frames (`sim_stamp_skew_window`) arrived
within 10 s (`sim_stamp_skew_s`) of its stamp, every stamp is ignored (`skewed`; the first frame of a session
normally arrives within a second). Ignored stamps are counted in the session record's `frame_delay`
(`stamp_missing`, `stamp_future`, `stamp_implausible`, `stamp_skewed`, `ignored_skew_s`).

- `--sim-stamp-deadline` (default on): `remaining` = limit − delay − `--sim-stamp-margin-s` 5. When
  `remaining` − 3 s is earlier than the static `soft`, the keepalive request moves there; the relay's own hold stays
  the static `hard − soft` (the hard grace, 8 s) after it. No deadline is ever later than the static one and the
  episode never gets less time to answer its keepalive request. A frame 33 s late gets its keepalive request at 79 s
  (the episode's keepalive answer leaves by about 80 s, 113 s after the stamp) and the relay's hold at 87 s, instead
  of 85/93 s. Delays up to 27 s on the 120 s runtimes and up to 7 s on MuJoCo Rubik (static 45/53 s) change nothing.
  When `remaining` − 3 s would be below 1 s (delay above 111 s; Rubik 51 s) the stamp cannot be met, or the frame is
  a resend timed afresh: the static deadlines apply. A keepalive hold after a moved request is not counted towards
  `MODEL_SILENT` (the frame arrived late; the model may not be silent).
- `--stale-frame-hold` (opt-in): a frame whose delay already reached the limit gets the relay's hold at once.
  Nothing is forwarded, no model is called and a new session launches no episode; the session record counts it
  (`stale_holds`, event `stale_frame` with the delay) and the log says `STALE_FRAME`. A frame that would start the
  next episode gets a hold without the previous episode's effector rows. Off by default because it is not verified
  that the simulator has given up on such frames (see above: resends, no timeout on main Isaac); with it on, a link
  that is late on every frame would never start an episode.
- Metrics: each frame's `delay_s`, size (`bytes`), answer time, reply kind and `capped` go into the session record's
  `frame_notes` (first 3000; `frame_notes_dropped` counts the rest) and the replay package frames (`delay_s`,
  `frame_bytes`; package `frame_delay` and `started_wall`). A delay above `--frame-late-s` 20 logs `FRAME_LATE` (at
  most once a minute per agent, with the count of the late frames in between; event `frame_late`; the session
  record is rewritten then, not on every late frame). `agent.json` carries `frame_delay` (frames, stamped, late,
  capped, stale, `max_delay_s`, `p95_delay_s`, `max_frame_bytes`), rewritten after each session.
- `need_depth` is unchanged: the 13.6 MB Wuji frames with depth are the ones that arrived minutes late in recorded
  hosted sessions.

The relay's own replies (`replies.py`) are never an `error` envelope, and the handler never raises:

- **Hold.** One `JOINT_ABS` row per arm at the measured joints. Each effector gets the episode's last effector row,
  else the measured values. No waist, head or wheels. `need_depth: true`.
- **Terminal reply.** Main Isaac gets the agent2act no-action termination (`protocol_version` 1,
  `planning_exhausted`, `no_valid_hold`, no action keys). Newton and Rubik get `{episode_done: true}`. libuipc,
  which requires actions, gets a hold.

| Case | Reply |
| --- | --- |
| Episode starting | Hold (`startup_holds`) |
| Robot refused | The runtime's terminal reply (`refused_replies`; libuipc: hold) |
| Episode answer too late, socket closed, or invalid reply | Hold, then terminal replies (`degraded`) |
| Launch failed | Terminal reply |
| Model route down before the episode launched | Startup hold, no launch (`route_down_holds`) |
| Frame older than the reply limit by the simulator's stamp | Static deadlines; with `--stale-frame-hold`: hold at once, nothing forwarded or launched (`stale_holds`) |
| Unreadable request | The agent2act termination |
| Any exception in the relay | A hold built from the request, else the termination |
| `episode_done` request without an episode | Hold |
| Robot whose profile sets `hosted_hold_only` | Hold of `hosted_hold_rows` rows at once, nothing launched (`hold_only_replies`) |

## Running it

The container deployment ([`deploy/robocoliseum-hosted`](../../deploy/robocoliseum-hosted/README.md)) packages the
host-guard variant below as one image, with one agent per container and the container as the OS boundary.

Run this only after the job exists. Creating jobs and logging in stay with the official skills. Keep a per-job
copy of the state file with mode 0600.

On a host where the actor sandbox starts:

```bash
scripts/robocoliseum_hosted.sh --state-file ~/jobs/job-123.env \
  --official-scripts <genie_sim>/skills/robocoliseum/challenge-route-inference/scripts \
  --config configs/robocoliseum-submission-s2.json --native-root <genie_sim_v36> \
  --runs-root <runs root>/hosted/job-123 --gpus 0,1,2,3 \
  --python <Auriga environment>/bin/python \
  -- --profiles configs/robocoliseum-submission-s2-profiles.json \
     --endpoint-env PRIMARY_SINGBOX_BASE_URL --api-key-env OPENAI_API_KEY
```

Without the sandbox (host guard): export the episode tree and the policy-host native root, keep the official scripts
outside both, and make everything else the guard lists unreachable for this user (other Genie checkouts, asset
releases, earlier runs and archives, `.codex`, `.ssh`, credential files ...: `chmod 0` them, or run on a host or a
user that has none). Start from a clean environment, so no shell or launcher process of this user holds the model
key or the platform token, and pass the key as a file:

```bash
python scripts/rc2_submission_tree.py --out ~/hosted/auriga-sub \
  --native-root <genie_sim_v36> --native-out ~/hosted/genie-policy-root
install -m 600 /dev/null ~/hosted/model.key && <write the key into it>
cd ~/hosted/auriga-sub && env -i HOME=$HOME PATH=/usr/bin:/bin PRIMARY_SINGBOX_BASE_URL=<url> \
  scripts/robocoliseum_hosted.sh --state-file ~/jobs/job-123.env \
  --official-scripts ~/hosted/official-scripts --config configs/robocoliseum-submission-s2.json \
  --native-root ~/hosted/genie-policy-root --runs-root ~/hosted/runs/job-123 --gpus 0 \
  --python <Auriga environment>/bin/python \
  -- --host-file-guard --profiles configs/robocoliseum-submission-s2-profiles.json \
     --endpoint-env PRIMARY_SINGBOX_BASE_URL --api-key-env OPENAI_API_KEY --api-key-file ~/hosted/model.key
```

With `--host-file-guard` the launcher skips its own check (the state file is still open then); the agent renders
every robot and runs the guard before it dials, and exits with the refusal and its paths when the guard fails. To
see the findings without a job, run `python -m auriga.apps.robocoliseum_hosted check ... --host-file-guard` (the
state and key files it would close count as findings there).

The guard's scan of `/` is bounded by `DISCOVERY_MAX_DIRS` (2,000,000 directories) and `DISCOVERY_MAX_S` (900 s);
reaching either fails it (`discovery_incomplete`).

- `--dry-run` runs only the configuration check.
- `python -m auriga.apps.robocoliseum_hosted check ...` renders every served robot and starts nothing.
- The launcher stays in the foreground until every agent has drained.
- The official tunnel scripts need `websockets>=15,<16` and `msgpack` (pyproject extra `hosted`); the image pins websockets
  15.0.1.
- A development dry run with a local-experiment config:
  `--config configs/robocoliseum.json --dry-run -- --allow-noncompliant-config --allow-unsandboxed-actor`
  (`--dry-run` only: the agents refuse both flags).
- Downlink: the 120 s answer limit includes the frame download, and by default no download time is estimated. The
  relay's own hold goes out at the latest 93 s (soft 85 + hard grace 8) after a frame arrived, so a main-Isaac frame
  (about 6.5 MB with depth) must download within about 120 − 93 − 3 s margin = 24 s: at least about 2.2 Mbit/s
  downstream. On a slower link pass `--downlink-mbps` (or `--capture-clock` with synchronized clocks). With the
  simulator stamp (default on) the keepalive request moves earlier by the measured delay instead; watch for
  `FRAME_LATE`.

## Not covered

- Platform scoring. Results come from the platform (`challenge-poll-result`).
- Per-instance official step limits.
- The instance id.
- Whether the platform ever runs more than one episode in a session (handled, not observed).
- Whether the actor sandbox starts on the hosting machine: `check` renders configs and does not start Codex.
- The host guard does not walk system trees (`/usr` but `/usr/local`, `/etc`, `/var` but `/var/tmp`, `/proc` ...),
  cannot look inside archives (it refuses them) and checks once per launch: files created later, or modes the actor
  changes, are not covered. Name a path inside a system tree with `--host-guard-path`.
- A real Genie or platform run. The end-to-end test uses a mock gateway that implements the documented frames, and
  a stand-in episode built on Auriga's own CoRobot server.
