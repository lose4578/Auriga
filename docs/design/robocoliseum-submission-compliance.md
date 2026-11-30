# RoboColiseum submission compliance

`robocoliseum.submission_compliance` (default `false`) makes a configuration content-compliant with the hosted
RoboColiseum rules (Season I boards and Season II board `v2`). This page records the rule it implements, every
model-visible text that is keyed on the task name or derived from benchmark checker source, how each one is
classified, the non-text channels it closes, and what the shipped submission configurations contain.

The mode governs content only. Connecting to a robocoliseum.ai job (tunnel warmup, `session_open`/`session_close`,
`drain`, reconnect, unsolicited pongs, one fresh episode per platform session, robot routing from
`robot_type`/`ee_type`) is the hosted mode (`auriga/apps/robocoliseum_hosted`,
[hosted mode](../development/robocoliseum-hosted.md)), which takes one of these files as its `--config` and refuses
any rendered episode config without this mode. See [Hosted operation](#hosted-operation) for what each part assumes
of the other, and [Local score estimation](#local-score-estimation) for running compliant episodes on a local simulator host.

## The rule

The official route-inference protocol (Genie Sim `skills/robocoliseum/challenge-route-inference/references/protocol.md`,
"Runtime extensions") says:

> Preserve the complete request from the selected simulator client. Checker requirements, `task_evaluation`, live
> score progress, and step budgets remain local to evaluation and must not be added to these inference requests.

Two further facts from the same skill set bound what a submitted policy may assume:

- The hosted task inventory "can differ from this checkout" (`benchmark-task-suite.md`): text keyed on a local task
  name, or read from a local task folder, may describe a task the hosted job does not run.
- The policy receives only what the official client sends: the instruction `prompt`, optional public `segments`,
  images, robot state and the runtime extensions of the selected runtime. The Auriga bridge already keeps only those
  fields (`auriga/robot/backends/robocoliseum/protocol.py`).

Every text the actor or an auxiliary model can read is therefore put in one of three classes:

| Class | Meaning | Under compliance |
| :--- | :--- | :--- |
| (a) | Derived only from the task instruction, the public step texts, the observation, the official protocol documents or the robot description (URDF, robot configuration, measured state). | rendered |
| (b) | Generic physics, motion or tool-use advice that names no task, object or checker value. | rendered |
| (c) | Numbers or rules copied from `problems.json`, a task's `llm_task` folder (`scene.usda`, `instructions.json` step metadata), task asset releases, checker code or other evaluator internals (cadence, StepOut limits, score formula), or any note selected by the local task name. | rejected or removed |

## Mechanism

- `auriga/core/submission_compliance.py` lists the options whose only purpose is a class (c) text
  (`FORBIDDEN_OPTIONS`). With the mode on, `RoboColiseumConfig` raises
  `ConfigError('submission_compliance_forbids:<every offending option>')` before any other cross-check, so a
  compliant launch never starts with one of them. Launcher-supplied `run.task_notes` / `run.task_notes_source`
  (free operator text) are rejected by `Config` the same way.
- Texts that stay on render a variant without their class (c) sentences. Each variant is selected only by
  `submission_compliance`; with the mode off every text, tool definition and reply is byte-identical to before
  (identity gate below).
- The RoboColiseum runner reads a case's `problems.json` only for `stage_budget='official_step_limits'`
  (`apps/robocoliseum/stage_limits.py`), which the mode rejects; `tests/test_robocoliseum_submission_compliance.py`
  checks that a compliant template never reaches `read_official_step_limits`.
- The checker cadence (the robot_wait sentence and `TASK_CHECK_INTERVAL_ROWS`) moved from the actor-readable
  `robot/backends/robocoliseum/contract.py` (part of the `/harness` source snapshot,
  `cortex/session/actor_source.py`) to the private `check_wait.py`, so the published source no longer states it
  either. The rendered robot_wait definition is unchanged with the mode off.

### Non-text channels

The text rules cover what Auriga sends. Two further channels would let checker-derived content reach the model,
and the mode closes both with `ConfigError('submission_compliance_requires:<names>')` (`Config.__post_init__`,
`submission_compliance.REQUIRED_SETTINGS`):

| Channel | Without the requirement | Requirement | With it |
| :--- | :--- | :--- | :--- |
| File access | The Codex app-server runs with `sandbox_mode="danger-full-access"` and the shell tool (`cortex/session/codex.py`); with `features.sandbox_enabled=false` the actor's shell and `program_run` (`runtime/programs/runner.py`) read the whole host: this repository's `evaluator_notes.py`, `task_mechanism_notes.py`, `check_wait.py`, and a local Genie checkout's `problems.json` and checker source. The prompt sentence "Do not read simulator files or evaluator state" is the only barrier. | `features.sandbox_enabled=true`, or one alternative below | The app-server and every shell command run in bubblewrap with a minimal root (`cortex/session/codex_sandbox.py`): the run's own actor, Codex-home and IPC directories, the system runtime, and the read-only `/harness` snapshot of `cortex/session/actor_source.published_files("robocoliseum")` (the shared `SOURCE_FILES` plus the backend's `actor_harness_source_files`; no checker cadence or StepOut text). `program_run` jobs run under the Landlock read/write allow-list and seccomp filter of `runtime/programs/isolation.py`. The instructions name no host path to the source snapshot. |
| Cross-episode state | `features.grasp_memory_dir` defaults to the persistent `~/.local/share/auriga/grasp-memory`; `operation_memory` scope `shared` reads every earlier episode's lessons there, including ones written under notes this mode forbids. Only the local runner (`apps/robocoliseum/runner.py`) and the hosted agent pass a per-case directory. | `model.native_memories=false`; `Workbench` refuses a fresh run whose `grasp_memory_dir` is a non-empty directory (`ValueError('submission_compliance_requires_fresh_grasp_memory')`) | Every compliant episode starts with empty operation memory and no native Codex memories. A resumed episode keeps its own directory. |

The sandbox needs bubblewrap on `PATH`, unprivileged user namespaces that pass `CodexSandbox`'s probe (otherwise
password-less `sudo`, which the evaluation queue's strict preflight refuses), and Landlock ABI 1 or later for
`program_run` (below ABI 4 the launcher leaves TCP denial to seccomp). A host without them fails a sandboxed run at
session start or at the first `program_run` instead of running unsandboxed. A resumed compliant run also refuses archived launcher notes
(`submission_compliance.archived_notes_violations`), since resume resends them without `Config`'s check.

#### Without the sandbox

Two `robocoliseum` options replace `features.sandbox_enabled=true` (`submission_compliance.FILE_ACCESS_ALTERNATIVES`;
at most one, only under compliance, never together with the sandbox: `submission_file_access_exclusive:<names>`,
`submission_file_access_options_require_submission_compliance`). `Workbench` records which applied in the run
manifest (`submission_file_access`: `{"mode": "sandbox" | "host_guard" | "unsandboxed_waiver", ...}`).

| Option | Meaning | Use |
| :--- | :--- | :--- |
| `submission_host_guard` (+ `submission_host_guard_paths`, `submission_host_guard_runs_root`, absolute) | At `Workbench` start (after `credential_environment.seal`) and in the hosted agent before every launch, `auriga/core/submission_host_guard.py` lists everything this user can reach that a policy host does not need, and the run is refused (`submission_host_guard_refused:<count>:<paths>`) unless the list is empty. See below. | Hosted submission without the sandbox (`--host-file-guard`): the simulator runs on the platform, so the host needs no task or checker file. The episode tree and the native root come from `scripts/rc2_submission_tree.py`. |
| `submission_allow_unsandboxed_actor` | The actor runs unsandboxed with the host's file access; nothing is checked. Recorded in the manifest, the runner's `smoke.json` (`rc_overrides`) and the hosted session record. | Local score estimation only (the local RC2 runner, where the simulator's own files are on the host). The hosted `agent` refuses it for a platform job; `check` needs `--allow-unsandboxed-actor`. |

The host guard's rules ("reachable": a file this user may read, a directory it may enter; a directory it may enter
but not list, mode 0311 or 0711, is a finding wherever it is met, since a known name inside stays readable):

| Group | Refused while reachable |
| :--- | :--- |
| `native_root` | In `backend.root`, anything but `app/robot_cfg`, `utils/IK-SDK` and preset `config/*.yaml` files that hold only `task_name`/`sub_task_name` lines (the hosted task index reads those two; the shipped presets also carry `max_steps`, `scoring_framework`, `stop_on_success`, `evaluation_scene`); inside the allowed trees `GENIE_FILE_NAMES` files and links that leave the tree. |
| `benchmark` | The walk starts at `/` (`DISCOVERY_ROOTS`) and skips only `SYSTEM_TREES` (`/usr` but `/usr/local`, `/etc`, `/var` but `/var/tmp`, `/proc`, `/sys`, `/dev` but `/dev/shm`, `/run`, `/boot`, `/snap`, `/root`), with hidden directories, symbolic links (each real directory once), `site-packages` and the targets named by editable installs (`*.pth`, `__editable__*finder.py`, `*.egg-link`), without a depth limit; at most 2,000,000 directories and 900 s, else `discovery_incomplete`. Every other Genie checkout and every `geniesim_benchmark` package directory (any layout) gets the native-root allow-list. Also: Genie asset releases; `problems.json`, `pi_env.py`, `policy_budget.py`, attractor and behaviour scripts anywhere; archives (`.tar*`, `.zip`, `.zst` ...: unverifiable); earlier run records (`evaluation.json`, `events.sqlite`, `codex-raw.jsonl`, `rollout-*.jsonl`, `smoke.json`, the runners' process logs); agent conversation homes (`.codex`, `.claude`, `.claude.json`, `.gemini`, `.cursor`); every configured path. |
| `harness` | The Auriga tree the episode runs must be an unmodified export: its `SUBMISSION_TREE.json` lists every file's sha256 and nothing else is reachable in it (bytecode of listed sources aside); `HARNESS_PRIVATE` must be absent. Any other Auriga tree that is not such an export (editable installs included), the persistent default grasp memory, and in `submission_host_guard_runs_root` every entry but this episode's directory, `agent.json`, `hosted-session.json` and the launcher logs. |
| `credentials` | Credential files and directories (`~/.simubotix-challenge.env`, `*.env`, `.ssh`, `.netrc`, `.git-credentials`, `.pypirc`, `.aws`, `.gnupg`, `.kube`, `.docker`, `id_*`, `*.pem`, `token`), and every readable `/proc/<pid>/environ` of this user that defines a credential-like name (API key, token, secret, password; names only are recorded). |

The export (`scripts/rc2_submission_tree.py --out`) carries only `EXPORT_PATHS` (the package, the deployment files
of `third_party/robocoliseum`, the submission configs, the hosted launcher, and `third_party/roboprobe`, the
vendored RoboDojo reference client that every episode's model proxy imports through
`apps/reference/reference_api.upstream`) without `HARNESS_PRIVATE`, and strips comments and docstrings from every
Python source outside the actor snapshot (`actor_source.published_files("robocoliseum")`) and `VERBATIM_PATHS` (`third_party/roboprobe`,
whose sha256 digests `upstream` checks), both copied unchanged, keeping code, string literals and line numbers.
The RoboProbe tree holds RoboDojo task recipes (`recipes/*.md`); they are RoboDojo text, not Genie checker
content, and stay readable to an unsandboxed actor. `HARNESS_PRIVATE` holds every module with
checker-derived text that a compliant run never imports: the evaluator and task-mechanism notes, the stage-budget,
stage-clock and gripper-until-still modules, the cadence module `check_wait.py` (the compliant robot_wait text is
in `wait_contract.py`), and the measured variants split out of the modules a compliant run does import:
`dispatch_score.py` (score sentence, baselines, the physics note's task-check clause; `dispatch_budget.py` keeps the
compliant texts), `s2_guidance_checker.py` (the two checker clauses; `s2_guidance.py` keeps templates and compliant
clauses), `checker_texts.py` (the G1 checker-link clause), `embodiments/wbc_notes.py` and
`embodiments/wuji_notes.py` (the wbc and dexmanip evaluator and mechanism notes, the base-check sentences, the
Wuji checker link, episode length and dispatch score). The old names stay importable from the public modules
(module `__getattr__`), and the 528 identity renders are unchanged. `--native-root/--native-out` writes the
policy-host native root (`export_native_root`).

Credentials: under the host guard the episode process moves credential-like variables out of its environment
(children such as the Codex app-server and program jobs do not inherit them; the model relay reads them through
`credential_environment.get`) and makes itself non-dumpable (`prctl(PR_SET_DUMPABLE, 0)`), so its
`/proc/<pid>/environ` and memory are closed to the actor. The hosted agent is non-dumpable before it reads a
credential, takes the model key from `--api-key-file` instead of a shell environment, and keeps the job state file
and the key file at mode 0 while it runs.

What the host guard cannot close: it is a launch attestation, not an OS boundary. The actor keeps this user's
rights: it could change file modes back, read files created after the scan, and reach system trees the walk skips
(`/usr`, `/etc`, `/var/lib` ...). Comments and docstrings are gone from the export, but identifiers and the
compliant texts stay readable, as does everything a sandboxed actor sees in `/harness`. Running concurrent agents
of one user is refused (they read each other's sessions). A separate OS user or a container per episode would turn
the attestation into a boundary.
`tests/test_robocoliseum_submission_host_guard.py` checks every rule above on temporary host layouts (each bypass
found in review as a regression case), renders one task per robot with every `HARNESS_PRIVATE` module
unimportable, and compares the compliant renders of an export with those of the checkout.

## Inventory

"Source" paths are relative to `auriga/`. "Kept" texts render unchanged under compliance; "variant" texts render
with the named part removed or replaced; "rejected" options fail the launch.

### Always-on texts

| Text id | Source | Class | Under compliance | Reason |
| :--- | :--- | :--- | :--- | :--- |
| Benchmark task prompt header | `apps/gateway/workbench.py` `start` | (a) | kept | Instruction from the request plus generic evidence rules. |
| Native instruction | request `params.prompt` | (a) | kept | Sent by the official client. |
| `Current native execution budget` line | `runtime/harness.py` `action_budget` | (a) | kept | Confirmed-row count only; `native_steps_limit` is null (no budget is known). |
| robot_wait description: checker cadence sentence ("The native task checker runs every 30 control rows", "or trigger a check", "or a later check") | `robot/backends/robocoliseum/check_wait.py` `WAIT_DESCRIPTION` | (c) | variant `WAIT_DESCRIPTION_COMPLIANT` | The 30-step cadence is the evaluator loop (`pi_env.py`), not part of the request. |
| robot_wait description: rows, budget, timeout | same | (b) | kept | Transport semantics. |
| robot_capabilities `task_check_interval_native_steps: 30` | `robot/backends/robocoliseum/backend.py` capabilities | (c) | removed | Same cadence, in the startup capabilities. |
| G2 execution contract | `runtime/actions/robocoliseum.py` `instructions` | (a)/(b) | kept | Tool and frame conventions. |
| robot_action `hold_steps` ("spend official task budget") | `runtime/actions/robocoliseum.py` | (b) | kept | States that rows are consumed; no budget value. |
| CTEK 90d robot note | `robot/backends/robocoliseum/embodiment.py` `model_note` | (a) | kept | Robot configuration and jaw mapping. |
| G1 robot note: "(gripper_*_center_link, the link the task checks use)" | `robot/backends/robocoliseum/embodiments/g1.py` `NOTE` | (c) clause | variant `COMPLIANT_NOTE` "(gripper_*_center_link)" | Which link the checker tests is evaluator-internal; the rest is the robot description. |
| ARX-One / Agilex robot notes | `robot/backends/robocoliseum/embodiments/arx_agilex.py` `_note` | (a) | kept | Robot description. |
| Wuji robot note: hand synergy, palm frames, runtime facts | `robot/backends/robocoliseum/embodiments/wuji.py` `note` | (a) | kept | Robot and native-runtime description. |
| Wuji robot note: "The evaluator's 'gripper' for this robot is the index fingertip ..." | same, `_EVALUATOR_GRIPPER` | (c) | removed | Checker link. |
| Wuji robot note: "The episode ends after N native rows" and the episode dispatch-score sentence | same | (c) | removed (only "the simulator never sends an episode_done request" stays) | Native step budget and score formula. |
| wbc robot note (base note) | `robot/backends/robocoliseum/embodiments/wbc.py` `robot_note` | (a) | kept | Base control description. |
| Generic operation notes (`features.default_task_notes`) | `cortex/context/task_notes.py` | (b) | kept | Versioned generic guidance, not keyed on a task. |
| Self-briefing (`features.self_briefing`) | `cortex/context/self_briefing.py` | (a) | kept | Generated by the model from the (compliant) task text. |

### Switch texts

| Text id | Option | Source | Class | Under compliance | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Public step texts | `forward_segments` | `apps/gateway/workbench.py` `_season2_task_text` | (a) | kept | `params.segments` is sent by the official client. |
| Dispatch paragraph: one chunk = one dispatch, keepalive rows, receipts, planning advice | `chunk_dispatch` | `robot/backends/robocoliseum/dispatch_budget.py` `instructions` | (a)/(b) | kept | The dispatch count is public (protocol: accepted chunks increment the main client's dispatch count). |
| Dispatch paragraph: "The official score gives each stage a baseline of max(1, floor(floor(StepOut/30)*4/5)) ..." | `chunk_dispatch` | same, `_SCORE_SENTENCE` | (c) | removed (`compliant=True`) | Score formula from `policy_budget.py` over StepOut limits. |
| Dispatch paragraph: per-stage dispatch baselines | `chunk_dispatch` + `stage_step_limits` | same | (c) | rejected (limits) | Step budgets. |
| Keepalive notice v1/v2 | `keepalive_notice` | `dispatch_budget.KEEPALIVE_CLAUSES` | (a)/(b) | kept | The 120 s reply limit is public (`challenge-run-agent`); the rest is advice. |
| Physics-while-thinking note | `inference_physics_note` | `dispatch_budget.PHYSICS_NOTE` | (b) | kept | Simulator default, states that the hosted setting is unknown; no checker value. |
| Physics-while-thinking note: "keepalive holds advance native steps and task checks" | same | `dispatch_budget.PHYSICS_NOTE_COMPLIANT` | (c) clause | variant: "keepalive holds advance native steps" | States that the evaluator's checks run during holds. |
| robot_capabilities `requires_pause_physics_during_inference: true` | always | `robot/backends/robocoliseum/backend.py` | contradicts the physics note | null | Whether the hosted simulator pauses physics is unknown; with null, the per-row path does not claim `stop_confirmed` from a paused native loop. |
| Manipulation preferences (1), (2), (4), (5) | `s2_manipulation_guidance` v1-v3 | `robot/backends/robocoliseum/s2_guidance.py` | (b) | kept | Generic advice from run experience. The object lists "(pedal, lid, door, drawer, button)" and "(coin, straw, card)" and item (6) (hang and insert goals) were written from local runs of such tasks; they name object categories and goal kinds, no task, checker value or budget, and stay so that the compliant arm differs from the measured p3m62 arm only by checker content. |
| Manipulation preferences (7)-(9) (lift a pried part straight off its seat; one continuous stroke per robot_action, no tracing; keep the arm still after a release into a container until a fresh view shows the object at rest) | `s2_manipulation_guidance_version` v4 | `s2_guidance.V4_ADDED` | (b) | kept (one text, no checker clause) | Generic physics and strategy from local p4cmp failures (sliding read as removal, tracing strokes, retreating before the object rests). Observation conditions only: no task name, number, row count or checker cadence; the p3m62 "two consecutive checks" wording is not used. |
| Manipulation preferences (3): "hold still for at least 60 rows (two consecutive checks)" | same | `s2_guidance.COMPLIANT_EDITS` | (c) clause | variant: "hold still briefly so that the object settles inside" | Inside checker's two consecutive passes at the 30-row cadence. |
| Manipulation preferences (6): "the pick-up stage only checks the lift, not how the object is held" | same (v3) | same | (c) clause | removed | PickUpOnGripper rule. |
| Persist nudge ("环境尚未结束，episode 仍在运行 ... 做一次纠正动作"), sent once per plateau in the continuation after the first idle final, which is not counted (idle-final limit 5, recovery limit 6) | `features.persist_until_terminal` v1 | `cortex/supervision/actor_stall.PERSIST_NUDGE`, `apps/evaluation/episode.py` | (a)/(b) | kept | "The episode is still running" is a protocol fact the actor already sees (frames keep arriving, no terminal); the rest is generic correction advice. No score, progress, stage, budget or checker fact; the limits are harness supervision, never shown to the model. |
| Step-economy preference ("Every native control row advances simulation time. Combine approach, grasp and lift in one robot_action; ...") and the `max_settle_rows` description suffix (settle allowance sent in parts, rest not sent once arrived) | `step_economy` v1 (`step_economy_settle_parts`) | `robot/backends/robocoliseum/step_economy.py`, `runtime/actions/robocoliseum.py` | (b) | kept | Generic advice and a tool-contract fact. No number, limit, budget, stage, stage clock or checker cadence; `stage_budget`, `stage_step_limits` and `stage_clock` stay rejected. The settle stop uses the action's own joint/gripper tolerances. |
| First-step-only policy ("carry out only step 1 of the step descriptions above, then stop. Confirm a grasp by raising the held object slightly clear of what it rests on and holding it there steadily. ... move its arm slowly, with no swing or throw.") | `first_segment_only` (hosted `--newton-first-stage`) | `robot/backends/robocoliseum/first_segment.py`, `apps/gateway/workbench.py` `_season2_task_text` | (b) | kept | Refers only to the request's own `params.segments`, with no task name, number, threshold, step count, budget or checker cadence. The grasp-confirmation sentence is generic grasping practice, but it is also the native Newton wok scorer's first milestone (lift with hand contact and no support contact, held; `wok_evaluation.WokEvaluator`). It is registered here so the owner can review it before the flag runs online. |
| Handling preferences (a)-(c) (tip an object out from between others before drawing it out along its support; keep objects on their support, slow near edges, lift clear before moving sideways; a finger on each side of a thin wall or rim, confirm the hold in a fresh view) | `s2_handling_guidance` v1 | `robot/backends/robocoliseum/dex_guidance.HANDLING_V1` | (b) | kept (one text, no checker clause) | Generic physics and strategy from hosted dexmanip failures (book pulled out whole, bowls and lid pushed or knocked over, one-sided grips slipping). No task name, number, stage or checker fact; it does not say that an object off its support ends anything. |
| Handling preferences, keep-on-support part only (slow near edges, keep hand and held object over the support, lift clear before moving sideways, do not sweep past standing objects) | `s2_handling_guidance` v2 | `robot/backends/robocoliseum/dex_guidance.HANDLING_V2` | (b) | kept (one text, no checker clause) | Part (b) of v1 alone, after the dex round-1 paired run (v1 rose on stacking, fell where the tip-out and hold-confirmation parts applied). No task name, number, stage or checker fact. |
| Cloth preferences (a)-(d) (lift-and-place folds to their line; the instruction's folds in order, no re-smoothing; every fold the instruction names, including the last, before finishing; hold an opening open for an insertion) | `s2_cloth_guidance` v1 | `robot/backends/robocoliseum/dex_guidance.CLOTH_V1` | (b) | kept (one text, no checker clause) | Generic strategy from hosted cloth failures (folds released short, smoothing loops, the last fold never made, openings never held). It refers only to the task instruction's own folds; no points, fold weights or stage names. |
| Wuji robot note, pinch grasp point ("the thumb and index fingertip pads meet about flange + [0.01, +-0.085, 0.145] m ... the other fingers stay almost straight ... about 0.08 m beyond the pinch point") | `hand_synergy_preset` pinch (ring: an uncalibrated-loop sentence) | `robot/backends/robocoliseum/embodiments/wuji.GRASP_POINT_SENTENCES` | (a) | kept | Robot geometry: URDF forward kinematics of the pinch preset (G2_crsB_wuji). Power and custom presets keep the earlier power-grasp sentence byte for byte. |
| Rubik rows timeout | `timeout_s_per_row` 2.5 (hosted `--mujoco-timeout-s-per-row`) | `runtime/actions/robocoliseum.py` `_timeout_description` | (b) | kept | Transport timing measured online (MuJoCo seconds per row). It is not a checker value. |
| numpy/scipy note | `program_run_libraries_note` | `runtime/actions/robocoliseum.py` | (b) | kept | Sandbox fact. |
| Native step budget paragraph and `action_budget.stage_budget` (cadence, `next_check_step`, StepOut limits) | `stage_budget` (`checks`, `official_step_limits`), `stage_step_limits` | `robot/backends/robocoliseum/stage_budget.py`, `runtime/stage_budget_harness.py`, `apps/robocoliseum/stage_limits.py` | (c) | rejected | Step budgets read from `problems.json` at launch; checker cadence. |
| Stage clock paragraph, `action_budget.stage_clock`, `stage_mark` tool | `stage_clock` | `robot/backends/robocoliseum/stage_clock.py` | (c) | rejected | Stage step limits. |
| robot_wait `checks` | `wait_until_check` | `robot/backends/robocoliseum/check_wait.py` | (c) | rejected | Checker cadence. |
| robot_action `until_still.hold_checks_if_holding` | `gripper_until_still` | `robot/backends/robocoliseum/gripper_still.py` | (c) | rejected | Checker cadence ("further official task checks"). |
| Season I evaluator notes (`NOTES`, `V4A_TEXT`) | `evaluator_semantics_notes` | `robot/backends/robocoliseum/evaluator_notes.py` | (c) | rejected | Checker code semantics by task family. |
| G2 LiftUp height "0.1 m" | `evaluator_notes_g2_liftup` | `evaluator_notes.G2_LIFTUP` | (c) | rejected | Value from `hold_pot/*/problems.json`. |
| Season II crsemb/finemanip evaluator notes (`S2_NOTES`, `S2_FAMILIES`, versions) | `evaluator_notes_season2`, `_version`, `evaluator_notes_season2_finemanip`, `_version` | `evaluator_notes.py` | (c) | rejected | Genie 3.6 checker code. |
| PourVolume spawn-frame evaluator note | `evaluator_notes_pour_spawn` | `evaluator_notes.S2_NOTES['pour_volume_spawn']` | (c) | rejected | Checker internals. |
| wbc evaluator notes (`WBC_NOTES`: ChassisAtTarget, RobotNearObject 5 checks, Erased, OnTopCount) | `evaluator_notes_season2` + `s2_robot_notes_scope='all'` | `robot/backends/robocoliseum/embodiments/wbc.py` | (c) | rejected (via `evaluator_notes_season2`) | Checker code. |
| Wuji dexmanip evaluator notes (`_EVALUATOR`, `_EVALUATOR_V2`: stages, thresholds, instance object ids, points) | same, `wuji_notes_version` | `robot/backends/robocoliseum/embodiments/wuji.py` | (c) | rejected | `problems.json`, checker code, native scorers. |
| Task mechanism notes v1-v6 (keycap numpad and spring travel, trash pedal drive, scrape tool, coin slot depth, straw tracked point, Ethernet lock, star block region, bearing tolerances, phone placement samples, charging-plug lock, pen cap lock, hang and pour notes, wbc per-task notes, whole-body base paragraph with RobotNearObject/ChassisAtTarget) | `task_mechanism_notes`, `task_mechanism_notes_version` | `robot/backends/robocoliseum/task_mechanism_notes.py`, `embodiments/wbc.py` `MECHANISM_NOTES`, `embodiments/wuji.py` `mechanism_notes` | (c) | rejected | Selected by the local task name; facts from `llm_task` `scene.usda`/`problems.json`, task asset releases and checker code; the hosted inventory may differ. |
| Hang grasp preference | `hang_grasp_hint` | `task_mechanism_notes.HANG_GRASP_HINT` | (c) | rejected | Task-keyed; states the PickUpOnGripper rule ("the pick-up check only tests that the object is lifted"). |
| Cup-tree threading protocol | `hang_thread_protocol` | `task_mechanism_notes.HANG_THREAD_PROTOCOL` | (c) | rejected | Task-keyed asset geometry, stage step 510 of a 750-step StepOut. |
| Pour checker frames | `pour_spawn_frame_note` | `task_mechanism_notes.POUR_SPAWN_FRAME_NOTE` | (c) | rejected | PourVolume internals, 45-55 ml window, settle checks. |
| Pen ink and writing check | `ink_overlap_note` | `task_mechanism_notes.INK_OVERLAP_NOTE` | (c) | rejected | InkOverlap thresholds (0.85, sigma 2 mm) and pen script constants. |
| robocoliseum_pour tool | `pour_primitive` | `runtime/actions/robocoliseum_pour.py` | (b) | kept | Generic pour primitive with measured inputs. Its description uses a graduated cylinder as an example target (a local task's asset); the tool is off in every shipped configuration. |
| Pour tool task note (jug wall 1-1.5 cm, rim 28 mm) | `pour_primitive` | `task_mechanism_notes.POUR_PRIMITIVE_NOTE` | (c) | removed (not sent; the tool stays) | Task-keyed asset dimensions. |
| robot_insert rules | `insert_primitive` | `runtime/actions/robocoliseum_insert.py` | (b) | kept | Generic primitive. |
| Mobile-base paragraph: tool, frames, one dispatch per move, wheels with JOINT_ABS | `chassis_control` | `embodiments/wbc.py` `instructions` | (a)/(b) | kept | Robot and tool description. |
| Mobile-base paragraph: "Base-target checks are judged in the world" and "A check that needs the robot to stay near an object for several consecutive checks needs the base to stand still for about 150 native rows" | `chassis_control` | `embodiments/wbc.py` `_BASE_CHECKS` | (c) | variant `_BASE_COMPLIANT` ("The base pose is not measured, so navigate from what the cameras show ...") | ChassisAtTarget / RobotNearObject rules at the 30-row cadence. |
| Grasp-outcome, motion-risk, jaw-axis, blocked-contact, pinch-point, grasp-settle receipts | motion block switches | `robot/backends/robocoliseum/motion_report.py` | (b) | kept | Measured robot facts; thresholds come from robot logs, not checkers. |
| Contact geometry, TCP contract, gripper-centre reference | `contact_geometry`, `tcp_contract`, `gripper_center_reference` | `robot/backends/robocoliseum/contact_geometry.py`, `base_contract.py` | (a) | kept | Robot geometry. |
| wbc contact warnings | `wbc_contact_warning` | `embodiments/wbc.py` | (a) | kept | Measured joint residuals. |
| Launcher task notes | `run.task_notes`, `run.task_notes_source` | `cortex/context/task_notes.py` | unclassifiable | rejected | Free operator text. |

### Launch-time and runtime reads

| Read | Source | Under compliance | Reason |
| :--- | :--- | :--- | :--- |
| `problems.json` StepOut limits | `apps/robocoliseum/stage_limits.read_official_step_limits` (runner) | never called | Only for `stage_budget='official_step_limits'`, which is rejected. |
| `instructions.json`, `eval_tasks/<task>.json` | `apps/robocoliseum/protocol.read_native_case` | local evaluation only | The local runner prepares and pins a case; nothing of it reaches the policy beyond the instruction the simulator itself sends. Hosted jobs do not use it. |
| Request fields | `robot/backends/robocoliseum/protocol.py` | unchanged | Only images, state, `prompt`, `segments`, `task_name`, `episode_idx`, `episode_done` are kept. |
| `native_episode_rows` (Wuji native runtimes) | operator configuration | kept (not model-visible); hosted risk | Finalization hold length only; the model-visible sentence is removed. The values (libuipc 2400, Newton 600, MuJoCo 900) are the local tasks' episode lengths, and the hosted inventory can differ. libuipc finalization sends one hold chunk of `native_episode_rows - confirmed_rows` rows (`backend._hold_row`) and repeats it until the native ends the episode: a shorter hosted episode closes the connection during the chunk (no effect), a longer one costs one more dispatch per repeated chunk. Newton and MuJoCo finalize with a terminal-only reply and do not use the value. |
| Keepalive hold | `keepalive_hold_s` | bounded | At most `HOSTED_ANSWER_BUDGET_S` = 85 s under compliance (`ConfigError('submission_compliance_keepalive_hold_s_above:85')`). The hosted simulator waits at most 120 s per answer including the ~6.5 MB frame download (`challenge-run-agent` A.6), and the keepalive timer starts only when the request has reached Auriga; 85 s leaves 35 s for transfer and relay queueing, and matches the hosted agent's per-answer budget. |

## Shipped configurations

- [`configs/robocoliseum-submission-s2.json`](../../configs/robocoliseum-submission-s2.json): Season II (board `v2`)
  base, the G2 OmniPicker crsemb robot. It is the p3m62 final configuration (the `s2-p2c` final arms with
  `ink_overlap_note` on the write task; switch set from the local RC2 runner's coverage task overrides, its v4.1
  Level-C runner template and its embodiment entries) minus every option
  above that is rejected, with `submission_compliance: true`, `features.sandbox_enabled: true`,
  `model.native_memories: false`, model `gpt-6.2-astra` (effort `high`).
- [`configs/robocoliseum-submission-s2-profiles.json`](../../configs/robocoliseum-submission-s2-profiles.json): one
  `robocoliseum` overlay per robot (G2 OmniPicker, G1, ARX-One, Agilex, CTEK 90d finemanip, CTEK 90d wbc arms only
  and with base control, Wuji Isaac/libuipc/Newton/MuJoCo), from the same embodiment entries without deployment
  paths. Merge the overlay of the robot the official client routes (`robot_type`/`ee_type`) over the base file's
  `robocoliseum` section; the hosted agent does this with `--profiles` (required for the CTEK robots, whose
  `keep_overrides` would otherwise re-apply the base file's OmniPicker `contact_geometry`). The arms-only wbc
  profile (`--wbc-embodiment g2_crsb_90d_wbc`; the hosted default is the base-control profile) is
  the base-control profile without `chassis_control` and
  `chassis_engage_hold`.
- [`configs/robocoliseum-submission-s1.json`](../../configs/robocoliseum-submission-s1.json): Season I (G2
  OmniPicker boards), the v4.1 template minus `stage_budget`, `wait_until_check`, `evaluator_semantics_notes` and
  `evaluator_notes_g2_liftup`, with `features.sandbox_enabled: true`, model `gpt-6-astra`.

Removed from the p3m62 switch set: `stage_budget='official_step_limits'` (template), `stage_clock`,
`wait_until_check` (template), `evaluator_semantics_notes`, `evaluator_notes_g2_liftup` (template),
`evaluator_notes_season2` (+ `_version` v3), `evaluator_notes_season2_finemanip` (+ `_version` v2),
`task_mechanism_notes` (+ `_version` v5), `hang_grasp_hint`, `hang_thread_protocol`, `ink_overlap_note`. Kept:
`chunk_dispatch`, `hold_chunk_rows` 60, `finalize_episode_done` (not on libuipc), `dispatch_accounting`,
`keepalive_hold_gripper` commanded, `keepalive_notice` v2,
`forward_segments`, `inference_physics_note`, `program_run_libraries_note`, `s2_manipulation_guidance` v3
(compliant variant), `ack_grace_s` 5, `confirm_loop_head_stop`, `w34_profile` v4a, `ik_seeds` multi and
`ik_alternatives` (G2 arms), `contact_geometry` registered (OmniPicker), the CTEK 90d motion block and pinch point,
base control on the wbc robot, `s2_robot_notes_scope` all where the run had it. Deployment bindings stay unset or
local defaults: `sam_endpoint` (null), ports, `ik_sdk`, `codex_home`, `grasp_memory_dir` (the launcher passes a
fresh per-episode directory). Changed from p3m62: `keepalive_hold_s` 110 to 85 (libuipc 100 to 85, MuJoCo 45
unchanged), and the actor runs sandboxed; p3m62 ran unsandboxed.

The first Season II leaderboard submission ran this configuration in hosted mode. Its wbc sessions ran without base
control, which is now the hosted default; the scores are in
[Results (Season II)](../development/robocoliseum.md#results-season-ii).

## Hosted operation

These configurations are not by themselves a submission. What the hosted mode
(`auriga/apps/robocoliseum_hosted`) supplies, and what this mode leaves to it:

| Hosted requirement (official skills) | Where it is handled |
| :--- | :--- |
| Tunnel dial, warmup with an empty payload, `ready`, `queued`, `session_open`/`session_close`, `drain`, 30 s reconnect window, unsolicited pong every ~15 s against the 45 s read deadline (`challenge-run-agent` A.1-A.6) | hosted mode, through the official `tunnel_client.py` |
| One episode per platform session: the bridge ends with `g2_unexpected_new_episode` on a new `(task_name, episode_idx)` (`robot/backends/robocoliseum/protocol.py`) | hosted mode starts a fresh Auriga process, run directory and grasp-memory directory per session |
| Robot routing: the profile overlay must match the robot the client routes, or the bridge refuses with `g2_end_effector_mismatch` (fail-closed, the case is lost) | hosted mode selects the overlay (`--profiles` merges this file's profile first) from `robot_type`/`ee_type` and runtime fields |
| `host 127.0.0.1` / `port 8999` (local simulator binding) | replaced per episode by hosted mode with its own loopback port |
| 120 s per answer including transfer | this mode bounds `keepalive_hold_s` (85 s); hosted mode additionally asks for the keepalive hold at its answer budget and clamps `keepalive_hold_s` to it |
| The official route relay (`route_inference.py`) keeps one backend WebSocket across sessions, sends a fixture under `__route_probe__` before the first session and waits at most `response_timeout` (default 90 s) | not used: a plain CoRobot endpoint behind that relay would take the probe as the first episode. hosted mode replaces the relay |
| Actor file access on the hosted agent machine | the sandbox (a host that passes its requirements above), or `--host-file-guard` with a pruned episode tree and a stripped native root |

Hosted mode has not run against a robocoliseum.ai job.

## Local score estimation

The local RC2 runner (`rc2_smoke.py` with lane workers reading a `jobs.jsonl`; an operator-side tool, not part of
this repository) can run compliant episodes without any change to its files. What a job needs:

- `overrides` (passed as `RC2_RC_OVERRIDES`, merged into the template case's `robocoliseum` section before the
  `embodiments.d` entry): the output of `scripts/rc2_submission_overrides.py` for the job's coverage short name. It
  is the submission base section plus the robot's profile from `configs/robocoliseum-submission-s2-profiles.json`
  without deployment paths, the off value of every forbidden option (the Level-C template turns `stage_budget`,
  `wait_until_check` and the Season I notes on), `submission_compliance: true` and the waiver
  `submission_allow_unsandboxed_actor: true` (the template's actor is unsandboxed; `features` cannot be overridden
  through `RC2_RC_OVERRIDES`). `--jobs --batch <b> --rev <rev> --worktree <wt> [--route primary]` prints whole job
  lines; `--embodiments-dir <the runner's embodiments.d> --summary` reports keys an entry overrides.
- `model`: `gpt-6.2-astra` (the submission config's model; the runner otherwise uses the template's `gpt-6-astra`).
- `keepalive_s`: the overrides' `keepalive_hold_s` (85, Rubik 45); the overrides win anyway, `smoke.json` records
  the argument for the two legacy G2 entries.
- A fresh grasp-memory directory per episode: the runner's `policy_command` already passes `<run>/memory`; a
  non-empty directory is refused (`submission_compliance_requires_fresh_grasp_memory`).
- `rev`/`worktree`: an Auriga revision that has these options (a frozen worktree of this branch).
- The template's `model.native_memories` is `false` and its `run.task_notes` null, as compliance requires.

Blocked as the runner stands: the libuipc and Newton entries set `keepalive_hold_s` 100 and 110 after the overrides,
and that key is not in their `keep_overrides`, so a compliant launch fails with
`submission_compliance_keepalive_hold_s_above:85` (the script exits 2 and names them). They need an entry copy with
85 (an operator change to the runner's `embodiments.d`, not made here) or stay out of the compliant batch.

## Validation

- `tests/test_robocoliseum_submission_compliance.py`: each forbidden option is rejected by name and all violations
  are listed together; launcher task notes are rejected (also archived ones on resume); the sandbox and
  native-memories requirements and the keepalive bound are enforced and every shipped profile is within it; a
  non-empty grasp-memory directory is refused; the shipped configurations and all eleven profiles load; a
  compliant runner template never reads `problems.json`; the compliant text variants differ from the defaults only
  by the removed sentences; and every task name of the identity gate (the 50 Season II tasks in 66 spellings plus a
  Season I control) renders, under the base configuration (its `features` and `model` sections as shipped) and
  under its own robot's profile (native Wuji runtimes: their robot note), without any forbidden substring in the
  prompt, developer instructions, tool definitions or the `robot_capabilities detail='full'` read; Season I task
  names render under the Season I configuration; the two auxiliary model calls (self-briefing, evidence agent) carry
  none of them. The forbidden list is built from this inventory: slices of
  every class (c) note text in the modules above, the removed sentences, and the step-budget and cadence vocabulary
  (`StepOut`, `stage_step_limits`, `next_check_step`, `stage_mark`, `task_check_interval_native_steps`,
  `consecutive checks`, `problems.json`, ...). A negative control checks that the non-compliant final configurations
  render many of them.
- `tests/test_robocoliseum_submission_host_guard.py`: the file-access options and their exclusivity, every guard
  group on temporary host layouts (stripped and full Genie trees, asset releases, unreadable modes, configured paths,
  other Auriga trees, persistent memory, bounded discovery), the Workbench record and refusal, the blocked-import
  render and the pruned-tree export; `tests/test_rc2_submission_overrides.py`: `scripts/rc2_submission_overrides.py`
  under the runner's merge order.
- `scripts/s2_identity_render.py`: the default-off gate (528 renders) stays identical to the base revision.
