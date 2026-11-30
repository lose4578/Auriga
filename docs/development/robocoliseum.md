# RoboColiseum integration

The G2 backend consumes official CoRobot requests. GenieSim owns the simulator,
task progression and scores; Auriga supplies policy replies through the same
Harness admission boundary used by actor and program tools. The current work
is a new implementation on Auriga 0.2, informed by an earlier internal attempt.

## Environment and launch ownership

Use the pinned `Auriga` Miniforge environment. The G2 arm solver is an external
native prerequisite: the `ik_solver` CPython 3.12 wheel and `IK-SDK` directory
from the frozen GenieSim source. Its IK-only URDF does not certify gripper or scoop contact geometry. It is never downloaded during import.
Configure `backend.environment=robocoliseum`, `backend.robot_model_id=G2_omnipicker`,
`robocoliseum.ik_sdk`, and the per-case bridge host/port. The native Isaac
interpreter and assets remain separate from the Harness interpreter.

[configs/robocoliseum.json](../../configs/robocoliseum.json) selects Astra high,
no model completion cap and no episode wall budget. It explicitly selects the
[pose-goal IK objective](../../third_party/robocoliseum/README.md). The solver
still checks joint limits and FK residuals. Set `robocoliseum.sam_endpoint` to
the separately provisioned SAM3.1 `/segment` service for object measurements;
the public tool reports unavailable when the service or formal geometry is absent.

The experiment runner creates a private configuration and empty memory for every
case. It starts the policy listener, then the official native process, and owns
both lifecycles. Long native/model runs must be submitted through
`auriga.apps.evaluation.queue`; see the [comparison guide](robocoliseum-comparison.md).
The explicit deployment condition is `pause_physics_during_inference=true`.
This differs from current Genie defaults and must be verified in native evidence.

### Backend facts

The RoboColiseum `RobotBackend` ([`backend.py`](../../auriga/robot/backends/robocoliseum/backend.py)) declares
the facts that shared modules read through [`factory.py`](../../auriga/robot/backends/factory.py) instead of
comparing `backend.environment`. RoboDojo and RoboCasa declare their own startup facts (`benchmark_name`,
`arx_operation_notes`, `public_task_rules`, `native_failures`, `actor_harness_source`) and none of the others,
which keep their RoboDojo defaults, so their runs are unchanged by them.

| Fact | RoboColiseum value | Effect |
| --- | --- | --- |
| `actor_harness_source`, `actor_harness_source_files` | `True`; the four G2 files `runtime/actions/robocoliseum.py`, `robot/backends/robocoliseum/contract.py`, `robot/backends/robocoliseum/kinematics.py`, `perception/depth/segmented_surface.py` | The actor's `/harness` snapshot is `actor_source.published_files("robocoliseum")`: the shared `actor_source.SOURCE_FILES` followed by these files. Below, "published" means this list. |
| `run_provenance` | `("robocoliseum_runtime", "robocoliseum-native-v1")` | The manifest's `data_origin` and `runtime_protocol`. The episode summary's `runtime_protocol` is the same value (`ff2208d` wrote `robodojo-native-v1` there). The capabilities still name the CoRobot wire protocol. |
| `native_terminal_authority` | `"robodojo_environment"` | The copy of the ended native terminal in the episode summary carries `authority="robodojo_environment"` when the bridge's terminal names none, so scoring attributes the episode end as `ff2208d` and the Season II archives did. |
| `model_budget_frozen_before_requests` | `True` | A Codex run records its model-request ledger before the first request, so a zero-call resume keeps the budget it started with. |
| `per_robot_frames` | `True` | Each robot reports its own calibrated frame (RoboDojo `env_origin`, G2 `base_link`), so `geometry_query` and `depth_query` publish the per-robot-frame texts. Other environments get the `env_origin` texts. |
| `relay_transport_evidence`, `relay_pinned_status_retry` | `True`, `True` | The Codex relay sends one POST per counted attempt with private transport diagnostics, and keeps the pinned status classifier's retry verdict for provider configuration errors. |
| `native_count_after_unconfirmed` | `"unknown"` | After an unconfirmed dispatch or stop, `Harness.execute` reports the native step count as unknown. |
| `benchmark_name`, `arx_operation_notes`, `public_task_rules`, `native_failures` | `"RoboColiseum"`, `True`, `False`, `(GPU_OOM,)` | Workbench startup facts and the retryable native failure. |

`robot/model/geometry.py` is byte-identical to the Season II tree `ff2208d`, so every geometry result's
`implementation_digest` (the file's sha256) and `build_scene` `builder_digest` match that tree. The
`env_origin` geometry help of RoboDojo and RoboCasa runs is produced in `runtime/tools/handlers.geometry_query`
from the owner's reply. Settings that belong to RoboColiseum (`robocoliseum.geometry_contract`,
`robocoliseum.contact_geometry`) are still checked against `backend.environment`.

## Observation and motion contracts

`robot_observe` publishes three RGB cameras, measured arm/waist/head state and
available official depth/calibration. RGB/depth/calibration snapshot identities
are checked. `capture_id` identifies a formal request bundle, never a fabricated
Isaac tick; unavailable physics time remains null. Withheld or mismatched camera
geometry remains unavailable, while RGB and arm control remain usable.

`robot_action` keeps preview/direct/execute/inspect modes and the existing
program approval flow. Its G2 schema comes from the backend contract. Pass a
CoRobot `command`, or `stages` containing moves, joint targets and gripper
operations. A sequence uses one arm coordinate kind; dependent manipulation
can use `program_run` with observation-based branches between sequences.

- Positions are metres in `base_link`; EEF orientations are unit xyzw
  quaternions at the native flange. Joint targets are radians, seven per arm.
- Gripper commands are signed native radians: -0.785 open, 0 closed. Measurements
  remain measured radians; no uncalibrated aperture in metres is invented.
- `grasp_position_m` requires an explicit `tool_offset_local_m`, a verified
  flange-to-selected-contact vector. The orientation rotates this offset once.
  Published G2 references disagree on contact offsets; a scoop requires its own
  geometry and does not inherit a parallel-jaw offset.
- `hold_steps` explicitly repeats a target. A jaw command on a move is applied
  during the movement; a following gripper stage applies it after arrival.
- Position, orientation and joint tolerances, maximum joint increment and IK
  iteration count have documented public controls. Preview reports effective
  settings and the exact joint sequence. Collision checking is unavailable.

Preview moves nothing. Execution consumes the reviewed route without another IK
solve, waits for the next formal request to confirm each control row, and checks
measured residuals. An old plan cannot execute after its observation changes.
Replaying a consumed plan returns its stored receipt. Disconnects and missing
acknowledgements retain unknown/partial execution and forbid automatic replay.

An action deadline or cancellation while a row is on the wire still makes the
action unknown and closes motion admission, but it no longer fails the native
session: the bridge only late-acknowledges that row privately. When the policy
stops before the official terminal request (unknown or blocked action, runtime
guard, final answer, model budget), the gateway stops the actor and then answers
every remaining native request with one frozen hold row (last dispatched arm and
gripper targets; waist/head omitted) until `episode_done`. The episode then ends
and is scored by the official evaluator, like the baselines. The policy summary
adds `termination_detail` and `terminal_hold` only in that case and keeps the
policy's own `termination_reason`. Evaluator-blind bounds are SIGTERM,
1800 s without native traffic, and `robocoliseum.terminal_hold_max_rows`
(default 20000 rows). Hitting a bound gives the existing unscored infrastructure
outcome. Shutdown, GPU OOM and disconnect or protocol faults never hold. Nor do
infrastructure stops (runtime inactivity, or a Codex turn that failed outside
the model budget): they keep the gateway exit and the unscored
`policy_exited_before_native_terminal` outcome, and the summary records
`terminal_hold.skipped_reason`.

Four `robocoliseum` switches change deadline handling; all default to the
behaviour above. `ack_grace_s` (default 0) waits that many seconds past the
deadline for the request that confirms the row on the wire, dispatching nothing
new. A confirmation inside the grace ends the action as confirmed
`partial`/`execution_deadline` with exact row counts, and admission stays open.
A confirmation after the grace is still unknown and closes admission.
`confirm_loop_head_stop` (default false) records a deadline reached between rows
as a confirmed `stopped`/`execution_deadline` when no row is pending or on the
wire and the native loop is blocked on an open request (physics paused during
inference). These two are not model-visible. `execute_timeout` (`ignore`
default, `apply`, `reject`) decides whether `timeout_s` on `robot_action`
execute replaces the previewed plan's deadline, is rejected unless it equals
it, or is ignored. The 300 s capability bound and program admission still
apply. `default_timeout_policy=rows` makes an omitted `timeout_s` equal to the
planned native rows (settling allowance included) times `timeout_s_per_row`
(default 3.0 s), clamped to 60–300 s. Programs pass their remaining time as the
cap. Preview then reports `estimated_wall_s` (rows × per-row allowance,
unclamped). Both are model-visible through the `timeout_s` description.

### Default-off motion switches (W3)

Four `robocoliseum` switches add motion options to G2 `robot_action`. They live
in `auriga/robot/backends/robocoliseum/motion_extensions.py`, which is not published
(`actor_source.published_files("robocoliseum")`): the model learns them only from the tool schema
when a switch is on. With every switch at its default the schema, previews and
receipts are byte-identical to the previous behaviour (W5 replay gate below).

The published `runtime/actions/robocoliseum.py` is model-readable, so its text
changes even with the switches off. Its edit is a `_motion_extensions(rc)`
helper that imports `motion_extensions` lazily and returns `None` while all four
switches are off, plus the schema hook, the `prepare` call, the
`motion_extension` field and the `retain` call, each skipped when the helper
returns `None`. The lazy import matters: the actor's read-only snapshot does not
contain `motion_extensions.py`, and a module-level import would make
`import auriga.runtime.actions.robocoliseum` fail inside the sandbox even with
the switches off (`tests/test_robocoliseum_motion_extensions.py`
`ActorSandboxImportTests` imports the published module from a real snapshot
under `python -I`). `contract.py` and `kinematics.py` are unchanged.

Model-visible data carries only what the call uses. `prepare` returns an
extension only when the call sets a non-default option (plus the stage row map
the alternatives search needs), so a call that uses none of the options
produces the same action, preview and replies as with the switch off. After the
preview, `retain` keeps on the stored action only what execution needs
(`eef_reference`, the line settings and `native_rows_per_target_row`).

- **`ik_seeds=multi`** adds `ik_seeds` (`multi` default, `single` opts out per
  call). Each EEF target is first solved from the chain seed, exactly as
  before. Only when that result is not admissible (native joint limits plus the
  request's own position and orientation tolerances) is it re-solved from
  `measured` (joints at preview), `episode_start` (joints of the first
  observation) and `joint_limit_center` (centre of every native joint range),
  skipping exact duplicates. The chosen solution is, in order: admissible;
  inside the joint limits; every joint in the principal branch [-π, π]
  (AGENTS.md §7); smallest residual normalised by the request's tolerances;
  smallest maximum joint change from the chain seed; earlier seed. A target the
  chain seed admits keeps its solution, so the principal-branch preference
  applies only among rescue candidates. Previews add `ik_seeding`:
  `rows_from_alternate_seed` (with `max_joint_change_rad` and
  `principal_branch`, and `requested_row` under `path=line`),
  `refused_after_seeds` and `ik_target_solves`. IK does not check collisions,
  and the schema says a large joint change is a large joint-space swing to
  review. Alternate seeds, the alternatives search and the FK checks run on a
  separate vendor solver instance and the plan's own rows on the primary one, as
  a precaution: the vendor solver object is reused across calls and whether it
  keeps state is unverified.
- **`ik_alternatives`** adds `max_alternatives` (0–4, default 4) and the
  per-call search values `alternative_z_offsets_m`, `alternative_tilt_deg`,
  `alternative_yaw_deg` (each 1–8 non-zero values within ±0.5 m / ±90° / ±180°;
  defaults from `ik_alternative_*`, printed in the schema; they require
  `max_alternatives > 0`). On an IK refusal the preview's `alternatives` lists,
  for each refused arm of the first refused row, the first reachable value of
  each family in order: `base_z_offset_m`, `tilt_about_flange_x_deg`,
  `tilt_about_flange_y_deg`, `yaw_about_frame_z_deg`. Rotations turn about the
  target point (the gripper centre when `eef_reference=gripper_center`), so a
  reported pose keeps that point. "Reachable" uses the request's own tolerances
  and joint limits; entries carry their IK residuals, and `searched` records
  `max_alternatives`, the values, `candidate_poses` and `ik_target_solves`
  (every IK solve, including the seeded retries under `ik_seeds=multi`).
  Nothing moves and nothing is executed automatically. Stage requests add the
  stage index; an idle arm that keeps its measured pose is reported as
  `retained_idle_arm_pose`. Waist changes are not searched: an EEF action
  cannot move the waist (`g2_eef_with_moving_waist_requires_separate_action`)
  and predicting the arm base after a waist move needs the waist-chain FK,
  which this backend does not compute; the model can still preview a separate
  waist command.
- **`gripper_center_reference`** adds `eef_reference` (`flange` default,
  `gripper_center`). With `gripper_center`, every EEF_ABS command row and every
  move stage's `position_m` names `gripper_{l,r}_center_link`, converted once,
  before IK: `flange = target − R(q)·[0, 0, gripper_center_offset_m]`. The
  schema describes the point physically only (offset along flange +z, flange
  orientation); it says nothing about evaluator checks, which differ by task
  family, or about where the number comes from. Developer provenance: the
  default 0.14845 m comes from the runtime robot USD
  (`assets-full-v3/robot/G2_omnipicker/robot_fix.usda`: 5.37 mm
  `idx51/idx91_ee_*_joint` spacer plus 143.08 mm gripper base to centre),
  matched by the USD-derived `geniesim_teleop/.../G2_omnipicker_from_usd.urdf`
  (`xyz 0 0 0.00537`, then `0 0 0.14308`, the ±90° z rotations cancel, so the
  centre has the flange orientation). The shipped benchmark
  `G2_omnipicker.urdf` omits the spacer (0.14308 m) and PyRUA rounds that to
  0.143 m. Native check (model-free `native_validation` case,
  `g2op_if_pick_block_color` scene 17, branch `native-checks` 883bad9): the Fabric world poses of
  `<robot>/gripper_{l,r}_center_link` in `<robot>/arm_{l,r}_end_link` give
  `[0, 0, 0.148450] m` on both arms over all 421 native observations of the
  joint/EEF probe and the terminal hold (z 0.1484500 ± 5e-8 m, |x|,|y| ≤ 1.1e-7 m,
  relative rotation ≤ 2e-5°; stage 1 m per unit), and the formal FK `end_pose`
  matches the simulator end link within 0.34 µm / 6e-5°. So 0.14845 m is the
  running simulator's value; 0.14308 m (shipped URDF) is 5.37 mm short. The
  readback (`read_tcp_links`, `gripper_center_offset` acceptance check) runs only
  for `native_validation` cases. Tolerances, IK
  admission and `endpoint_residuals` still bound the flange; the preview's
  `eef_reference` adds `planned_reference_point_residuals` (FK of the last
  row's joint target at the gripper centre; null with a reason without FK) and
  execution adds the measured `reference_point_residuals`. It cannot be
  combined with `grasp_position_m`.
- **`cartesian_line_path`** adds `path` (`joint` default, `line`),
  `line_max_step_m`, `line_max_step_rad` and `line_max_deviation_m`. `line`
  moves the reference point along straight segments (measured pose to the first
  row, then row to row) with the orientation slerped, through waypoints at most
  that far apart and turned. Both arms share each row's waypoint count. The
  waypoints are target rows: each must pass IK admission, joints between them
  use `max_joint_step_rad`, and they count toward the 256-row horizon
  (`line_waypoints_exceed_256`). `preview.rows` and `ik_seeding` row numbers
  count waypoint rows (`line_path.waypoints_per_row` maps them back) while
  `alternatives.row` is the requested row. The planned FK of every compiled
  native row must stay within `line_max_deviation_m` (default: the request's
  `position_tolerance_m`) of its own row's segment, or the preview is refused
  with `line_deviation_exceeds_line_max_deviation_m`. `preview.line_path`
  reports `max_deviation_m`, the planned deviation (null with a reason when the
  kinematic model has no FK) and `native_rows_per_target_row`; the execution
  receipt's `line_tracking` reports the measured maximum distance of each
  sample from the segment of the row being executed (settling rows belong to
  the last segment), the same per-row rule as the planned value. An unreachable
  intermediate waypoint is reported as `line_waypoint_unreachable` without
  alternatives. PyRUA's further fallbacks (re-arranging the joints before a
  line, accepting a joint swing near the line) are not implemented.

Options for these switches are accepted only when creating a plan (`preview`
or `direct`); on `execute`/`inspect` they are rejected
(`g2_motion_options_apply_only_when_creating_a_plan`) rather than ignored.

Each switch is a separate experimental condition and is not merged with
others; all four change the tool catalogue (`ik_seeds=multi` adds `ik_seeds`)
and their previews and receipts. Replay proves only switch-off identity, so any
gain needs live dev-set runs.

### Gripper until-still and check waits (W3, default off)

Two model-visible `robocoliseum` switches, each its own experimental condition.
With both off the tool catalogue, replies, receipts and rows are unchanged
(replay-gated, see [G2 Replay](g2-tool-replay.md)). The logic lives in
`auriga/robot/backends/robocoliseum/gripper_still.py` and `check_wait.py`, which
are not in the actor-readable source snapshot.

One exception to identity with both switches off: the actor-readable snapshot
contains the source text of `auriga/runtime/actions/robocoliseum.py` and
`auriga/runtime/tools/builtins.py`, and that text now shows the switch-gated
hooks (`gripper_until_still`, `extend_stage_schema`, `lower_stages`,
`bind_segments`, `check_hold_reserve_rows`, `check_wait.wait_definition`). The
published `robocoliseum.py` imports the unpublished modules only inside those
switch-gated branches, so it still imports from the snapshot with the switches
off (`tests/test_robocoliseum_gripper_wait.py` checks this). Replay cannot see
this difference because sandbox command output is played back; it lists both
files under `actor_source_changed_files`.

**Official check cadence.** Genie `PiEnv.step` increments `current_step` once
per applied row and runs the task checker when `current_step % 30 == 0`, before
applying that row (`benchmark/envs/pi_env.py:1036-1041`). One confirmed CoRobot
row is one `PiEnv.step`, so the confirmed-row counter the policy already
receives (`native_action_count`, shown to the model as `action_budget.native_steps_used`) is the native step counter (native logs: `STEP
120` after 120 rows, 121 requests). With `n` rows confirmed, the next check runs
inside step `30*(n//30+1)`, sees the state after the preceding row, and has run
once that row is confirmed. Holding for `k` checks costs `30*(n//30+k)-n` rows.

**`wait_until_check`** adds `checks` (1–8) to `robot_wait`, exclusive with
`native_steps` (then no longer required). The backend computes the rows from
the confirmed-row counter when the wait is compiled and rejects it before
motion (`g2_check_wait_counter_changed`) if the counter moved before dispatch.
The hold itself is the ordinary `robot_wait` row. The receipt `check_wait`
reports `start_native_step`, `check_native_steps`, `target_native_step`,
`planned_rows`, `rows_waited`, `end_native_step` and `checks_completed`; an
episode end or an unknown row leaves the counts as measured.

**`gripper_until_still`** adds an `until_still` object to `robot_action`
gripper stages (instead of `hold_steps`). The stage is planned as `max_rows`
identical rows, and execution leaves it after the first confirmed row at or
after `min_rows` in which this arm's measured jaw moved less than
`still_tolerance_rad` since the previous confirmed row. The remaining rows of
that stage are skipped, and the next stage starts from the same arm target.
Every row of the plan counts toward the 256-row horizon, and only executed rows
consume the task budget. Per-row dispatch, acknowledgement, deadline, settling and final
residual rules are those of the ordinary execution loop. Check-hold rows
(below) hold the stage target and, like `robot_wait`, do not stop on joint
error. The receipt `gripper_until_still` lists one typed entry per stage:

| Field | Meaning |
| --- | --- |
| `verdict` | `holding` (still, closing command, stopped at least `holding_min_gap_rad` and at most `holding_max_gap_rad` short of the target), `empty` (still, closing, gap below `holding_min_gap_rad`) or `unknown` |
| `verdict_reason` | `jaw_still_moving_at_max_rows`, `not_a_closing_command`, `gap_above_holding_max_gap_rad`, `stage_interrupted`, `jaw_measurement_unavailable`, or the holding/empty reason |
| `commanded_rad`, `measured_before_rad`, `measured_rad`, `gap_rad` | Native gripper radians (-0.785 open, 0 closed); `gap_rad = commanded - measured` |
| `aperture_m` | Always null: G2 has no calibrated metric aperture |
| `rows_used`, `max_rows`, `still`, `last_row_change_rad` | Measured stage length and the last row-to-row jaw change |
| `effective` | The thresholds applied, as requested or defaulted |
| `check_hold` | After a `holding` verdict with `hold_checks_if_holding > 0`, the check-wait report of the hold; otherwise null |

| `until_still` field | Default | Meaning |
| --- | --- | --- |
| `max_rows` | 20 | Maximum rows, 2–256. PyRUA-Lean measured an empty full G2 close settling after about 16 rows (`robocoliseum_tools.py:74-84`). |
| `min_rows` | 2 | Rows always executed before stillness may end the stage. |
| `still_tolerance_rad` | 0.005 | Row-to-row jaw change below which the jaw counts as still (PyRUA `GRIP_STILL`). |
| `holding_min_gap_rad` | 0.05 | Minimum gap short of the target for `holding` (PyRUA `HOLD_MIN_GAP`). Lower it for thin walls, stems or cloth. |
| `holding_max_gap_rad` | null | Optional upper gap bound for `holding`; a larger gap is `unknown`. |
| `stop_unless_holding` | false | Stop before any later row unless the verdict is `holding` (`partial`/`gripper_not_holding`). |
| `hold_checks_if_holding` | 0 | After `holding`, hold the stage target until this many further official checks have run (0–8). This is the PyRUA `grip()` + `hold_until_check` order, but the model chooses it. It reserves 30 rows per check in the horizon. |

The verdict is a jaw-position measurement, never contact truth or task success.
Preview reports the bound segments (`gripper_until_still` with native row
ranges) and `check_hold_reserve_rows`. Under `default_timeout_policy=rows` the
reserve counts toward the default deadline. Tests:
`tests/test_robocoliseum_gripper_wait.py` (run with `PYTHONPATH=tests`, because
it imports the sibling `test_robocoliseum_backend`/`_protocol` fakes by bare
name, as those files already do).

**Enabling several W3 switches together.** Each switch is its own condition, but
the code supports combining them in one config; three places where two switches
meet one request are handled explicitly and pinned by
`tests/test_robocoliseum_w3w4_integration.py`:

- With `ik_alternatives`, the stage row map that names the `stage` of a refused
  row counts an `until_still` stage as its `max_rows` requested rows (the rows
  `gripper_until_still` plans), not as one row.
- With `path=line`, preview rows are waypoint rows; `bind_segments` groups them
  by `line_path.waypoints_per_row` before mapping an `until_still` segment to
  compiled native rows, so the segment covers exactly the rows that carry its
  jaw target.
- The until-still execution loop also appends the motion receipts
  (`eef_reference`, `reference_point_residuals`, `line_tracking`) when the plan
  kept a `motion_extension`, as the ordinary loop does.

`robot_wait` is an explicit physical action. `object_table` sends only saved RGB
and model-selected phrases to SAM, lifts valid mask depth into the calibrated
frame, and returns visible-surface measurements. It does not choose task objects,
read simulator object poses, acquire new frames or advance physics.

### Base-contract switches (v4b, default off)

Three `robocoliseum` switches repair the G2 base contract that every condition
sees. All are model-visible, separate conditions, off by default; v4b turns all
three on. `urdf_on_request` was split from `tcp_contract` in review so that the
TCP fix and the ~65 kB context cut can be attributed separately: a v4b result
measures both factors together unless an arm turns only one on. The logic lives in `auriga/robot/backends/robocoliseum/base_contract.py`,
which is not published (`actor_source.published_files("robocoliseum")`). The published callers change only
by lazily imported, switch-gated hooks: `runtime/tools/builtins.py` passes each
G2 tool definition through `base_contract.rewrite_definition` (one `if`),
`runtime/tools/handlers.py` relabels `geometry_query` help/batch/failed-result
frames, and `runtime/actions/robocoliseum.py` rewrites two stage descriptions.
The switches leave `robot/model/geometry.py` untouched: its sha256 is the
`implementation_digest` of every geometry result, so any edit there would change
replies with the switches off ([Backend facts](#backend-facts)). The unpublished `backend.py`,
`perception/depth/depth_geometry.py` and `depth_runtime.py` carry the rest.

- **`tcp_contract`: one TCP value.** v3 showed two conflicting TCPs: the URDF
  inlined at thread start (`idx52_gripper_l_center_joint`/`idx92_..._r_...`,
  z 0.14308 m from `gripper_*_base_link`, which that URDF places on the flange)
  and the natively measured 0.14845 m (native check above), while
  `geometry_scope` said the gripper geometry was not calibrated; 42/154 v3 cases
  typed 0.14308 and none 0.14845. With the switch on:
  - every `robot_information` record (`default`, `kinematics`, `control`,
    `all`) gains `tcp` (`tool_offset_local_m=[0, 0, gripper_center_offset_m]`,
    flange axes, flange orientation; no provenance text, which stays in
    configuration.md), and `geometry_scope` states the TCP and that finger/scoop
    surfaces and collision geometry are not modelled;
  - a record that carries the URDF (`default`, `all`, `urdf`) gets `urdf_note`,
    computed from the URDF's own centre joints; a record that carries the parsed
    joint tree (`kinematics`, `all`) gets `robot_model_note`, computed from its
    `T_parent_joint` rows. Both say the centre joints (z 0.14308 m) omit the
    mounted 5.37 mm spacer and are not the TCP, so FK to
    `gripper_*_center_link` from either source is flagged. The URDF stays inline
    at thread start, now followed by `urdf_note`;
  - the G2 `robot_information` description states the TCP; the
    `robot_action` `grasp_position_m` description names the TCP and
    `tool_offset_local_m` gives `[0, 0, 0.14845]` (a fingertip or another tool
    point still needs its own verified offset).
  The value is the existing `gripper_center_offset_m`, so `eef_reference`
  (`gripper_center_reference`) and this contract can never disagree; the
  catalogue then contains no other 0.14x number (the 0.14308 values that remain
  in robot_information replies are each annotated). Nothing is converted
  implicitly: `grasp_position_m` still requires the explicit offset.
- **`urdf_on_request`: the URDF only on request.** The `default` record no
  longer carries `urdf` (about 65 kB, roughly 16k tokens per thread), so
  `robot_information_text` at thread start no longer prints `Robot URDF`; it
  says `section='urdf'` returns it. The new `urdf` section (and `all`) returns
  the URDF text, with `urdf_note` when `tcp_contract` is on. The G2
  `robot_information` description lists the section. On VendorKinematics the
  default record then carries neither the URDF nor the joint tree, so joint
  limits are not in context until requested; this is a context and information
  change, kept separate from the TCP fix.
- **`geometry_contract`: geometry/depth contract fixes.**
  - `geometry_query` `kind='help'` returned `frame_id: null`; the output contract
    requires a string, so every help call fails with
    `output_contract_error`/`result_schema_mismatch` (3/3 help calls in the 12
    replayed recordings; the v3-wide count was not verified; it is also the
    RoboDojo behaviour, which this G2 switch does not change). On, help
    returns the calibration frame (`base_link`) and its `common` and
    `relative_coordinates` texts lose the ARX/env_origin alternatives.
  - Batch results (`queries=[...]`) reported a fixed `frame_id: env_origin`. On,
    the batch carries the single frame of its sub-results (the calibration frame
    when none reports one); when sub-results use different frames the batch says
    `frame_id='mixed'` and each `batch_results` item carries its own
    `frame_id` (items carry no frame otherwise). A single result that failed before its camera was resolved
    (`value: null`) keeps the owner's generic `env_origin` default when off; on,
    it is labelled with the calibration frame. Resolved results always keep the
    frame the geometry owner reported.
  - G2 tool texts: `geometry_query`, `depth_query` and the camera examples of
    `robot_observe`, `history_view_observation` and `vision_compare` are
    rewritten by a fixed phrase table (ARX-only candidate fields say
    "unsupported on G2", `env_origin` becomes `base_link`, `link6/flange`
    becomes the native flange, `cam_head`/`cam_right_wrist` become
    `head`/`hand_right`, the `depth_query` `frame_id` enum is `["base_link"]`).
    The input field guide is regenerated from the rewritten schema with the same
    `_with_input_guide`, never patched as text. `robot_contact_overlay` (ARX-only,
    never called in v3) is left as it is; removing it from the G2 catalogue is a
    separate decision.
  - `depth_points` neighbourhood spread. A pixel was rejected
    (`mixed_depth_boundary_or_invalid_neighbours`, 501 rejections in v3) when
    the optical-z range of its (2·`radius_px`+1)² neighbourhood exceeded a fixed
    15 mm that no request could see or change. On, `depth_points` accepts
    `max_depth_spread_m` (metres, 0.0005–0.15, default 0.015, the previous value;
    one schema entry in `REQUEST_PARAMETERS` owns the default and bounds) and
    reports the applied `quality.radius_px` and `quality.max_depth_spread_m`;
    rejected pixels still report their measured `depth_spread_m`. Off, the field
    is rejected (`unsupported_depth_query_fields`) exactly as before. Depth help
    lists both parameters. Other kinds (`compare_regions` seeds) keep 15 mm.

Tests: `tests/test_robocoliseum_base_contract.py` (run with `PYTHONPATH=tests`):
switch-off never calls the rewrite, help still fails the contract and the URDF
is inline; guide regeneration is the identity on every unmodified G2 tool; the
TCP record (no provenance field), the inline annotated URDF under `tcp_contract`
alone, the `robot_model_note` on a joint tree parsed by the real URDF parser,
`urdf_on_request` alone (no TCP) and with `tcp_contract`, a single 0.14x value
in the catalogue, and the planned flange `z = target − 0.14845`; help is
schema-valid, batch and failed results carry `base_link`, a mixed-frame batch
says `mixed` with per-item frames, no forbidden word remains in the
rewritten tools, the depth schema, and a 10 mm/pixel depth ramp that the default
rejects and `max_depth_spread_m=0.025` accepts.

**Replay gate** (operator host, CPU only, write guard active; driver and
tree `v4b-contract` b278626; the 12 v2 Level A recordings of the replay case
list):

- **Baseline.** The 48603cc tree replayed with this driver matches the older
  `w3w4-3f261c8/base48` receipts on every model-facing stream (`tool_replies`,
  `codex_sent`, `actions`, `rows`, `row_flags`, `deadline_check`, `egress`) for
  12/12 cases. Only `storage_encoding` and the `request_reconstruction`/
  `substituted_frames` facts differ: the recordings were pruned to
  `exposed_only` after base48 (W2 retro prune), so elided progress frames are now
  rebuilt from retained bytes; the tree read 0 substituted frames. The fresh
  base receipts are therefore the comparison baseline.
- **Switches off.** `compare base off`: identical (all 8 streams, no integrity
  difference, write-protected) on 12/12.
- **`tcp_contract` on** (12/12 detected): only `thread/start` (and the derived
  `egress`) changes; tool replies, actions and rows are identical (no recorded
  call reads `robot_information`). Developer instructions shrink from about
  83.8k to 19.0k characters (the inline URDF), `robot_action` and
  `robot_information` change, and the thread start goes from two `0.14308` and
  no `0.14845` to no `0.14308` and five `0.14845`.
- **`geometry_contract` on** (11/12 detected in replies, 12/12 in the catalogue):
  `geometry_query`, `depth_query`, `robot_observe`, `history_view_observation`
  and `vision_compare` change; ARX/env_origin/cam_head counts in the catalogue
  drop from 23/40/18 to 3/2/4 (the rest is `robot_contact_overlay` and the
  `robot_action` "not ARX" disclaimers). All 3 recorded help calls turn from
  `result_schema_mismatch` into a valid `base_link` help; all 5 batch replies
  change their batch frame from `env_origin` to `base_link`; all 41 recorded
  `depth_points` replies differ only by `quality.radius_px` and
  `quality.max_depth_spread_m = 0.015` (values and accept/reject unchanged). No
  action or row changes, no open-loop stop. Both on together give the union.
- **Review round 2** (tree `cee86dc`, same driver, so the round-1 base receipts
  stay the baseline). The round-1 `tcp_contract` numbers above describe the
  old bundled switch, which is now `tcp_contract` + `urdf_on_request`.
  - Off vs base: identical on 12/12, write-protected.
  - `tcp_contract` alone: only `codex_sent`/`egress` change (12/12); the URDF
    stays inline with `urdf_note` (12/12), about +1.2k serialized characters
    per case; replies, actions and rows identical.
  - `urdf_on_request` alone: only `codex_sent`/`egress` change (12/12);
    `Robot URDF` and every 0.14308 leave the thread start, no TCP is stated.
  - Both: the thread start carries no 0.14308 and states 0.14845 (as round-1
    on-tcp, without the old provenance field).
  - `geometry_contract`: identical to the round-1 on-geom receipts on 12/12
    (every recorded batch is single-frame, so the `mixed` path never fires).
  - All three: the union; no action, row, row-flag or deadline difference.
  - The `robot_model_note` on the real G2 URDF (parsed by `VendorKinematics`)
    names `idx52_gripper_l_center_joint`/`idx92_gripper_r_center_joint`
    (z 0.14308 m, 5.37 mm spacer); no recorded call reads `kinematics`.
- Replay cannot score any of the switches: their effect is on what the model
  reads next, which needs live dev runs.

## Step budget and evaluator notes (model-visible conditions, default off)

Paths below are relative to `source/geniesim_benchmark/src/geniesim_benchmark`
at Genie Sim `1c925cde`.

**What the formal request carries.** `corobotpolicy.get_payload`
(`benchmark/policy/corobotpolicy.py:458-495`) sends images, robot state, the
prompt, optional segment texts and `episode_done`. It sends no step counter,
stage index or budget. Segment texts are stripped of checker and budget
metadata (`benchmark/instruction_segments.py:8-21`), and the live checker and
StepOut snapshot is documented as local-only, privileged scoring state
(`corobotpolicy.py:176-183`). `native_steps_limit` therefore stays null.

**`robocoliseum.stage_budget`** adds `action_budget.stage_budget` wherever the
budget already appears: the task budget line, observation `action_budget`,
receipt `action_budget` and `current_action_budget`. It also adds one paragraph
to the G2 developer instructions. With the switch off, the Workbench uses the
unchanged `Harness` class. With it on, it uses `StageBudgetHarness`
(`auriga/runtime/stage_budget_harness.py`), so `runtime/harness.py`, which the
actor sandbox publishes, is not edited.

- `checks` reports only facts the policy has. `native_steps_used` counts confirmed
  rows, and each row is one `PiEnv.step`, so it equals the native `current_step`.
  The checker runs while step `s` is applied, for `s % 30 == 0` and `s != 1`, and
  it judges the state after `s-1` rows (`benchmark/envs/pi_env.py:1036-1041`).
  The block holds `check_period_steps=30`, `last_check_step` and
  `next_check_step`. While `native_steps_used` is unknown (before the first
  confirmed row, or after an unknown action) both step fields are null.
- `official_step_limits` also reports `stage_step_limits`, for example
  `[200, 200]`, or `[{"limit_steps": 6000, "stages": [1500, 1500, 1500, 1500]}]`
  for a stage whose limit encloses budgeted sub-stages. These are the problem's
  StepOut limits (`plugins/ader/action/common_actions.py:770-796`), and they are
  not in the formal channel. The segment `step_out` values in `instructions.json`
  cannot stand in for them. Every pick and spatial G2 task lacks them, and they
  differ from the scored StepOut tree in `place_block_into_box`
  (`[400,400]` vs `[200,200,400]`), `sorting_packages`,
  `sorting_packages_continuous`, `stock_and_straighten_shelf` and
  `open_short_trash_can_and_throw_garbage_multi_robot`.
  - **Extraction.** The runner extracts the limits once at launch
    (`auriga/apps/robocoliseum/stage_limits.py`). It selects `problem{k+1}` with
    `k = instruction_index % len(instructions)`, as
    `plugins/ader/action/action_parsing.py:141-142` does. It keeps only the
    StepOut integers and their nesting, and refuses `ScoringByRobot` and
    `ScoreCheckers` problems. It also refuses tree shapes whose limits would
    not read as one sequential list: more than one budgeted child under
    `ActionSetWaitAll` (parallel) or under an `ActionSetWaitAny` without its own
    StepOut (alternatives), and any StepOut inside another node type such as
    `ActionSetWaitSome`. A `stage_step_limits` value already set in the
    template config refuses the launch, so every case's limits come from its
    own problem. It writes the result to
    `robocoliseum.stage_step_limits` in `policy-config.json`, and records the
    file, its sha256 and the problem key in `policy-launch.json`
    (`stage_step_limits_source`).
  - **Coverage.** At `1c925cde` every `g2op_if_*`, `g2op_spatial_*`,
    `g2op_manip_*` and `g2op_robust_*` problem extracts cleanly. All six
    `g2op_crsemb_*` sub-tasks use `ScoringByRobot`, so every crsemb case fails
    at launch in this mode. A manifest for this condition must therefore list
    only if/spatial/manip/robust cases; crsemb cases in it would be launch
    failures in the fixed denominator.
  - **Boundary.** The policy process never opens task or evaluator files. This
    mode does disclose static evaluator configuration that the official
    protocol withholds, so it is a separate experimental condition.
  - **Never reported.** The current stage index and its elapsed steps are live
    evaluator judgements. The instructions state the rule instead: stage 1
    starts at step 0, and each later stage starts at the check step where the
    previous one passed.
  - **Inherited counter caveat.** The block derives its step numbers from the
    existing `native_steps_used`. After a lost acknowledgement that counter is
    null; when it becomes known again from `confirmed_rows` it can be one row
    low, and `next_check_step` is then one step late. This counter is the
    unchanged base `Harness` accounting (published to the actor sandbox) and
    is not altered by this switch.

**`robocoliseum.evaluator_semantics_notes`** appends static notes to the G2 task
text, the slot where RoboDojo puts its public task rules, so the self-briefing
sees them as well. The notes live in
`auriga/robot/backends/robocoliseum/evaluator_notes.py`.

- **Families.** Notes are keyed by the preset track prefix: instruction
  (`g2op_if_*`, `g2op_robust_*`), `g2op_spatial_*` and `g2op_manip_*`. Other
  prefixes get no notes.
- **Contents.** Each family lists the checkers that its G2 problems use at the
  pinned revision: Follow, PickUpOnGripper and Upright for instruction tasks;
  MixedRules, RelativePosition, InBBox, Stack and Onfloor added for spatial
  tasks; Inside, InBBox, PushPull, RelativePosition, LiftUp, ActionSetWaitAll
  and VLM added for manip tasks. The cadence, stage, stage-start, StepOut,
  latch and score rules are common to all families. The header tells the model
  that the current task may use only some of the family's checkers.
- **Stage-start evaluations.** `ActionBase.start` runs `update(0.0)`
  (`common_actions.py:74-80`) and `ActionSetWaitAny.update` starts a child and
  then updates it (`:543-552`); `ActionList` updates the new stage once more
  with `delta > 0` (`:440-453`). A stage's checkers are therefore evaluated
  twice on the same state when stage 1 starts at step 0 and three times when a
  later stage starts in the check where the previous one passed. A note states
  this, so "two consecutive evaluations" (Inside, InBBox, Stack,
  RelativePosition) can be met within the starting check, and the VLM note
  gives the resulting judgement steps for the interval the only G2 VLM stage
  uses (`n = 10`: steps 240 or `T + 210`, then every 300).
- **Citations.** Every note's `path:lines` source and anchor text is kept in
  `NOTES` and checked by `tests/test_robocoliseum_evaluator_notes.py` against a
  Genie tree named by `AURIGA_GENIE_ROOT`. Citations are not sent to the model:
  the cited files are not in the actor sandbox, so they would be provenance
  metadata with no operational use.
- **Exclusions.** Notes name no objects, targets, regions, recipes or
  per-problem values. They do state the fixed checker constants that apply in
  every episode (0.02 m and 0.2 m for PickUpOnGripper, 0.05 m for
  RelativePosition, 0.3 m for Onfloor, the 15 deg and 0.05 m defaults of
  Upright and LiftUp), and the one VLM interval and MixedRules
  `check_interval` that all G2 problems of the family use at the pinned
  revision.

Two corrections to earlier plans:

- `straighten_object` is not VLM-judged. `eval_utils.py:89` lists `["VLM"]`, but
  the later duplicate key at `:97`, `["Follow", "Upright"]`, wins, and its
  problems use Upright. Among the G2 presets, only `scoop_popcorn` has a VLM
  stage.
- Onfloor (a fall within 0.3 m of the floor ends the episode) appears only in
  spatial problems (sort and stack tasks), never in manip ones.

Tests: `tests/test_robocoliseum_stage_budget.py` and
`tests/test_robocoliseum_evaluator_notes.py`. Off-state identity is shown by the
[G2 replay](g2-tool-replay.md) gate.

### Submission compliance (default off)

`robocoliseum.submission_compliance=true` makes a configuration content-compliant for hosted submissions: the
official route-inference protocol keeps checker requirements, task evaluation, live score progress and step budgets
out of inference requests. It rejects every option of this section (`stage_budget`, `stage_step_limits`,
`stage_clock`, `evaluator_semantics_notes` and its Season II sub-switches) and the other task-keyed or
checker-derived notes and cadence tools with `ConfigError('submission_compliance_forbids:<names>')`, renders the
remaining texts without their checker sentences, requires the actor sandbox (`features.sandbox_enabled`) or one
explicit alternative (`submission_host_guard`, the launch-time host-file guard; `submission_allow_unsandboxed_actor`,
the local-estimation waiver), no native memories and an empty per-episode grasp-memory directory, and bounds
`keepalive_hold_s` at 85 s. The hosted transport is [hosted mode](robocoliseum-hosted.md); the local RC2 runner
recipe is in the design page ("Local score estimation", `scripts/rc2_submission_overrides.py`). The classification of every text and the shipped `configs/robocoliseum-submission-s{1,2}.json` are in
[RoboColiseum Submission Compliance](../design/robocoliseum-submission-compliance.md).

## W3/W4 profile v4a (default off)

`robocoliseum.w34_profile` (`v3` default, `v4a`) selects the model-visible text
of the W3/W4 switches. `v3` is the behaviour documented above, byte for byte.
`v4a` is the trimmed profile from the W3/W4 switch audit: it changes only
features whose own switch is on, so `w34_profile=v4a` with every W3/W4 switch
off is identical to the default (replay gate below). The v4a condition is
`ik_seeds=multi`, `ik_alternatives`, `wait_until_check`,
`stage_budget=official_step_limits`, `evaluator_semantics_notes` and the W2
storage switches on, `gripper_until_still`, `cartesian_line_path` and
`gripper_center_reference` off (they stay in the code, default off), and
`w34_profile=v4a`. No published file (`actor_source.published_files("robocoliseum")`) changes:
the edits are in `motion_extensions.py`, `check_wait.py`, `gripper_still.py`,
`stage_budget.py`, `evaluator_notes.py`, `stage_budget_harness.py` and the
Workbench.

| Feature | v4a change | Why |
| --- | --- | --- |
| `wait_until_check` | The `check_wait` plan and receipt omit `check_interval_native_steps` and `counter_source` (also inside `gripper_until_still` check holds). | Both are the same in every receipt; the `robot_wait` schema already states the 30-row cadence and the counter. |
| `ik_alternatives` | `robot_action` offers only `max_alternatives`; its description prints the search values of each family from the `ik_alternative_*` config lists. Per-call `alternative_*` values are rejected (`g2_alternative_*_unavailable`). `alternatives[].searched` keeps `max_alternatives`, `candidate_poses` and `ik_target_solves` and drops `families`. | v3 calls never overrode the values; the receipt echoed static schema data. `motion_extensions.Settings` now reads every default from `RoboColiseumConfig` (one source; unchanged values). |
| `ik_seeds=multi` | `ik_seeds` keeps the opt-out (`single`) with a short description that still defines the chain seed (measured joints for the first row, then the previous row's solution) and the selection order; the seeding stays a transparent backend behaviour reported in `preview.ik_seeding`. New optional per-call `ik_seed_max_joint_change_rad` (0.01–2π rad, no default): an alternate-seed solution that changes any joint by more than this from the chain seed is not used (also in the alternatives search). `over_max_joint_change` names the seeds it excluded, on the `rows_from_alternate_seed` entry when a lower-ranked seed rescued the row and on the `refused_after_seeds` entry when none did. Without the bound, previews equal v3. | The long criterion text repeated what the receipt shows; the bound lets the model refuse large joint-space swings instead of only reading about them. |
| `stage_budget` | No `action_budget.stage_budget` block anywhere (the Workbench keeps the base `Harness`). The developer paragraph states the cadence rule (next check at step `30*(floor(n/30)+1)` from `native_steps_used`) and, for `official_step_limits`, this episode's canonical `stage_step_limits` once (or that the runner did not supply them), with the stage start and StepOut rules. Invalid limits still refuse the launch, at Workbench construction (`harness_class`) as in v3, before any run state is written. | The limits are static per episode and were repeated in every observation and receipt; no v3 tool-call argument (0/154 A+B cases, W3/W4 switch audit) referenced `next_check_step` or `stage_step_limits`. |
| `evaluator_semantics_notes` | Drops the `cadence` note when `stage_budget` is on (its paragraph states the same rule; with `stage_budget=off` the note stays, so a notes-only ablation keeps the s-1 rule) and the `start` note (stage-start evaluation counts); the `vlm` note loses the `n = 10` step arithmetic (240, `T + 210`, every 300) and the `upright` note names "the asset's own up axis (which may differ from its visual top)" instead of local +Y. The notes are not copied into the self-briefing task text (the actor prompt keeps them). The prompt record's `evaluator_semantics_notes` adds `profile` and `self_briefing: false`. | Checker-implementation detail and a one-problem hint; the self-briefing copy sent them twice. Citations in `NOTES` still cover the shorter texts. |

Tests: `tests/test_robocoliseum_w34_profile.py` (profile inert with the
switches off, slim receipts with unchanged rows, alternatives schema, values and
receipt, the seed bound and its validation through the registry, the
stage-budget harness and paragraph, the notes, and the Workbench task text,
developer paragraph and self-briefing input).

**Replay gate** (operator host, CPU, [G2 Replay](g2-tool-replay.md); this branch's
driver for every replay; trees `v4a-trim` 2356473, `main-bf5e7ca` and
`48603cc`).
The 12 v2 Level A cases are those of the replay case list above; the 3 v3 A+B
recordings (`if_pick_billiards_color` 20, `spatial_pick_object_absolute_position`
22, `manip_pour_workpiece` 11) are the shortest v3 cases with check waits, an
alternatives block and a seed rescue.

1. Baseline. `base48` predates the W2 retro prune of `runs/`, so the 48603cc
   tree was replayed again with this driver on the 12 pruned cases: identical
   to `base48` in all seven other streams; only `storage_encoding` and the
   `request_reconstruction`/`substituted_frames` facts differ (frames rebuilt
   from retained twins), with 0 substituted-frame reads and `vs_recording`
   identical on 12/12. This fresh receipt is the baseline below.
2. Switches off vs the baseline: 12/12 identical (all 8 streams, no integrity
   difference). `w34_profile=v4a` alone: 12/12 identical. The actor-source
   difference is the two W3/W4 files already listed by the W2 gate.
3. v3 behaviour unchanged with the switches on: this tree vs `bf5e7ca`, both
   with every W3/W4 switch on (`w34_profile=v3`): 12/12 identical. The three
   v3 recordings replayed with their recorded config: this tree vs `bf5e7ca`
   3/3 identical, and `vs_recording` identical.
4. ON is detected: the v4a condition vs the baseline differs on 12/12
   (`codex_sent` developer instructions and catalogue, `tool_replies`,
   `egress`). On 10/12 only those text streams differ. On camqualgen and
   pour_workpiece the first row differs in an arm joint target and the open-loop
   replay then stops early (camqualgen: 12/53 replies and 1/180 rows replayed;
   pour_workpiece: 77/85 replies, 700/930 rows), with integrity flags
   (`worker_status`, `transport`, `gateway`, ...), so the ON comparison covers
   only a prefix of those two cases. The cause is `ik_seeds=multi` (on in this
   condition, off in the v2 recordings), not the profile: the same condition with
   `ik_seeds=single` keeps `rows`, `row_flags`, `actions`, `deadline_check` and
   `storage_encoding` identical to the baseline on both cases (180/180 and
   930/930 rows) and differs only in the text streams.
5. v4a changes text only: v3 switches + `w34_profile=v4a` vs v3 switches, on
   the 12 v2 cases and on the 3 v3 recordings: `rows`, `row_flags`,
   `deadline_check` and `storage_encoding` identical on 15/15; only
   `codex_sent`, `tool_replies`, `egress` and the stored `actions`
   (`action_budget.stage_budget`, `check_wait`) differ. In the replies of the v3
   recordings, `"stage_budget"` (27/120/30 occurrences), `counter_source` and
   `check_interval_native_steps` (3/5/3), and `"families"` (2/1/1) all go to 0.
   The full v4a condition on the v3 pour_workpiece recording stops open loop at
   a recorded program call that uses an option v4a turns off
   (`invalid_tool_arguments`), as expected; the other two match step 5.

**Review fixes, round 2** (tree `v4a-trim` ba72fb4; the
`base`, `v3on-main` and `r-main` receipts of round 1 are reused; 75 replays, all
rc=0, write-protected). Switches off vs the baseline and `w34_profile=v4a`
alone: 12/12 identical. v3 switches on vs `bf5e7ca`: 12/12 identical; the three
v3 recordings with their recorded config vs `bf5e7ca`: 3/3 identical. v3
switches + profile vs v3 switches: text streams and stored receipts only, on
15/15. The v4a condition vs round 1: only the `robot_action` schema text
(`codex_sent`, `egress`) differs on 12/12; `tool_replies` and every
row stream are identical. The notes-only ablation (`evaluator_semantics_notes`
with `w34_profile=v4a`, `stage_budget=off`) vs the same under v3, on
if_pick_block_color and spatial_sort_number: only the first-prompt text
differs; the cadence note is still sent once (the actor prompt; v3 also copies
it into self-briefing) and the upright note names the asset's own up axis. Inline
`--overrides` JSON longer than 255 characters now works (the v4a condition was
passed inline).

**Context saved** (characters of model-visible JSON/text, images excluded):

| Item | v3 | v4a |
| --- | --- | --- |
| `robot_action` schema | 19,642 | about 18,445 (v3 switches + profile); about 12,821 in the v4a condition (v2: 10,628). Round 1 measured 18,033 and 12,409; the review fixes add 412 characters (chain seed and selection order in `ik_seeds`, bound reporting, the restored frame sentence) |
| Tool catalogue | 168,574 | about 167,377; about 161,753 in the v4a condition (round 1 + 412; v2: 158,694) |
| Developer instructions | about 85,250 | −491 to −644 |
| Actor first prompt | 4,246–6,361 | −865 to −1,193 (notes and the budget-line block) |
| Self-briefing input | 3,234–5,284 | 811–1,110 (= v2: notes no longer copied) |
| Tool replies, v3 recordings | 913,227 over 149 replies | −23,517 (−158 per reply; −189/−148/−173 if/manip/spatial) |
| Tool replies, 12 v2 cases (v3 switches) | 2,993,504 over 463 replies | −105,741 (−228 per reply) |

The saving per reply is mostly the `stage_budget` block; `check_wait` and
`searched.families` count only where those receipts occur.

## v4 conditions (v4a and v4b)

Branch `v4-integration` merges `v4a-trim` (`w34_profile`) and `v4b-contract`
(`tcp_contract`, `urdf_on_request`, `geometry_contract`) without conflicts;
every switch stays default off. The two conditions are full config overrides
(Auriga v2 + W2 storage + the kept W3/W4 switches):

- **v4a**: `{"model": {"compaction_tool_namespaces": true}, "robocoliseum": {"ack_grace_s": 5, "confirm_loop_head_stop": true, "ik_seeds": "multi", "ik_alternatives": true, "gripper_center_reference": false, "cartesian_line_path": false, "gripper_until_still": false, "wait_until_check": true, "stage_budget": "official_step_limits", "evaluator_semantics_notes": true, "w34_profile": "v4a"}, "storage": {"scene_blob_links": true, "progress_frames": "exposed_only", "reuse_depth_conversion": true}}`
- **v4b**: v4a plus `"tcp_contract": true, "urdf_on_request": true, "geometry_contract": true` in `robocoliseum`.

`tests/test_robocoliseum_v4_integration.py` checks that the two sets compose:
the v4a `robot_action` options and the v4b TCP descriptions coexist, the
catalogue states only 0.14845, `tcp_contract`/`urdf_on_request` change only
`robot_action` and `robot_information`, and `geometry_contract` leaves
`robot_action` untouched.

**Replay gate** (operator host, CPU, nice 15, 6 parallel, write guard active, the
`v4-integration` driver for every replay; 616 replays of the 77 v2 Level A
recordings of the replay case list, all rc=0). The baseline is
tree `48603cc` replayed with this driver. The earlier
`out/w3w4-3f261c8/base48` receipts are not comparable any more: the W2 retro
prune has since removed progress frames from these recordings, so a fresh
replay substitutes frames (`request_reconstruction`, `substituted_frames`) and
its `storage_encoding` differs on 77/77, while every other stream is equal.

| Comparison | Identical | Differing streams |
| --- | --- | --- |
| all switches off vs `48603cc` | 77/77 | none |
| `tcp_contract` vs off | 0/77 | `codex_sent`, `egress` (77) |
| `urdf_on_request` vs off | 0/77 | `codex_sent`, `egress` (77) |
| `geometry_contract` vs off | 0/77 | plus `tool_replies` on 66; rows, actions and deadline streams equal on 77 |
| v4a vs the same switches under `w34_profile=v3` | 0/77 | `actions` (stored receipts), `codex_sent`, `egress`, `tool_replies`; rows, row_flags, deadline_check and storage_encoding equal on 77 |
| v4b vs v4a | 0/77 | `codex_sent`, `egress`, plus `tool_replies` on 66; every row stream equal |
| v4a (and v4b) vs `48603cc` | 0/77 | text only on 71; 6 stop early (below) |

The 6 early stops are the same under `w34_profile=v3`, so they come from the
behaviour switches already in v3 (`ik_seeds=multi` changes previews and so the
open-loop rows; v4a-trim attributed camqualgen and pour_workpiece to it), not
from the v4 text: clean_the_desktop (1/960 rows), robust_backgen
billiards_color (1/120), robust_camqualgen block_color (1/180),
sorting_packages_continuous (551/1172), pour_workpiece (700/930) and
sort_cubes_by_size (235/270). Replay cannot compare those cases further; they
need live runs. One `geometry_contract` replay
(robust_posegen_pick_block_shape) stopped after its last row on an extra
client `turn/interrupt` (`client_request_without_recorded_response`); two
reruns completed with no integrity difference, so it is recorded as a
non-reproducible replay timing stop. 4/77 baseline replays already differ from
their recording (open-loop stop with a substituted-frame read), identically
under `48603cc` and with the switches off.

The actor sandbox imports the same published modules as `main`: a snapshot of
the published files (`actor_source.published_files("robocoliseum")` in this tree) imported in isolation gives 25 importable and 12
failing (pre-existing, missing unpublished modules) on both trees.

## v4 with G2 contact geometry (v4-i5)

v4 is v4a. Branch `v4-i5` (8f00776) merges
`g2-contact-geometry` onto `main` (b6adc29). The three conflicts are the ones
described under [G2 contact geometry](#g2-contact-geometry-default-off) (v4
integration), and each is resolved by keeping both sides:

- `depth_runtime._engine_for_scene`;
- `handlers.geometry_query`;
- the configuration doc link list.

`contact_geometry` stays default off. The **v4+i5** condition is the v4a
override plus `"contact_geometry": "registered"` in `robocoliseum`.

**Tests:** 379 tests in the 29 RoboColiseum, handler and builtin modules pass
on the merged tree, including `WithGeometryContractTests` with both switches.

**Replay gate** (operator host, CPU, nice 15, 6 parallel, write guard
active, the `v4-i5` driver for every replay). It replays the 77 v2 Level A
recordings of the replay case list: 231 replays, all rc=0. The baselines
are the `v4-integration` gate receipts: `base` = 48603cc and `v4a` = 3479a23.

| Comparison | Identical | Differing streams |
| --- | --- | --- |
| all switches off vs `48603cc` | 77/77 | none |
| v4a on `v4-i5` vs v4a on `v4-integration` | 77/77 | none |
| v4+i5 vs v4a (both `v4-i5`) | 0/77 | `codex_sent`, `egress` (77), plus `tool_replies` on 31; actions, rows, row_flags, deadline_check and storage_encoding equal on 77 |

The `tool_replies` changes are the item-5 ones: `flange_relative.contact_geometry`
goes from `unavailable_without_registered_tool_transform` to
`registered_see_gripper_relative`, and `gripper_relative` is added.

## Current version: v4.1

The current Auriga version is **v4.1**. It is v4 (= v4a + G2 contact geometry) plus `evaluator_notes_g2_liftup`,
which corrects the manip LiftUp note from the checker default 0.05 m to the 0.1 m that every G2 hold_pot problem
uses. Every switch stays default off; v4.1 is this full override set:

`{"model": {"compaction_tool_namespaces": true}, "robocoliseum": {"ack_grace_s": 5, "confirm_loop_head_stop": true, "ik_seeds": "multi", "ik_alternatives": true, "gripper_center_reference": false, "cartesian_line_path": false, "gripper_until_still": false, "wait_until_check": true, "stage_budget": "official_step_limits", "evaluator_semantics_notes": true, "w34_profile": "v4a", "contact_geometry": "registered", "evaluator_notes_g2_liftup": true}, "storage": {"scene_blob_links": true, "progress_frames": "exposed_only", "reuse_depth_conversion": true}}`

## Run storage (W2, default off)

A v2 Level A run stores about 0.3–2.5 GiB per case (mean 521 MiB). Most of it is
the RGB and float32 depth of every motion progress frame (one per native row),
stored a second time in `policy/scene/resolved_blobs`. Progress frames are
almost never read: over 86 recorded runs (20,385 observations), 0 of 18,861
progress-only frames reached the actor, and all 250 depth measurements used
observe or terminal frames. The W2 switches are listed in
[Configuration](configuration.md#run-storage-w2): `storage.scene_blob_links`,
`storage.progress_frames=exposed_only` (with
`storage.progress_frame_keep_every_rows`), `storage.reuse_depth_conversion` and
`robocoliseum.terminal_hold_need_depth`. None of them changes a model-visible
byte, a receipt or a native row:

- links and pruning only change which files exist; every frame is still
  published exactly as before and is readable while its action runs;
- a progress frame is removed only after a further action has ended, and only
  if neither its id nor any of its artifact references was ever aliased by the
  actor scrubber (the only way an id reaches the actor, a program or a text
  artifact), it is not scene evidence, and (with `features.held_perception`) it
  is not a holding-streak closure or a frame in the held-perception memory,
  the two ways a past observation id can reach a later reply (scene versions
  and held-row metadata of an object table);
- removals are declared before files go (one transaction of `storage_elision`
  rows, for every observation using a removed artifact), and pruning holds the
  robot lock, so no capture is published while files are removed;
- depth reuse writes the same archive bytes as a fresh conversion
  (`np.savez_compressed` stamps the fixed zip default time);
- hold replies belong to finalization, after the policy stopped.

The actor-readable snapshot is unchanged, switches on or off:
`auriga/runtime/harness.py` is the main version. The Workbench calls
`frame_retention.install` after building the Harness; it sets the scene
store's link source and registers `Store.event_listener`, which collects each
action's progress frames from the `action.accepted`/`action.progress` events and
prunes on its terminal event. None of `auriga/core/storage/frame_retention.py`,
`auriga/core/storage/store.py`, `auriga/apps/gateway/workbench.py` or
`auriga/perception/scene/store.py` is in the snapshot.

Post-run media compaction (`scripts/compact_observation_images.py`) skips the
declared elisions and reports them as `elided_skipped`; the audit then still
counts them as elided, not reconstructed.

**Retroactive pruning of finished runs**
(`python -m auriga.apps.robocoliseum.retro_prune --run <case> | --batch <dir>
[--apply] [--out DIR] [--tmp DIR] [--exclude-prefix P]`, CPU only, dry run by
default; tests in `tests/test_retro_prune.py`). It applies the same keep rules
to a run recorded with every progress frame (or the frames a recorded
`exposed_only` run left after its last action), on a private copy of the
database through the live `ProgressFrameRetention`, and keeps more than live:
the final alias state, the run's last observation, every holding-streak
closure, the evidence of every scene version and snapshot, and every
observation id mentioned outside its own publication (other events, state rows,
records, `codex-raw.jsonl`). With `--apply` it declares every removed artifact
as a `storage_elision` row (live schema) in one transaction, then unlinks the
blob and its `scene/resolved_blobs` copy (hard link or copy, so the inode is
freed). One run at a time, fail closed: it refuses baseline-framework cases
(`condition` `agent2act`/`pyrualean`), cases without `policy/events.sqlite`,
gateways or cases that are not finished, a held `gateway.lock`, a database that
changed since the plan, a scene dedupe in progress and any unreadable evidence.
A second `--apply` finds nothing. Each pruned run keeps its report as
`storage_retention`/`retro` state and `policy/storage-retention-retro.json`.

Gate (tree f6514eb): a scratch gate on copies of four v2 Level A
cases (pour_workpiece, camqualgen pick_block_color, if pick_block_color,
spatial stack_bowls): the pruned copy's replay matches the unpruned copy's
replay in `tool_replies`, `codex_sent`, `egress`, `actions`, `rows`, `row_flags`
and `deadline_check`; `vs_recording` identical; 0 substituted-frame reads; only
`storage_encoding` and the reconstruction facts differ, as for a recording made
with `exposed_only` (the unpruned replays equal the W2 gate's switches-off
receipts on all 8 streams). The audit passes and counts the elisions
separately, elided artifacts answer 404 and are marked not retained, kept ones
are served, no file is missing without a record; a second `--apply` finds
nothing. Over a full run archive it prunes the v2 cases, finds nothing to prune
in cases recorded with `exposed_only` (every v3 case) and refuses
baseline-framework cases and cases without a policy store, with no retention
fault. Spot checks of three pruned v2 cases
(bimanual_hold_pot, posegen and instructgen pick_billiards_color): replay of
the pruned run against the W2 gate's switches-off receipt as above, and the
library run views on a private instance. The running library unit serves no
run view for RoboColiseum case directories at all (their `experiment.json` has
no `evidence_root`, so the store is not found: `protocol_replay_unavailable`,
also for untouched runs); the spot check therefore used copies whose
`experiment.json` names `evidence_root: policy`.

**Replay gate** (operator host, CPU, [G2 Replay](g2-tool-replay.md), 12 Level A v2
cases of one staged-v1.1 run: four `if`, two `spatial`, three `manip`, three
`robust`):

1. The 48603cc tree replayed with this branch's driver matches the integration
   baseline receipts `w3w4-3f261c8/base48` on 12/12 cases (all
   8 streams and the integrity facts), so the driver change keeps old receipts.
2. This tree with every switch off matches that 48603cc baseline on 12/12
   (all 8 streams, no integrity difference).
3. Every switch on (`scene_blob_links`, `exposed_only`, `reuse_depth_conversion`,
   `terminal_hold_need_depth=false`) matches switches off on 12/12, all 8 streams
   (`tool_replies`, `codex_sent`, `egress`, `actions`, `rows`, `row_flags`,
   `deadline_check`, `storage_encoding`). The policy store the replay wrote
   (hard links counted once) drops from 8,213 MiB to 835 MiB in total (−90%):
   manip −90 to −95% (pour_workpiece 2,454 → 124 MiB), if/spatial −82 to −90%,
   camqualgen (no depth, few unique frames) −41%. The replay sandbox (Landlock
   ABI 1) refuses cross-directory hard links, so link mode takes its copy
   fallback there; the "+links" figure subtracts the content-addressed scene
   copies a live run would link (measured on the 8 cases measured after that
   fix; the first 4 are reported without it). Codex home, native media and the
   rest of the run directory are outside the policy store and unchanged.
4. Runs recorded with the switches on replay. The ON replay stores of
   pick_block_color, pour_workpiece and camposgen straighten_object were laid
   out as runs (original `codex-raw.jsonl`, rollout, actor workspace, manifest,
   case and native log; the original `segmented_surface` cache rows, which a
   replay never writes because it serves SAM from the recording) in a scratch
   directory and replayed with `--as-run` at the original paths, with
   this tree switches on and off. Against the replays of the original
   recordings: `tool_replies`, `codex_sent`, `egress`, `actions`, `rows`,
   `row_flags` and `deadline_check` identical in all 6 replays; `vs_recording`
   identical; 0 substituted-frame reads. Only `storage_encoding` and the
   `request_reconstruction`/`substituted_frames` facts differ, as intended
   (114, 906 and 169 captures rebuilt from the nearest retained frame). The
   recorded-with-ON stores take 37.9, 127.8 and 48.1 MiB with links (the same cases'
   switches-off replay stores: 347, 2,454 and 474 MiB). A spot check of the
   final branch head on open_door (on and off) matches these gate receipts.

**Review-fix gate** (head after the W2 review fixes, tree `w2-fix`, all 77
v2 Level A cases):

1. Driver check: the 48603cc tree replayed with this driver matches `base48`
   on 4/4 cases.
2. Switches off vs `base48`: 77/77 identical (all 8 streams, no integrity
   difference). `actor_source_changed_files` lists only the W3/W4 files
   (`runtime/actions/robocoliseum.py`, `runtime/tools/builtins.py`);
   `runtime/harness.py` is no longer changed.
3. Every switch on vs off: 77/77 identical, all 8 streams, no changed
   model-readable file. Policy-store bytes the replay wrote: 32,744 MiB off,
   5,589 MiB on (−83%), 4,228 MiB with the scene copies a live run links
   (−87%). By group (on / +links): if −84/−88%, spatial −86/−89%, manip
   −90/−92%, robust backgen −81/−84%, camposgen −84/−88%, instructgen −85/−89%,
   posegen −85/−88%, camqualgen −32/−51% (no depth, few unique frames). The 12
   cases of the first gate: 8,212 → 997 MiB (−88%), 768 MiB with links (−91%).
   Retention: 0 faults, 0 deferrals, 0 observations with a missing file and no
   record of their own; prune CPU time at most 80 ms per trigger, 8.3 s over
   all 77 runs. Four replays end without `Workbench.stop`, so their last
   action's frames stay (a live run's close removes them).
4. The three recorded-with-on stores replayed with this tree, switches on and
   off: identical to the first gate (c) receipts; against the original
   recordings' replays only `storage_encoding` and the reconstruction and
   substitution facts differ; 0 substituted-frame reads with the guard now
   also looking up observations by elided artifact.

**Live smoke of `terminal_hold_need_depth=false`** (branch `native-checks`
883bad9, role `smoke`, not counted). A natural gateway
hold could not be triggered legitimately: the gateway holds only when the
policy stops before the native terminal, and 0 of the 154 v3 A+B cases and 0 of
the 77 v2 Level A cases held (the 32 v1 holds were all W1 deadline lockups, now
fixed); a benchmark run refuses `--prompt` and the runner sets
`max_completed_responses` to null, so forcing an early stop would change the
policy, not just the finalization. The smoke therefore used the model-free
acceptance driver with `native_validation={"mode": "joint_eef", "finish":
"terminal_hold"}`: after four probe actions it calls
`RobotBackend.hold_until_native_terminal`, the same method and bridge path the
gateway uses. The case was made by the standard `prepare.py` (v3 overrides plus
`robocoliseum.terminal_hold_need_depth=false`), then its policy command and
`native_validation` were set, and it ran from a dedicated runner worktree
of that commit. Result: 206 hold rows, all sent with
`need_depth: false`; `hold_depth_replies=0` (no native hold reply carried depth);
status `completed` with the official terminal (`official_episode_done`, 210
native rows); the case scored (`scored_failure`, 0.0, valid episode, as
expected for a probe that never grasps); acceptance `checks_completed`, 210/210
inference pauses with zero simulation-time drift. The hold took 26 s. Hold
results now record `hold_need_depth` and `hold_depth_replies` next to
`hold_rows`. The gateway's own call site (`auriga/apps/gateway/server.py`) is
still exercised only by `tests/test_gateway_terminal_hold.py`.

Not in W2 because they are model-visible or change native behaviour, and so are
separate experimental conditions: storing the native JPEG and a faster depth
archive for progress frames (`progress_frame_fast_encode`; a progress frame read
during motion would then show other pixels or archive bytes unless the running
action status also stops exposing progress ids), native JPEG pass-through for
every frame, `need_depth=false` on intermediate rows (an early stop can make any
row the terminal one, which would then lack depth), hiding progress ids from
`robot_action_status`, and several rows per reply in the terminal hold (Genie
settles the arm only at the end of each chunk).

## G2 contact geometry (default off)

`robocoliseum.contact_geometry` (`'off'` default, `'hide_overlay'`,
`'registered'`) is one model-visible condition per non-off value. In v3,
`robot_contact_overlay` was in all 154 G2 catalogues and could never run on G2
(it needs a physics step and a measured ARX link6 pose), `geometry_query`
reported only `flange_relative` (with `contact_geometry =
unavailable_without_registered_tool_transform`), `robot_information` said the
gripper contact geometry is not calibrated, and `depth_query` grasp/place
candidates and `skill_help` returned `depth_contact_geometry_unavailable_for_robot`
(13 `skill_help` calls).

The logic lives in `auriga/robot/backends/robocoliseum/contact_geometry.py`.
Like `motion_extensions.py` it is not published (`actor_source.published_files("robocoliseum")`); every
registered number and rule is instead stated in model-visible text
(`robot_information` `contact_geometry`, `depth_query` help `contact_model`, the
tool definitions). Existing files change only by small hooks that run when the
switch is not `'off'`:

| File | Hook |
| :--- | :--- |
| `runtime/tools/builtins.py` | G2 catalogue: overlay, `depth_query` and `robot_information` definitions |
| `runtime/tools/handlers.py` | `geometry_query`: `gripper_relative` after the owner result |
| `runtime/harness.py` | `robot_information`: `geometry_scope` wording and `contact_geometry` (sections `default`, `all`) |
| `perception/depth/depth_runtime.py` | sets the owner engine's `contact_model`; help/`skill_help` post-processing |
| `perception/depth/depth_geometry.py` | owner hook: class attribute `contact_model = None` and three call sites (see below) |

The switch leaves `robot/model/geometry.py` untouched (its sha256 is every geometry result's
`implementation_digest`). The ARX overlay drawing moved, unchanged, into
`perception/overlays/contact_overlay.draw_references` (ARX image bytes and
metadata identical on the test fixtures), and
`runtime/actions/inspection.contact_overlay` takes an optional `renderer`.

**Depth owner hook.** `DepthGeometryTools.execute` keeps request validation, the
section and footprint searches, the cache and the result shape for every robot.
A registered `contact_model` (here `G2ContactModel`) only answers
`supports(camera)` (G2 robot, `base_link`, G2 TCP), `parameter(request, name)`
(the G2 `max_opening_m` bound), `grasp(request, region, owner_grasp)` (calls the
owner's `_grasp` with the G2 opening, then adds the G2 pose to each candidate)
and `place(value)` (adds the G2 pose). `_grasp` gained an `opening=None` keyword;
with `contact_model = None` every line behaves as before.

- **`hide_overlay`** removes `robot_contact_overlay` from the G2 catalogue; every
  other tool, reply and row is unchanged.
- **`registered`** registers this geometry, all in the *gripper frame*: origin
  `gripper_{l,r}_center_link` = flange (`arm_{l,r}_end_link`) +
  `[0, 0, gripper_center_offset_m]`, axes = flange axes; +z approach (palm to
  fingertips), x the jaw closing axis (the fingers move along ±x in the x–z jaw
  plane), y across the finger width.

  | Quantity | Value | Source |
  | :--- | :--- | :--- |
  | Centre offset, orientation | `[0, 0, 0.14845]` m, flange orientation | Native check above (Fabric readback); the existing `gripper_center_offset_m`, so `eef_reference`, `tcp_contract` and this geometry share one number |
  | Jaw axis | flange x; finger cranks at (∓0.0195, 0, −0.08658) m, axis within 0.75° of −y, both arms | Runtime USD `assets-full-v3/robot/G2_omnipicker/robot_fix.usda` joint frames (`idx91/idx51` ee, `idx92/idx52` centre, `idx81/idx41`, `idx71/idx31` joint1), read with pxr in the native image (no simulation) |
  | Closed pads (q 0 rad) | faces touch (gap ≤ 1 mm) on x = 0 for z ∈ [−0.0095, +0.0105] m; closed fingertip at +0.0105 m; widths along y 59.1 mm (x<0 finger) and 21.1 mm (x>0 finger) | USD authored rest pose (all finger joints 0, the closed state) and the finger meshes `gripper_*_{inner,outer}_link{3,4}` (visual meshes that are also the PhysX colliders), voxelised at 0.25 mm |
  | Fully open (measured q −0.7777 rad) | fingertips (−0.0672, 0.0008, −0.0027) and (0.0673, −0.0006, −0.0025) m | Native readback of all 16 finger joints in the native check above (joint1 ±0.7777, joint3 ±0.062, joint4 ±0.034, joint0 ∓0.4455 rad) through the same USD chain and meshes (loop closure 0.033 mm) |
  | Open-jaw gap profile | inner-face gap between the open fingers per 2 mm slice (z ± 1 mm), z −0.048 … −0.002 m: 0.0820 (narrowest, z −0.048), 0.0968 (z −0.040), 0.0928 (z −0.038), 0.1205 (z −0.010), 0.1340 m (fingertip slice); all 24 values in `OPEN_GAP_PROFILE_M` | Same chain and meshes (right gripper; the joint frames are symmetric on both arms), recomputed from the USD gripper probe and finger point extracts; the recomputed tips agree with the row above within 0.3 mm |

  The measured G2 `gripper.q_rad` is the inner joint1 angle (−0.785 open, 0
  closed; v2 recordings close to about −0.23 on a block). Only q 0 and the fully
  open q are modelled; between them the fingers lie on neither reference, and
  nothing certifies contact, clearance or retention.
  - `robot_information` (`default`, `all`) adds `contact_geometry`, the static
    record above (units, frame, closed pads, open tips, gap profile, the grasp
    opening rule); `geometry_scope` and the G2 `robot_information` description
    say the gripper geometry is registered and only scoop contact and task-object
    collision geometry are not (main and v4b `base_contract` wordings are both
    rewritten).
  - `robot_contact_overlay` keeps its input shape and output contract. Per arm it
    draws `gripper_center` (default selection; source
    `derived_from_measured_flange_pose`), `closed_fingertip`
    (`contact_depth_m = −0.0105`) and `closed_pad_proximal` (`+0.0095`), or a
    custom `contact_depth_m` in [−0.0105, 0.0095] m on the closed-jaw pad span
    (source `measured_flange_pose_with_closed_jaw_geometry`, labels "closed-jaw
    tip"/"closed-jaw pad base"), the selected ring with a 0.06 m approach arrow
    along +z, and the two fully-open fingertip points joined by the jaw axis
    (source `registered_open_jaw_geometry`). Per-arm metadata adds
    `measured_flange_position_m`, `gripper_center_position_m`, `jaw_axis_world`,
    `measured_jaw_q_rad`, `jaw_references_q_rad` (`closed` 0, `fully_open`
    −0.7777) and `open_fingertip_point_indices`. G2 has no physics step, so the
    observation, image and state must share `capture_id`.
  - `geometry_query`: every result that carries `flange_relative` (pixel_plane,
    triangulate) also carries `gripper_relative` per arm: `grasp_position_m`
    (gripper centre), `jaw_midplane_normal` (jaw axis), `approach_axis`,
    `point_minus_grasp_world_m`, `point_in_gripper_frame_m`,
    `distance_from_grasp_m` (metres, 5 decimals, the ARX field names), and that
    arm's `flange_relative.contact_geometry` becomes
    `registered_see_gripper_relative`. Pose acceptance matches the owner
    (`measurement`/`forward_kinematics`/`estimate`, quaternion norm within 1e-3).
    `help.relative_coordinates` describes both.
  - `depth_query` `grasp_candidates`: the owner places `grasp_position_m`
    (gripper centre) `grasp_depth_m` below the visible section, so the object
    lies at gripper z ≥ −`grasp_depth_m`. The default `max_opening_m` is
    `open_jaw_gap_m`, the narrowest profile gap over the slices with
    z ≥ −`grasp_depth_m` − 0.001 (the open fingers beside the object), or the
    fingertip-slice gap 0.134 m when the open tips end above the section
    (`grasp_depth_m` < 0.001): 0.1205 m at the default `grasp_depth_m` 0.01,
    0.0928 m at 0.04. The model may pass any `max_opening_m` in 0.005–0.134 m; the
    value reports `max_opening_m`, `max_opening_source` (`open_jaw_gap_m` or
    `request`) and `open_jaw_gap_m`, so a requested opening wider than the open
    fingers at that depth stays visible. Candidates are top-down G2 poses:
    `grasp_position_m`, `quaternion_xyzw` (approach +z down, jaw axis flange x
    along the section's narrow axis), `tool_offset_local_m`, `flange_position_m`,
    `approach_position_m`/`approach_flange_position_m`, `jaw_axis_world`,
    `jaw_yaw_deg`, `observed_width_m`, `opening_margin_m`. `place_candidates`
    keep the owner's footprint test and return the same pose fields with `yaw_deg`
    as the jaw-axis yaw. `skill_help` stays unsupported with
    `depth_skills_use_arx_motion_tools_unavailable_on_g2` (its skills compose the
    retired ARX `robot_move_grasp`). `help` lists the candidates and returns the
    registered geometry as `contact_model`. `compare_regions` with `arm` still has
    no G2 gripper pose.
  - The `depth_query` description, request `kind`/`max_opening_m`/`yaw_deg`
    descriptions and the overlay description are rewritten from the same schema
    (`_with_input_guide`). The v4b `geometry_contract` phrases that say G2 has no
    contact geometry are also rewritten when both switches are on.

**v4 integration.** A trial merge into `v4-integration` (3479a23) conflicts only
where both sides add lines at the same spot, and every resolution keeps both
sides: `depth_runtime._engine_for_scene` (keep v4b's
`max_depth_spread_parameter = True` and this `contact_model` assignment; both set
attributes on the same engine, so the order does not matter), `handlers.geometry_query`
(v4b's `geometry_result` inside the `else:` branch, then this function-level
`attach_gripper_relative`) and the two docs. `tests/test_robocoliseum_contact_geometry.py`
`WithGeometryContractTests` runs once `geometry_contract` exists and checks both
switches together (robot_information, catalogue, `gripper_relative`, the engine
attributes).

Tests: `tests/test_robocoliseum_contact_geometry.py` (run with
`PYTHONPATH=tests`): off never calls a hook and reproduces the v3 overlay
failure and wording; `hide_overlay` removes only the overlay; `registered`
changes exactly `robot_contact_overlay`, `depth_query` and `robot_information`;
`robot_information` wording and record (main and v4b phrases); overlay
references, pixels, closed-jaw source kinds and labels, fully-open tips at two
rotated known flange poses; `gripper_relative` against the analytic gripper-frame
point and the `flange_relative` wording; the owner's quaternion tolerance; G2
grasp/place candidate poses, the depth-dependent opening (a 0.096 m section gets
candidates at shallow depth, none at 0.04 m by default, and some again with an
explicit `max_opening_m`), the opening rule against the profile, the owner
`_grasp` and cache being the only candidate path, a non-G2 observation keeping
the owner answer, and the depth help/`skill_help`.

**Offline checks on recorded observations** (round 2, `check_on.py` over the kept
`registered` replay stores of pick_block_color scene 17 and pour_workpiece scene
11, 1087 observations × 3 cameras, 0 failures): `gripper_relative` agrees with
`flange_relative` minus the offset to ≤ 5 µm (rounding); head and wrist overlays
put the centre between the fingertips and the open-tip jaw line across the
visible fingers; head-view `grasp_candidates` on two blocks return 0.035–0.040 m
sections with the gripper centre on the block and the jaw axis across it. The
gripper centre also stays fixed in each wrist camera to ≤ 0.8 µm and ≤ 0.0015 px
across all observations and jaw angles; that shows the FK pose and the wrist
camera extrinsics agree, but it does not test the 0.14845 m offset (any
flange-fixed point stays fixed in a flange-mounted camera). Only the native
readback above measures the offset. None of these checks scores the switch;
that needs live dev runs.

**Replay gate** (operator host, CPU only, `nice -n 15`, at most 4
workers, write guard active on every replay; driver and tree
`g2-contact-geometry` 5d5dd7b (later commits change only tests and docs); the 12
v2 Level A recordings of the replay case list):

- **Baseline.** The 48603cc tree replayed with this driver (`out/base`); its
  receipts match the v4b base receipts on 12/12 cases.
- **Switch off.** `compare base off`: identical on 12/12 (all streams, no
  integrity difference, write-protected). The published `/harness` snapshot does
  differ (`builtins.py`, `handlers.py`, `harness.py` carry the hooks), which no
  reply reflects.
- **`hide_overlay`** (12/12 detected): only `thread/start` (and the derived
  `egress`) changes; the catalogue goes from 12 to 11 top-level tools, the only
  removed tool being `robot_contact_overlay`. Tool replies, actions, rows and row
  flags are identical.
- **`registered`** (12/12 detected): `thread/start` changes the
  `robot_contact_overlay` and `auriga` namespace definitions and the
  `robot_information` briefing (`geometry_scope` wording, `contact_geometry`
  record). 16 tool replies change in 8 cases, every one explained: 13
  `geometry_query` results (5 triangulate, 3 pixel_plane, 5 batch) differ only by
  the added `gripper_relative` and that arm's `flange_relative.contact_geometry`,
  and 3 `help` replies only by `relative_coordinates`. Actions, rows and row
  flags are identical, no open-loop stop. Against round 2 (5ace551) the only reply
  changes are those 13 `contact_geometry` values. The v2 recordings contain no
  overlay, candidate or `skill_help` call.
- **Offline re-check** (`check3.sh`, round-3 tree on the round-2 kept stores):
  the overlay survey again has 0 failures on 1087 observations × 3 cameras;
  head-view `grasp_candidates` on the two blocks (0.035–0.040 m sections) report
  `open_jaw_gap_m` 0.134 / 0.1205 / 0.1093 / 0.0928 m at `grasp_depth_m`
  0 / 0.01 / 0.02 / 0.04 m with unchanged poses.

## Season II finemanip embodiment (default off)

`robocoliseum.embodiment_profile` (`auriga/robot/backends/robocoliseum/embodiment.py`)
selects the G2 end effector. `g2_omnipicker` (default) keeps every payload,
reply and tool text byte-identical. `g2_crsb_90d` drives the Season II
finemanip robot (`g2crsb90d_finemanip_*` presets, Genie 3.6 `G2_crsB_90d.json`):

- Genie's `ee_type='zhiyuan_gripper_ctek90d'` is accepted (the default still
  refuses it with `g2_end_effector_mismatch`, and this profile refuses the
  OmniPicker).
- The CTEK jaw joint (`idx32/idx72_gripper_*_outer_joint1`) is 0 open and
  -0.91 closed, the reverse of Auriga's G2 convention (-0.785 open, 0 closed).
  The policy keeps its convention everywhere and maps linearly at the wire only:
  incoming `gripper_states` (clamped to [-0.785, 0]) and every outgoing
  `left_effector`/`right_effector` row (actor, keepalive, finalization hold and
  terminal replies). `gripper_wire_open_rad` (0.0) and `gripper_wire_closed_rad`
  (-0.91) set the native ends. Auriga 0 is wire -0.91: full grip force.
- IK uses `ik_urdf`, default the native robot config's URDF
  (`app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf`). The IK-SDK `G2_NO_GRIPPER.urdf`
  is the OmniPicker arm and is 5.7 cm off on this arm; `g2_goal.yaml` works
  unchanged with the crsB URDF (FK and IK round-trip error 0).
  `auriga_control_files` pins that URDF, so the case's `deployment_files` must
  carry its sha256. `ik_urdf` can also be set under the default profile.
- `control_binding` must be `third_party/robocoliseum/native-control-G2_crsB_90d.json`
  and `native_robot_config` `G2_crsB_90d.json` (config validation refuses other
  robot configs under this profile).
- The TCP is `gripper_*_center_link` = flange + [0, 0, 0.185] m (URDF
  `idx52/idx92_gripper_*_center_joint`, USD the same); set
  `gripper_center_offset_m` to 0.185. `contact_geometry='registered'` and
  `tcp_contract` are refused (OmniPicker constants); `hide_overlay` is allowed.
- Model-visible changes: `robot_information` gains `gripper_note` (CTEK jaw,
  mapping, gripper-centre offset); capabilities gain `gripper.native_wire`.
  Tool schemas are unchanged (the published actor source stays byte-identical).
- Hand cameras are 1280x1056 on this robot (OmniPicker 640x528); nothing is
  downscaled.

Not measured live yet: gripper readback, jaw force (drive stiffness 100,
maxForce 15), left/right jaw asymmetry, the real pinch point versus the 0.185 m
centre link, and whether keepalive rows (measured jaw angle) let a held object
slip.

## Results (Season II)

The first RoboColiseum 2.0 Season II leaderboard submission (platform job `f3ec77e1`) ran in
[hosted mode](robocoliseum-hosted.md) with the Season II submission configuration
([`configs/robocoliseum-submission-s2.json`](../../configs/robocoliseum-submission-s2.json) and
[its per-robot profiles](../../configs/robocoliseum-submission-s2-profiles.json); see
[Submission Compliance](../design/robocoliseum-submission-compliance.md#shipped-configurations)). The season score
is the mean of the four boards, each weighted 25% ([Season II plan](../design/robocoliseum2-season2.md)).

| Board | Leaderboard, first submission | Local offline estimate |
| --- | --- | --- |
| Precision Manipulation (finemanip) | 0.6025 | 0.690 |
| Cross-Embodiment Transfer (crsemb) | 0.3698 | 0.458 |
| Whole-Body Coordination (wbc) | 0.057 | 0.222 |
| Dexterous Manipulation (dexmanip) | 0.1809 | 0.239 |
| Season (mean of boards) | 0.3025 | – |

- **Local numbers are not leaderboard scores.** They come from 150 local episodes (`p4cmp`) with `gpt-6.2-astra` on
  GenieSim v37, scored offline by the local runner. The hosted job draws its own episodes and instances on the
  platform, so the two columns are not paired.
- **wbc.** The first submission's wbc sessions ran without base control. A second submission adds the WBC
  base-control fix: wbc requests now route to the base-control profile by default
  ([Embodiment routing](robocoliseum-hosted.md#embodiment-routing)). It is being evaluated and has no final score
  yet.

## Acceptance and evidence

`auriga.apps.robocoliseum_acceptance` runs scripted joint/EEF, jaw, body, camera
and lifecycle probes through Harness with zero control-model calls. Native evaluator model calls are recorded separately and remain unknown without evidence. Private native
diagnostics read independent renderer matrices, mechanical limits and physics
clock evidence. They never enter the policy observation. Missing independent
evidence remains unverified rather than passing a self-consistency check.

CPU regressions cover the real registry/Harness/bridge/storage path, malformed
and missing geometry, coordinate frames, IK rejection, partial execution,
disconnections, plan replay and official score binding. Independent native
evidence is still required for movement, projection accuracy, pause semantics
and successful cleanup. Original task failure is distinct from unscored runs.

The built wheel includes the backend, public contracts, comparison runner,
`auriga/core/robocoliseum_config.json` and the licensed goal IK configuration.
The packaged config points at its packaged reference; the native wheel, full
robot assets and SAM checkpoint remain explicit deployment dependencies.

## Native acceptance findings and explicit repairs

The first native batch completed, but did not pass the complete gate. New runs apply the
[pinned pause/capture patch](../../patches/robocoliseum/README.md) equally to all
three frameworks; old unpatched results remain historical evidence.

`robocoliseum.native_robot_config` identifies the actual native robot configuration,
including the scoop variant, independently of the normalized wire robot name.
`robocoliseum.control_binding` points at robot-only joint limits extracted from
that frozen robot USD. The vendor IK-only URDF is used for arm solving and must
not supply the native waist/head control limits. The native selector verifies
this robot configuration before creating the environment.

`max_settle_rows` defaults to zero and explicitly budgets additional control rows
at the final requested target. Set `gripper_tolerance_rad` when jaw arrival is
required; leave it null for intentional contact where an object prevents closure.
The effective tolerances, additional rows and remaining uncertainty are returned.
Relative base deltas cannot be replayed as settling holds. Chassis zeros in the
native payload are a command reference, not measured odometry.

SAM surface lifting inverts the stored OpenCV distortion model for original RGB
pixels before applying optical-axis depth. Projection validation independently
reads the active renderer lens model rather than trusting the producer's own K.

The native SDK terminates Python inside its framework-release method. New cleanup
receipts record that exact current-close-thread checkpoint and combine it with
owned-container exit/removal facts. They do not claim that `close` returned or
that every plugin teardown was independently verified. An old closing-only
receipt stays unknown. Scripted acceptance failures control attempt status and
cannot be hidden by a valid official task score of zero.

The wrapper writes `identity.json` only after `docker create` returns, so a
create timeout under load leaves no container, or one that was created but never
started. After such a wrapper exits, the case runner inspects the deterministic
container name, removes a never-started container, and writes
`private/native-container/reconcile.json` (`absent`, `created_removed` or
`unconfirmed`). The first two confirm process exit with the failed reason
`native_container_never_started`, so only that case fails and the queue keeps
its other cases. Any other state keeps the unconfirmed stop.

Codex 0.160 local auto-compaction sends `/responses` with no tools while its
input keeps the `tool_search_output` that discovered the `auriga` namespace and
later function calls to deferred tools. Some providers (MUZE) reject that with
HTTP 400 `Missing namespace for function_call ...`, even when the call carries
`namespace`. Request shape cannot tell compaction from normal requests: normal
Codex requests also declare no top-level `tools`, carry an `additional_tools`
item with `tool_search`, and after a discovery hold the same history, so a
shape-gated repair (tried in earlier development runs) forced `tool_choice="none"`
on normal requests and the model could not call tools.
`model.compaction_tool_namespaces=true` (default `false`) therefore repairs on
the explicit rejection only. The private relay forwards every request
unchanged; when the upstream answers HTTP 400 with an error message containing
`Missing namespace for function_call` (a JSON body, also under
`text/event-stream`, or an SSE `error` event) and the request holds a
deferred-tool function call or an `auriga` discovery output, that request is
rebuilt: the registered `auriga` namespace definition is appended to `tools`,
`tool_choice` is forced to `"none"` (nothing becomes callable through the
repair), and `namespace="auriga"` is added to deferred-tool calls without one.
It is resent at once, once, as a further HTTP attempt of the same logical call
(within the automatic retry bound; it is not an extra completed response).
The explicit repost is recorded as one `model_request_tool_namespaces_repaired`
event with the HTTP status, the original provider message, the repair counts
and `retry_outcome`. If the resend fails, its error takes the normal
retry/failure path. Accepted requests, other 400s, `/responses/compact` and all
requests with the switch off are never modified or resent for this. MUZE
accepted the repaired shape live, including with an `additional_tools` item
listing `tool_search`.


## Findings from the first model comparison

The first 24-case comparison exposed two additional integration defects. G2
video export belongs to the native case runner; the compatibility observer port
returns an explicit unavailable record, so a missing export method cannot hide
the original task or transport outcome. Chassis command-reference coordinates
do not prove that the native wheel controller is initialized. `wheels` retains
its archive wire shape, but current preview and execution admission reject it
before dispatch until actual native control feedback is verified. Arm, gripper,
waist and head commands keep their existing semantics.

These corrections change model-visible capability information. Subsequent
validation is registered as a separate condition/version; its scores do not
rewrite the first 24-case comparison or masquerade as unchanged-prompt recovery.
