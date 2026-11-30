# RoboColiseum 2.0 Season II adaptation plan

Based on genie_sim 3.6.0 (`083793f`), the RoboColiseum repository, Agent2Act (`source/agent2act`, a2bbec0) and local
smoke runs.

## 1. The scoring decides what comes first

- Season II (board `v2`) has four sub-tracks of 25% each: finemanip 8 tasks, crsemb 24, wbc 8, dexmanip 10.
- Every task is scored by `POLICY_BUDGET_WEIGHTED` (`plugins/output_system/policy_budget.py`):
  - **Dispatches**: every reply to the simulator that carries an action counts as one dispatch
    (`corobotpolicy.py:843`). Hold rows and keepalives count too.
  - **Stage baseline**: each stage's baseline is `max(1, floor(StepOut/30)*4//5)` dispatches.
  - **Penalty**: a stage's score factor falls linearly once its dispatches exceed the baseline and reaches 0 at 1.5
    times the baseline.
  - **Completion bonus**: 25/125 points; it needs every stage passed, the native E2E passed and every stage within
    its baseline.
- **First smoke**: a crsemb task under Auriga v4.1 without any change completed the task itself (every stage and the
  E2E passed), but Auriga answered every request with one row and every row counts as a dispatch, so both stages
  ended far above their baselines with a factor of 0.
- **Conclusion**: chunked dispatch is the precondition. Without it every Season II task scores 0.

## 2. Done: branch `s2-chunk` (default off)

| Switch (`robocoliseum.*`) | Effect |
| --- | --- |
| `chunk_dispatch` | The whole route a `robot_action`/`robot_wait` compiles (≤256 rows) goes out at once and counts as 1 dispatch. When the target is not reached, the settle rows go out as one more chunk (+1). The finalization hold is chunked too. Tracking error and progress are checked only at chunk boundaries; `gripper_until_still` is not supported (refused). When the native side ends the episode inside a chunk, the receipt marks `native_rows_are_upper_bound`. |
| `hold_chunk_rows` | Rows per hold chunk of the finalization, default 60. |
| `finalize_episode_done` | The finalization hold chunk carries `episode_done=True`. Genie 3.6 ends the episode once that chunk has run (`task_benchmark.py:835`), so the finalization costs 1 dispatch. |

- **Dispatch count**: `Bridge.dispatches` counts like Genie's `policy_dispatch_count`, and every receipt carries
  `dispatches_used`.
- **What the model is told**: with `chunk_dispatch` on, the developer instructions gain a dispatch budget paragraph
  (`dispatch_budget.py`). When the runner supplies the step limits, it also lists the baseline of every stage of the
  episode.
- **Step limit extraction**: `stage_limits` now accepts the 3.6 `ScoreCheckers` that hold only
  `PolicyDispatchBudget`, so the step limits of all 830 Season II problems can be extracted; only `stack_bowls_wuji`
  uses `ScoringByRobot` and is still refused.
- **Validation**: the RoboColiseum tests pass, and with the switches off every one of the 77 replays of the replay
  gate is byte for byte identical to 4c00413 (if 10, manip 9, robust 50, spatial 8).
- **What the first smokes showed**: chunking alone is not enough; the model also has to be told the dispatch budget,
  and keepalives (one hold row whenever the model thinks longer than the keepalive time) cost dispatches of their
  own. With chunked dispatch and the dispatch paragraph the stages stayed within their baselines, and the remaining
  failures were skill failures, not budget ones. The local smoke script must name the task's own sub-task
  (`RC2_SUB_TASK`): a template case's `sub_task_name` shows the model the wrong step limits (the simulator's scoring
  and the task instruction are not affected).

## 3. What Agent2Act offers

Agent2Act has no Season II adaptation and only one embodiment, `G2_omnipicker`. Worth borrowing:

| Component | Use |
| --- | --- |
| Embodiment JSON schema (`adapters/embodiments`, with TCP, jaw opening and `grasp_geometry_calibration`, frozen by SHA-256) | One versioned profile per gripper. The 90d, G1, ARX and Agilex values have to be measured. |
| `ToolCenter` / `GraspGeometry` | TCP conversion and contact geometry of a parallel gripper; not applicable to Wuji. |
| `UrdfKinematics` + `NumericalIK` (DLS, 3 seeds) | Fallback for robots the vendor IK-SDK has no model for (G1/ARX/Agilex). |
| `CoRobotIKFrameCodec` | Checks the frame on every request by comparing FK with `end_pose`, and fails above 1 mm / 0.005 rad. Suited to bringing up a new G2 variant. |
| `UrdfJointMotion` | The compilation of quintic joint interpolation. |

What cannot be copied: Agent2Act sends 10 rows per round and keeps no budget, so it dispatches a lot under Season II;
and it sends `episode_done` when planning fails, which forfeits the completion bonus.

## 4. Order of work (by gain per dispatch)

1. **The 6 crsemb g2op tasks**: the same embodiment as Season I, so `chunk_dispatch` and the dispatch paragraph are
   enough to run them.
   - First check on hang_cups, trash can and scrape that the dispatches fit within the baselines;
   - then pour, write and keycap, which ask more of the skills themselves.
2. **The 8 finemanip tasks** (G2 crsB with the CTEK 90° gripper):
   - a new embodiment profile: the jaw convention is 0 open and -0.91 closed, passed through; the TCP is end_link +
     0.185 m;
   - use `G2_crsB_90D.urdf`, selected by `ee_type`;
   - measure the jaw direction and the TCP first, then turn on contact geometry.
3. **Profile refactor**: move the G2 constants hard-coded in `contract`/`protocol`/`kinematics`/`observation`/`backend`
   into the profile. The default profile must replay identically.
4. **The 8 wbc tasks**:
   - `wheels` use POSE_DELTA, only the last row counts, relative to the start of the chunk;
   - `chassis_states` is always 0;
   - the base moves, so the calibration assumption of a fixed base has to go.
5. **The other robots' 18 crsemb tasks**:
   - G1: 2 waist joints, 2 head joints;
   - ARX/Agilex: right arm only, 6 joints, gripper scale -3.5;
   - start with JOINT_ABS plus client-side IK. An EEF_ABS IK failure is fatal on the simulator side.
6. **The 10 dexmanip tasks** (Wuji, 20 joints per hand):
   - first the 5 on Isaac;
   - the native libuipc, newton and rubik runtimes budget per episode (baselines 64, 16 and 48) and come last.

Each item follows the same path: one local smoke episode each → three rounds on the weak tasks → make the switch the
default. The `rc2_smoke.py` environment variables `RC2_REV`, `RC2_WORKTREE` and `RC2_RC_OVERRIDES` select the
revision and the switches.

## 5. Open questions

- Whether the hosted platform limits the length of one chunk or the size of one message. Locally nothing does; the
  chunk limit is 256 rows.
- Whether the hosted platform accepts an `episode_done` sent by the policy (`finalize_episode_done`). Local 3.6
  does.
- Whether the tasks of a sub-track are aggregated by their mean.

## 6. Keycap and trash can diagnoses, and the finemanip profile

**Diagnoses**:
- **Keycap**:
  - Genie 3.6 sends `params.segments` with every request: the public step descriptions (for example "pull the One
    keycap straight off the number pad"). Auriga used to drop them.
  - Without them the model pulled keys that are fixed. In that scene only part_11 (One) comes off, and LiftUp checks
    only part_11.
  - The keycap puller also fell off its stand, and slipped when the model turned it over.
- **Trash can**:
  - The paper ball was released about 9 cm above the rim and bounced out.
  - The model let go of the pedal to pick the ball up again, and the lid closed.
  - That stage has only 300 steps, with no room for a retry.
  - Part of its dispatches were keepalives.

**Branch `s2-crsemb-fix` (0ca3f75)**: every switch defaults to off.

| Switch | Effect |
| --- | --- |
| `forward_segments` | Passes Genie's step descriptions to the model |
| `evaluator_notes_season2` | Season II scoring rules, each citing the Genie 3.6 source |
| `task_mechanism_notes` | Mechanism notes for the keycap and trash can tasks |
| `keepalive_notice` | Tells the model the keepalive time limit |
| `keepalive_hold_gripper=commanded` | Keepalive hold rows keep the commanded gripper value instead of the measured one, so a held object is not released |
| `s2_manipulation_guidance` | General manipulation advice |

**Branch `s2-finemanip` (d03d420)**:
- adds `embodiment_profile=g2_crsb_90d`;
- the CTEK jaw convention is 0 open and -0.91 closed, converted on the wire only;
- IK uses the crsB URDF; the IK-SDK G2_NO_GRIPPER is 5.7 cm off on this arm;
- adds the crsB control binding file;
- the smoke script gains the environment variable `RC2_EMBODIMENT`.

The switches were first turned on together, so their individual contributions are not separated, and long finemanip
episodes take a long wall-clock time, which may matter on the hosted platform.

## 7. Why the keycap's last stage PlaceOnRivet fails

**Cause 1: the benchmark's own checker configuration is wrong (verified).**
- In all 80 `keyboard_keycap_swap` problems, PlaceOnRivet tracks the object name `replacement_keycap_000`.
- `api_core.py:1026-1052` resolves that name to `replacement_keycap_000/entity`, a container node without physics;
  what moves with the physics is `.../entity/body`.
- In a recorded episode every check of the third stage read the same position, the keycap's spawn point relative to
  the keyboard, although the keycap had fallen, been picked up and been carried back to the table.
- Under the current Genie 3.6 configuration this stage therefore cannot pass, whatever the robot does. The two stages
  that can pass name `.../entity/body` or `part_11`, the right names.
- The likely fix is `replacement_keycap_000/entity/body`; it is not verified.

**Cause 2: the policy also fell short**: the new keycap was squeezed off the table in a top-down grasp, recovering it
from the floor took most of the stage's steps, and a hand-over after an IK failure at the socket ran out of steps.

**Cause 3 (minor)**: the model confirmed late that the One keycap was already off, although the stage limits and row
counts in the prompt were enough to infer it.

**Recommendations**:
1. Report the checker problem to the organizers and ask whether the hosted evaluation has it too. Until it is fixed,
   spend no GPU episodes on the keycap's third stage.
2. An optional local checker patch for the smoke script (default off), with its results labelled separately and never
   mixed with official scores.
3. Two default-off prompt guidance items:
   - confirm the result in a close wrist view before repeating an operation;
   - grasp and place small parts the way the task specifies.

The PlaceOnRivet of `install_bearing_shaft_seat5mm` is written differently (`object`/`reference` fields) and has not
been checked for the same problem.

## 8. finemanip charging_cable: the first grasp of the phone

**Conclusion**: the 90d adaptation itself is correct. The gripper mapping (readback: 0 open, about -0.88 closed
empty), the TCP 0.185, the IK URDF and the arm selection were verified. The loss came from the policy's choice of
actions and from feedback Auriga does not give the model.

**Failure pattern**:
1. IK chose far-branch solutions (joints 1, 3 and 5 changing sign, 2–3.6 rad of travel), whose end points were
   0.34–0.38 m off.
2. A joint target solved at an earlier waist pose was reused after the waist had turned, so the gripper landed about
   15 cm off and knocked over the phone standing on its holder; the receipt showed only joint residuals, no warning.
3. The grasps of the phone lying flat aimed a few centimetres off or at its near end and slipped while lifting; the
   model does not know this gripper's geometry (about 90 mm between the open fingers against a 77 mm wide phone, and
   the fingertips press on the table).

**Suggested fixes** (none implemented, by gain over cost):
1. FK-predicted end points for joint targets, and a warning when a joint vector solved at another waist pose is
   reused.
2. The 90d gripper geometry and a table from gripper reading to opening width in the gripper note. The values must be
   checked against the collision meshes first.
3. Gripper contact and slip in the receipts, for example "the close paused while holding and then continued".
4. Far-branch IK protection and path clearance checks. Higher risk, last.
5. Grasp guidance for objects leaning on a holder.

**Open**:
- At startup the native log reports `ModuleNotFoundError: omni.kit.scripting` from `phone_plug_attractor.py`, so the
  third stage PlugInserted may not be completable in that container at all.
  - Finding: the asset index of Genie 3.6.0 (main 083793f) is pinned at dfa58643, where 14 USD scripts import
    `omni.kit.scripting` bare and all fail under Isaac 6.2; only the unpinned assets master has the fallback fix. Of
    these, `robot/G2_crsB_90d/wheel_parking.py` fails in **every** finemanip episode (bearing, block, coin, straw and
    phone packaging as well), not only in write, charging, ethernet and pen cap; `blackboard_eraser.py` tries
    `omni.behavior.scripting.core` first and is not affected.
  - Whether the official scoring server behaves like the shim is **unknown**: a default installation behaves like
    the runs without the shim. An operator-side shim of `omni_kit_scripting` (`RC2_KIT_SCRIPTING_SHIM=1`, per job
    `kit_scripting_shim: true`) is used only as a separate arm; `smoke.json` records `kit_scripting_shim`, and the
    analysis never mixes the two arms. Its validation must include a crsB_90d task without an attractor (bearing or
    block). Confirm with AgiBot, or wait for a Genie release that updates the asset index.
- The phone's mass is 1 kg in the USD and 0.01 kg in `object_parameters.json`.

Single episodes of one task vary a lot between runs, so a switch is compared on paired arms over several instances,
never on single episodes.

## 9. Embodiment base layer (branch `s2-emb-base`, default off)

The goal is that the remaining branches (G1, ARX/Agilex, wbc, Wuji) only add files instead of editing the same code.

- **Embodiment registry** `auriga/robot/backends/robocoliseum/embodiments/`:
  - `schema.py`: `EmbodimentSpec` / `EffectorSpec` (robot id, robot_type/ee_type, joint count and names per arm,
    waist/head/chassis, the end effector's wire mapping, IK files, default tool offset, model notes, config checks);
  - `__init__.py`: `spec()`, `active_spec()`, `control_files()` (one resolution shared by the backend and the
    deployment pins), `validate()` (config checks), `notes_task()` / `family_notes()`;
  - `g2.py`: the specs of the two existing profiles, used only by the equivalence tests and derived profiles; `g1.py`,
    `arx_agilex.py`, `wuji.py` and `wbc.py` started as empty shells.
- **The existing profiles never take the new code**: `g2_omnipicker` and `g2_crsb_90d` have `active_spec` None, and
  every consumer keeps its old branch, so byte-identical output is guaranteed by construction.
- **Fail closed**: an empty shell profile raises `embodiment_profile_not_available:<profile>`; OmniPicker-only
  geometry and motion extension switches raise on the new profiles (with `motion_reports_scope='g2_crsb_90d'` the six
  motion report switches are inactive on the new profiles anyway, so they are allowed).
- **New switch** `s2_robot_notes_scope` (default `g2op`): with `all`, the crsemb tasks of the other robots reuse the
  notes of `g2op_crsemb_<skill>` (a spec's `crsemb_note_skip` can exclude some), and the wbc/dexmanip notes come from
  their own modules.
- **Reserved config blocks**: four comment lines in `config.py` (`# [s2-emb-g1 options]` and so on); each branch adds
  options only under its own block.
- **Binding script** `scripts/robocoliseum_native_control_binding.py`: joint groups per robot configuration (G2, G1,
  arx and agilex listed), prismatic joints (`lower_m`/`upper_m`) and `--limits urdf_and_usd`; the default mode
  regenerates the two committed G2 bindings byte for byte.
- **Files published in the model's read-only source** (`contract.py`, `kinematics.py`,
  `runtime/actions/robocoliseum.py`, and `core/contracts.py`, `core/observation_policy.py`): their source text
  changed; the rendered tool definitions and prompts did not.
- **Launcher**: an operator-side launcher patch applies `embodiments.d/<RC2_EMBODIMENT>.json` and `RC2_DRY_CASE=<dir>`
  writes only `case.json`; the `case.json` of the `g2_crsb_90d` entry matches the earlier r7 F case item by item
  (names, ports and directories ignored).

## 10. Coverage runs of all 50 tasks with 3 instances each (branch `s2-emb-all`)

The launcher and the task table are operator-side (not in this repository); only the conventions are recorded here:

- **Task table** (`coverage_tasks.json`): 50 tasks × instances 0–2 = 150 episodes.
- **Launcher changes** (installed together):
  - the default template is the frozen v4.1 Level-C case, so lanes need no `RC2_TEMPLATE`;
  - Isaac tasks read `benchmark.sub_task_name` from `config/<task>.yaml` and refuse a different `RC2_SUB_TASK`
    (without one the yaml's is used); `llm_task/<sub>/<instance>` must exist;
  - tasks whose `eval_type` is VLM (take_the_book): the case gains `native.vlm_scoring` (ALI_*, qwen3-vl-plus),
    `split_vlm_environment` splits the environment, and the simulator gets only the names through `docker exec -e
    API_KEY -e BASE_URL -e VL_MODEL`; the policy environment of every other task drops ALI_*.
- **Any Rubik (MuJoCo) instance**: the scene of official instance i is `eligible[order[i]]` (`order =
  default_rng(seed).permutation(n)`). `native_instance_cfg.py` writes a copy of the scene archive with only that
  scene and sets `rubik.scene_archive`; the scene (id, USD, sha256) is the official one, and the scramble is not used
  when a scene is given. Differences: the scene archive's sha256; the HDR background is drawn for episode 0, while
  official instance i draws it for episode i.

## 11. p2a notes and G1 motion switches (branch `s2-p2a`, all default off)

With the five switches off, the prompts, developer instructions and tool catalogue are byte for byte those of
e1aa6db (the `scripts/s2_identity_render.py` gate, including the `s2_all_scope` and `wuji_notes` configurations).
Tests: `tests/test_robocoliseum_p2a.py`.

- `pour_spawn_frame_note`: pour tasks append `task_mechanism_notes.POUR_SPAWN_FRAME_NOTE`. Why: `pour_volume.py` uses
  the world matrix of the root Xform `/Workspace/Objects/<obj>` (not the physics-driven `<obj>/entity`, compare
  `api_core.get_obj_world_pose`), so the cylinder cavity, the measuring cup envelope (radius 75 mm, z −15..130 mm) and
  the tilt check stay at the initial pose; passing needs 45–55 ml in one check, at most 10 particles of change over
  the last 6 checks, an unchanged total and no spill. Spill is judged per check (not latched): drops in the air or at
  the mouth can still fall into the cylinder later, those on the table or the cylinder's outer wall cannot be
  recovered. Like the hang note it matches `g2op_crsemb_` by the notes task name (`_notes_task`, kind as the switch
  name), so g1/arx/agilex need `s2_robot_notes_scope='all'` (otherwise `embodiments.validate` raises), and a spec's
  `crsemb_note_skip` can mask it.
- `evaluator_notes_pour_spawn`: replaces the PourVolume entry of the crsemb evaluator notes with
  `S2_NOTES['pour_volume_spawn']` (the crsemb evaluator notes are shared by every task, so the entry changes in every
  crsemb task); it needs `evaluator_semantics_notes`, `evaluator_notes_season2` and `evaluator_notes_season2_version`
  v2/v3, otherwise the config raises; the evaluator notes record adds `pour_volume_note='pour_volume_spawn'`. It is
  separate from the switch above so that each can be evaluated alone.
- `ink_overlap_note`: the writing task appends `INK_OVERLAP_NOTE` (matched as above): ink flows only with the pen tip
  within 5 mm of the paper (within 4 mm at the full 1.5 mm width), score = (precision × coverage)^1.2, latched at
  ≥ 0.85. An offline replay of the formula (each stroke offset along its normal): 1.0 mm gives about 0.95, 1.2 mm
  about 0.89 (a narrow pass), 1.5 mm about 0.73 (a fail); the letters T/G/B/O/A/I have at most 3 strokes and a missed
  stroke always fails; scribbles lower precision by their share of the ink; an off-centre stroke recovers coverage
  when retraced along the centre line.
- `wuji_notes_version` (`v1`|`v2`, `g2_crsb_wuji` only): v2 rewrites the evaluator notes of take_the_book,
  take_the_scissors and cover_cup_lid: the hand is given by the task instruction (of the 20 instances, the book is on
  the left in 8 and on the right in 12, the scissors 9 and 11; instructions agree with problems.json), the cup is
  cup_131 or cup_114; the book's Rotated is the signed world +x component, confirmed by 2 checks, and Onfloor (origin
  below 0.3 m) ends the whole episode in the same check; the take region is about 14–43 cm in front of the book's
  origin, from 7–9 cm below to 19–21 cm above it. v2 needs `s2_robot_notes_scope='all'`, `evaluator_semantics_notes`
  and `evaluator_notes_season2`, otherwise the config raises (these notes are read only when all three are on). The
  note renderer has no stage spec of the instance (the runner passes only StepOut), so the wording is neutral.
  take_the_book's `eval_type` is VLM (section 10); its notes still describe only the rule stages, unchanged.
- `g1_motion_extensions` (`g1_omnipicker` only): the G1 spec gains `opt_in_motion_switches=("ik_seeds",
  "ik_alternatives")`; with it on, `embodiments.validate` allows `ik_seeds='multi'` and `ik_alternatives`, which use
  only the robot's own IK, `arm_limits`, the measured joints and the requested pose, no G2 constant.
  `contact_geometry`, `gripper_center_reference`, `cartesian_line_path` and the rest stay refused on G1. The allow
  list `schema.OPT_IN_MOTION_SWITCHES` is checked when a spec is built; a spec that lists an opt-in without an
  `OPT_IN_MOTION_OPTIONS` switch raises for every config of that profile. The error codes keep the `g2_` prefix of
  `motion_extensions` (a label only).

## 12. Pour primitive `robocoliseum_pour` (branch `s2-p2b`, switch `pour_primitive` default off)

With the switch off, the tool catalogue, prompts and developer instructions are byte for byte those of f999795
(`scripts/s2_identity_render.py`). Code: the geometry in `robot/backends/robocoliseum/pour_primitive.py`, the tool in
`runtime/actions/robocoliseum_pour.py` (registered in `runtime/tools/builtins.py`), the task note
`task_mechanism_notes.POUR_PRIMITIVE_NOTE`. Tests: `tests/test_robocoliseum_p2b_pour.py`.

- **Failures addressed** (pour episodes of the p2a/p2cov runs): the can or the hand touched the cylinder by about
  14 mm while approaching or turning back; tilting about the wrist/flange axis swept the spout out of the 42 mm
  mouth; the grasp turned under the tilting torque; the liquid level could not be seen.
- **Inputs**: the arm, the spout lip point `spout_position_m` measured in the current observation, the mouth centre
  (top of the rim) `mouth_center_m`, `tilt_deg`, `hold_rows`; optionally `pour_direction_xy` (default the horizontal
  direction from the gripper centre to the spout), `descent_tilt_deg`, rates, keep-out radius and more. Assumption:
  the held object is rigidly attached to the flange (not measured; every receipt says so).
- **Path**: lift to carry height → move horizontally above the mouth → descend vertically to `rim_offset_m` (default
  15 mm) above the mouth while tilting to `descent_tilt_deg` → rotate to `tilt_deg` about the horizontal axis through
  the spout, perpendicular to the pour direction (the spout stays fixed, at most `max_tilt_deg_per_row` per row) →
  hold → turn back the same way → rise → retreat horizontally against the pour direction to `retreat_clearance_m`
  from the mouth axis, optionally then move horizontally above `end_spout_position_m` and lower vertically.
- **Keep-out**: within `keepout_radius_m` of the mouth axis (default 0.04 = the cylinder rim's outer radius of about
  28 mm + 12 mm), the tracked points (spout, flange, gripper centre, `held_points_m`) must stay `clearance_m` above
  the rim. The can's spout-side wall is only 1–1.5 cm behind the lip point and its bottom 9 cm below it (asset
  collider), so a vertical descent presses the can body against the rim; give the side-wall points and adjust
  `descent_tilt_deg`.
- **Preview/execute**: the whole path is first IK-checked segment by segment through `compile_motion_from`
  (including `ik_seeds`/`ik_alternatives` when enabled); one unreachable segment or keep-out violation refuses the
  whole path without moving (reporting the failing segment, the tilt and the largest reachable tilt). Execution is
  three dispatches, approach / pour / exit (split automatically above 256 rows; with `pour_chunks='per_segment'` tilt,
  hold and untilt get one each), and stops before the pour when the measured spout error after the approach exceeds
  `spout_tolerance_m` (default 5 mm) laterally or vertically.
- **Receipt** `pour_sequence`: per dispatch the planned and measured spout point and its error (measured flange pose
  plus the rigidity assumption), the measured tilt and off-axis angle, the gripper angle; segments inside a chunk are
  marked `segment_ends_inside_a_chunk`; the largest tilt is measured only at chunk boundaries, and `single` mode says
  "commanded, not measured"; object pose and liquid level are not measured.
- **Stop angle**: not provided. The initial particles fill the can to 22.5 mm (radius 40.3 mm, spacing 1.32 mm), but
  the fluid rest offset of 1 mm (2 mm spacing at rest) and the mass of 0.18 kg mean a larger volume after settling; a
  quasi-static estimate puts the tilt that pours out half between about 51 and 66°, too wide a range to support the
  45–55 ml window.
- **Robots**: `g2_omnipicker`, `g1_omnipicker`, `arx`, `agilex`; it needs `chunk_dispatch`, and any other profile
  raises `pour_primitive_unavailable_on_profile:<p>`. The note matches by the notes task name (kind
  `pour_primitive`), so g1/arx/agilex need `s2_robot_notes_scope='all'`.
- **Review fixes (after 7df4cd3)**:
  - Recovery after an interruption: when a dispatch of a direct execution ends `unknown/stopped/rejected`, a chunk
    preview is refused or the approach check stops, and the measured tilt is above 2° or the spout is within
    `retreat_clearance_m` of the mouth axis and more than 5 mm below carry height, a recovery path is planned from the
    measured flange pose: turn back about the measured spout to at most `descent_tilt_deg` → rise vertically to carry
    height and level → move out horizontally against the pour direction. The recovery path gets the same IK and
    keep-out checks (no tracked point may go more than 2 mm deeper into the keep-out than where it stopped), and the
    result is in `pour_sequence.recovery`. There is no recovery after `native_episode_ended` or without an
    observation. `stop_recovery='none'` turns it off. The receipt adds `end_state` (measured spout, tilt, distance from
    the mouth axis, `tilted`, `low_over_receiver`) and a warning when it stopped still tilted or low.
  - Approach tolerance: the approach dispatch uses a flange position tolerance of `spout_tolerance_m/2` and an
    orientation tolerance of `min(orientation_tolerance_rad, (spout_tolerance_m/2)/lever arm)`, so arriving
    guarantees a spout error of at most `spout_tolerance_m`; the preview refuses when the upper bound of the planned
    IK residual at the pivot exceeds `spout_tolerance_m` (`planned_pivot_spout_error_exceeds_spout_tolerance_m`).
    After the approach it also checks the difference between the measured tilt and `descent_tilt_deg` and the
    off-axis angle (≤ `orientation_tolerance_rad`).
  - Keep-out: `held_points_m` is required (at least 1 can body point); 4 more points are checked between the
    waypoints of each segment by Cartesian interpolation; each point's margin subtracts the planned IK residual there
    (position residual + orientation residual × the point's distance from the flange). `rim_offset_m` must be larger
    than `clearance_m`.
  - Jaw symmetry: `ik_jaw_symmetry='nearest'` (with `motion_reports_scope='all'`) together with `pour_primitive`
    raises in the config; at execution a chunk whose preview returned a flipped target is refused (not executed).
  - The receipt's top-level `receipt.status` is `stopped` when the sequence stopped, and the last dispatch's own
    status is in `receipt.last_dispatch_status`.
  - The note's "stops before pouring" became "stops before the pivot tilt": `descent_tilt_deg` is reached within the
    approach, and liquid may already flow.

## 13. p2c wbc notes and contact warnings (branch `s2-p2c`, all default off)

With the switches off, the prompts, developer instructions and tool catalogue are byte for byte those of b2ed910
(`scripts/s2_identity_render.py`, with a new `wbc_chassis` configuration: the switches the p2cov-wbc runs sent plus
the `G2_crsB_90d_wbc.json` base control). Tests: `tests/test_robocoliseum_p2c.py`.

- `task_mechanism_notes_version='v6'`: v5 plus the 8 tasks with the prefix `g2crsb90d_wbc_` (and the alias
  `sending_food`). v5 has no wbc entry, so every v5 note is unchanged. Each entry is the task note plus a general base
  paragraph (`V6_GENERAL`: the simulation does not report the base pose, `chassis_states` is always 0
  (`pi_env.py:889-892`), a base move is a commanded value, not a measured one, look at a fresh view after every move;
  RobotNearObject/ChassisAtTarget read the base_link world pose; wheels and JOINT_ABS arm rows can be combined in one
  dispatch, EEF_ABS cannot). The roller door has only the general paragraph. Sources: each task's problems.json (all
  20 instances identical except the plates task, whose rack box centre moves with the instance), the checker sources
  `plugins/ader/action/custom/*` and the asset descriptions, cited in `V6_ANCHORS` (checked one by one by the tests
  when Genie 3.6 is present); experience from the p2cov-wbc runs is a separate sentence labelled "From earlier Auriga
  runs, not from the task files". Key points:
  - Cartons: OnTopCount counts in one check (bounding-box bottom within 2 cm of the top of the cart's deck collider
    and a top-view overlap of at least half the carton's largest face), dropped ones do not count; the push stage
    checks the cart origin inside the large box; finally each carton origin must be inside its own table box (only
    0.2 m high, origin at 0.83–1.03 m), latched one by one; the two brown ones (the instruction's "yellow") form one
    group, the two white ones another. The earlier runs knocked the cart over while approaching or placing.
  - Plates: the first pick-up counts only for the left gripper, the second only for the right (a counted plate is
    excluded), by an origin at least 2 cm above the stage's first check with the gripper centre within 0.2 m; within
    1.0 m of the rack and in front of it for 5 consecutive checks (RobotNearObject looks only at the base position and
    heading, not at whether a plate is held; "keep holding it" is phrased as advice); the plates are thin (asset
    heights 8 mm / 23 mm). Experience: push a plate to the table edge to expose its rim, then pinch it.
  - Conveyor: only the three pink cartons (one model) count; the pick-up stage has only 900 steps; later checks track
    the picked one, so without a counted pick-up the place stage cannot pass. Nothing in the task files or checkers
    shows the conveyor moving the cartons, so the note does not say "the conveyor carries the boxes away".
  - Deliver tissues: LiftUp is the plate origin 5 cm above the first check; the three checks of the second stage
    latch each on their own (base within x ±0.5 m, y ±0.35 m of the delivery point, any heading; each tissue box
    Ontop: bounding-box bottom within 2 cm of the plate's bounding-box top, top-view overlap at least 80%); the boxes
    are world-axis aligned, and a tilted plate raises the box top, so keep it level. The earlier runs knocked a
    tissue box off while grasping the plate rim.
  - Open the door, wipe the blackboard, pick up trash: thresholds and pitfalls only (in front of the door only
    ±0.15 m in y; the blackboard must be wiped to 1.0, with a 6000-step limit on the whole episode (the three stages
    have 6900 steps together), and an eraser origin below 0.3 m above the floor ends the whole episode at once, also
    when it is held; the trash can's lid stage has only 300 steps and starts as soon as the stage near the trash can
    passes).
  - Workbench: under v6 with `s2_robot_notes_scope='all'`, the stage summary of the wbc module follows the v6 note
    instead of being replaced (v1–v5 still add no summary when a note exists). v6 uses `embodiments/wbc.py
    MECHANISM_NOTES_V6`: a sub-check of ActionSetWaitAll stops updating once passed (`common_actions.py:635`), and
    InBBox/Inside/Ontop/ChassisAtTarget/RobotNearObject all latch, so the cartons, plates, deliver tissues and trash
    entries say "latched each on its own" instead of "checked together / at the same time", the conveyor drops "keeps
    moving the boxes", and the alias `sending_food` gets the deliver_tissues summary. v1–v5 keep the old
    `MECHANISM_NOTES`.
- `wbc_contact_warning` (wbc robots only, otherwise the config raises
  `wbc_contact_warning_requires_g2_crsb_90d_wbc`) with `wbc_contact_residual_rad` (default 0.05 rad): robot_action and
  robot_base_move receipts that pass `_finish_receipt` gain `wbc_contact_warning` (`embodiments/wbc.py
  contact_warning`). The segmented `gripper_until_still` path does not: its segments stop before the last row by
  design. Only the difference between Genie's `arm_joint_states` at the end of the dispatch and the last arm command
  row (the largest error per arm, the joint index, and `held`: every row of the chunk has the same target) and the
  confirmed row count are measured; base pose, object pose and contact force are not (the receipt's `scope` says so).
  Every chunk with wheels gets `base_move`: the commanded delta, the commanded and executed rows,
  `source_kind='commanded_not_measured'`, `achieved='unknown'` and a request for a fresh view; in chunk mode a chunk is
  confirmed as a whole, and when the episode ends inside a chunk `executed_rows` is only an upper bound, marked
  `executed_rows_upper_bound=true`. Warnings:
  - `arm_displaced_during_base_move`: only for an arm that kept one target while driving (`robot_base_move` holds the
    joints measured at its start) and exceeds the threshold. Meaning: pushed (a load, a pushed cart or door, contact
    with the scene), or a load in the hand sagging under the hold; the base may not have arrived.
  - `arm_tracking_residual`: any other arm above the threshold (an arm with a route in the chunk, or a hold chunk
    without wheels). A chunk with wheels cannot settle (`backend.py` refuses settle with a base command), so the arm may
    simply not have caught up with its last row yet; the text says so.
  - `base_move_not_fully_executed`: the episode ended inside a wheels chunk (Genie drops the rest of the chunk).
    Timeouts and cancellations happen only before a dispatch (then `physics_advanced=False` and no field is added),
    and ExecutionUnknown is unknown and adds no field either, so this is the only case.

  No warning does not mean the base arrived. Rejected and unknown dispatches get no such field.
