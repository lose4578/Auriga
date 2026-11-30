# G2 Replay (offline, CPU only)

`auriga.apps.replay.g2_tool_replay` replays a recorded RoboColiseum G2 run through the gateway path of a source tree you choose. It needs no simulator, model, GPU, SAM service or network. Use it to show that a change with every new switch off sends the model exactly what the base tree sent on recorded runs, and that its action receipts and native rows are unchanged. It cannot measure task gains: replay is open loop (see Limits).

## Usage

```sh
# Replay one recorded case against a checkout (here a frozen 48603cc tree).
python -m auriga.apps.replay.g2_tool_replay \
  --run    runs/<batch>/a-auriga-g2op_if_pick_block_color-scene-17-instruction-0 \
  --tree   /path/to/checkout-48603cc \
  --genie-root /path/to/genie_sim \
  --python /path/to/envs/Auriga/bin/python \
  --out    out/48603cc/pick_block_color.json \
  [--case case.json] [--overrides '{"robocoliseum": {"ack_grace_s": 0}}'] [--scratch DIR] [--keep] [--protect DIR] [--as-run DIR]

# Replay X vs replay Y (or the same tree twice).
python -m auriga.apps.replay.g2_tool_replay compare out/48603cc/pick_block_color.json out/candidate/pick_block_color.json
```

| Option | Meaning |
| :--- | :--- |
| `--run` | Recorded case directory. It holds `policy/` (`events.sqlite`, `blobs/`, `codex-raw.jsonl`, `manifest.json`, `effective_config.json`) and `case.json`. It is only read (the SQLite WAL from a private copy, as `open_read_store` does). |
| `--case` | Case JSON. The default is `<run>/case.json`. Its `policy.root` (the recorded checkout) is remapped to `--tree`. |
| `--tree` | Repository checkout under test. The worker runs with `cwd=--tree` and imports `auriga` from it. Frozen trees need no replay hooks. |
| `--genie-root` | Native Genie checkout, which supplies `app/robot_cfg` (native URDF), `utils/IK-SDK/G2_NO_GRIPPER.urdf` and `g2_solver.yaml`. It is remapped from the recorded `backend.root`. Use the recorded Genie revision. |
| `--overrides` | JSON object, or a path to one, deep-merged into the recorded `effective_config.json` after path remapping. Use it for flag X vs flag Y. A value starting with `{` is always read as inline JSON (any length). |
| `--python` | Interpreter for the worker and for `program_run` subprocesses (the `Auriga` env). |
| `--protect` | Extra directory to mount read-only for the worker (repeatable). |
| `--as-run` | Replay a relocated copy of a case (for example a replay's own scratch store, laid out as a run) at the absolute paths of this original case directory. Its `policy/` must exist; the live scratch is mounted over it only inside the private namespace, and the original archive siblings are protected too. Without it, a copy replays at its own paths, so the actor workspace path in `thread/start` and in program sources differs from the recording. |
| `--call-timeout` | Real seconds one fed message (for example a tool call) may take before the worker aborts with `replay_hang` (default 900). |
| `--expect-timeout` | Real seconds to wait for a message the recording shows the tree sending to the app-server (default 180). |

The run writes four things:

- `<out>`: the receipt. It is deterministic, so two identical replays produce byte-identical files.
- `<out>.streams.jsonl`: the full raw streams, used for detailed diffs in `compare`.
- `<out>.meta.json`: tree revision, paths, protected directories, wall time and worker stderr. These differ per run, so they are kept out of the receipt.
- A scratch run under `--scratch`, deleted unless `--keep` is given.

The exit code is 0 when the replay completed or stopped at a divergence, 2 when the worker failed and 4 when it refused to run (no write protection). For `compare` it is 0 only when the two replays are identical (see Acceptance).

## What runs, and what is played back

The worker imports the tree under test and runs its own gateway path, the same calls `auriga.apps.gateway.server` makes for a benchmark run:

1. `runtime.supervision.start_with_shutdown`, which runs the tree's `Workbench.start`: `harness.start`, the task prompt, developer instructions (`actor_instructions`, the G2 `instructions()`, obs3d and the other feature texts), the initial capability and robot-information texts, `CodexSession.start` with the tool catalogue, self-briefing (`features.self_briefing`) through the tree's `CodexEvidenceAgent`, and the first `run_turn`.
2. `evaluation.episode.wait_benchmark`, which issues the continuation prompts (`G2_CONTINUATION`, recovery guidance, pending reviews) after each recorded turn completes.
3. After the benchmark wait, `Workbench.stop` when the policy ended with the native terminal (as `server.py` does), which interrupts the actor turn.

The replay only plays the two peers the tree talks to.

- **Codex app-server.** Every recorded `codex-raw.jsonl` message is played to the tree's own `RecordedClient` (a subclass that only replaces the stdio transport; the SDK request path, `_reply_request`, `_approval` and `ActorPresentation` are the tree's). Notifications and server requests (`item/tool/call`) are fed to the client's reader in recorded order, at their recorded time, to the client that owns their thread. Each request the tree sends (`initialize`, `thread/start`, `turn/start`, `turn/interrupt`, the helper's `experimentalFeature/list`, ...) gets the recorded response of the recorded request at the same position; a request with a different method, or none recorded, is a divergence. The driver waits for each message the recording shows the tree sending before it feeds later messages, so a message the tree no longer sends stops the replay (`expected_client_message_not_sent`).
- **Native CoRobot client.** One `infer` request is rebuilt per recorded capture 1..N+1:
  - joints, grippers, waist, head and chassis come from the `robot_state` artifact;
  - `end_pose.base_link` is the recorded `ee_pose`;
  - RGB is the archived JPEG bytes;
  - depth is the exact `uint16` inverse of the archived float32 npz (`depth_scale_m = depth_clip_m[1]/65535`; the inversion is verified bit for bit);
  - calibration and `optical_to_frame` come from the observation's calibration and camera-pose artifacts;
  - withheld calibration or depth keeps its recorded `unavailable_reason`;
  - `episode_done` is set on the last capture.
- **`end_pose.arm_base_link`.** This is not archived. It is rebuilt with the native `IKFKSolver.compute_eef` path: vendor `ik_solver` FK of the 7 float32 arm joints with `G2_NO_GRIPPER.urdf`/`g2_solver.yaml`. The receipt's `fk_frame_check` self-checks it: per capture, `base_link @ inv(FK)` must give one transform for both arms, within the 1e-5 tolerance that `kinematics.frame_transform` applies. On the 48603cc recordings the two arms agree to about 1e-15.
- **`program_run`** sources run as real subprocesses of the tree's own `ProgramRunner`, so their inner calls, stdout and receipts are recomputed.
- **Storage RGB.** Native JPEG is re-encoded once (`encode_image(..., storage=True)`, Pillow q95) before archival, so the archive holds the output, not the native input. The tree's `publish_observation` still decides to re-encode and calls its own `encode_image` on the archived frame; that output's digest and metadata form the `storage_encoding` stream, and its parameters are compared with the recorded `image_encoding`. The archived bytes and their recorded metadata are what is stored, so later model-visible images (webp transport, crops, SAM input) stay comparable with the recording.
- **Recordings with `storage.progress_frames='exposed_only'`.** Pixels of elided progress frames (artifacts listed in recorded `storage_elision` rows whose file is absent; a row may over-declare after a failed unlink, and such a present file is used as recorded) are not archived; everything else a request needs is. For such a capture, each camera's RGB and depth come from another retained bundle of the same capture when there is one (the terminal observation re-converts the last progress payload, so this is exact), otherwise from the nearest capture's retained frame of the same camera and size (RGB) or of the same `depth_shape` and `depth_clip_m` (depth), otherwise zero depth of the recorded shape. Robot state, `ee_pose`, calibration, pose and `depth_available` are always the recorded ones, so rows are rebuilt exactly. `request_reconstruction.substituted` counts `rgb_exact`, `rgb_nearest`, `depth_exact`, `depth_nearest`, `depth_zero` and lists the first substituted captures. A substituted capture's `storage_encoding` entry is the encoding of the retained bytes it was given (its parameters still compare). The replay fails closed: every read of an elided observation by the tree under test (`Store.read('observation', ...)`, `SceneStore.observation`, `Harness.current_observation` returning it, or the actor scrubber aliasing its id) is counted in `substituted_frames` (the guarded set is every observation with a `storage_elision` row plus every observation whose RGB or depth artifact is elided, looked up by artifact) and makes `vs_recording.replay_substituted_frame_read` (and `vs_recording.identical`) false, so a tree that starts reading progress pixels is flagged rather than passed. Unpruned recordings produce exactly the previous receipt (no new keys).
- **SAM.** `sam_endpoint` points to an unroutable address. Recorded `segmented_surface` results are served in their recorded order: a key is served when it is the next one the recording computed, or was already served (a later cache hit). A request ahead of its recorded time, or for an unknown key, misses and shows as a divergence (`sam_oracle.out_of_order`/`unknown`).
- **Actor workspace.** Codex `fileChange` items rebuild each file's history: `add` content is replayed forward, files that were only updated are reversed from their final version, and each edit is applied before the first message that followed it. Other end-of-run files of `policy/actor` (written by shell commands or programs) are released only when the virtual clock passes their recorded modification time, and only if the replay has not written them by then (replayed programs recreate their own outputs). A file is never visible before its recorded last write, and files rewritten after the run (mtime later than every recorded message) are never used.
- **Context epochs.** Native `contextCompaction` items reach the tree's own notification handler. `/responses/compact` calls and uncertain tool-reply deliveries (recorded store events) set the recorded image-context epoch at their recorded times.
- **Post-terminal stop.** When the recording shows `action.stop_requested` or `program.cancelled` after `environment.ended`, the tree's `Workbench.stop` (with the recorded stop request id) runs when the terminal request has been consumed. The terminal capture is published only after the stop's synchronous part (`request_stop`, `programs.cancel_all`) has run and the cancelled programs have been killed: live, the native side answers about 100 ms later, so that was always the recorded order.

### Virtual clock and identifiers

`time.monotonic/time/perf_counter` (module and function references) and `core.contracts.utc_now` in every loaded `auriga.*` module read a virtual clock. Sleeps and condition waits stay real. The clock never moves backwards. It advances to these recorded wall times:

- every fed Codex message;
- native request arrival. This is the `Sending payload` time in `native-process.log` (ms resolution; the local-time offset is aligned to the first observation), clamped to that capture's first `observation.available`;
- each capture's first publication (`observation.available`);
- `program.started`, each program's inner `program.call_started`, `action.requested`, `action.started` and every `action.progress`.

Programs that defaulted an action `timeout_s` from their remaining work time get that remaining time back, inverted bit-exactly from the recorded admitted timeout (48603cc admission formula: reserve 5 s, margin 6 s/1 s). The tree's own remaining time at that moment is written to the `deadline_check` stream, so changes to deadline or review-wait accounting still show between replays. The receipt's `program_timing.hits` counts how often each clock seam matched a recorded time; a seam with recorded times and no hit (`clock_hooks_unmatched`) means the tree changed the identity formula it relies on.

`new_id` returns the recorded `obs` ids (which key the SAM cache), the recorded `ep`/`env` identity and the recorded `self-briefing` request id (it names the helper's workspace in its `thread/start`), and a deterministic per-prefix counter digest for every other prefix. `uuid.uuid4/uuid1` in `auriga.*` modules return a deterministic counter.

## Receipt, comparison and acceptance

The receipt holds one sha256 per item of each stream, over its exact JSON serialisation (key order, number formatting and string bytes all count):

| Stream | Content |
| :--- | :--- |
| `tool_replies` | Model-visible tool replies, as written to the app-server. |
| `codex_sent` | Every other message the tree sent to the app-server: `thread/start` (developer instructions, `dynamicTools` catalogue), `turn/start` inputs (task prompt, self-briefing input and notes, continuation prompts), `turn/interrupt`, ... |
| `actions` | Action requests with their receipts. |
| `rows` | Outgoing native rows, without `need_depth`. |
| `row_flags` | `need_depth` of each outgoing row. |
| `storage_encoding` | The tree's storage re-encode of each archived frame (digest and metadata). |
| `deadline_check` | Injected vs the tree's own remaining program time at each defaulted admission. |
| `egress` | Digest of a synthetic Responses request after each actor turn start and tool reply, pushed through the tree's own proxy pipeline (`request_context`, `request_projection`, `_prepare_responses_body`). |

The receipt also carries `vs_recording` (matched count and first divergence per stream, with JSON path, both values and maximum numeric difference), the request-reconstruction and FK checks, the write guard, clock-seam hits, SAM and workspace reports, the app-server and gateway summaries, and the actor-source snapshot (the files the tree's `CodexSession._publish_actor_source` published for the run's environment, `actor_source.published_files(environment)`: `SOURCE_FILES` plus the backend's `actor_harness_source_files`; a tree without `_publish_actor_source` publishes its own `SOURCE_FILES`), with per-file digests, compared with the recorded `private/actor-source`.

**Replay vs recording** (`vs_recording`). The recording stores JSON-RPC messages and store bodies with sorted keys, so object key order is ignored here; strings, including the JSON text inside tool replies, compare byte for byte. Only these fields are normalised (the receipt's `normalisation` block):

| Rule | What it changes | Why |
| :--- | :--- | :--- |
| `program_finished_at` | Top-level `finished_at` of a canonical JSON text item in a `program_run` reply | A program's own compute time is real, not virtual. |
| `program_review_wait_s` | Top-level `review_wait_s` of the same items | Recorded review start and end are only known to event resolution. |
| `client_request_id` | The id of a request the tree sends to the app-server | SDK uuid4; responses are matched by order. |

A text item is rewritten only when it is a JSON object serialised exactly canonically, so a change of key order, spacing or number formatting still differs. `vs_recording` cannot check `deadline_check` or `egress` (request bodies are archived only as digests); `storage_encoding` is checked by its parameters.

**Replay vs replay** (`compare`). No normalisation at all: two replays share the virtual clock, so every stream must match byte for byte. `compare` reports:

- `streams`: first divergence per stream, with a JSON diff when both `.streams.jsonl` files exist;
- `integrity_differences`: receipt facts that must agree (worker status, transport, driver, app-server and gateway summaries, clock-seam hits, SAM and workspace reports, storage-encoding counts, request reconstruction, FK check, substituted-frame reads);
- `write_protected`: both replays ran in the private namespace, with Landlock active wherever the kernel has it;
- `actor_source_changed_files`: files of the model-readable source snapshot that differ. A candidate changes its own source by definition, so these are listed, not judged; check that they are exactly the files the change touched.

`identical` (exit code 0) requires identical streams, no integrity difference and write protection on both sides. `byte_identical` (whole receipt files) is informational: it is false whenever the actor-source snapshot differs.

## Write protection

The worker refuses to run (exit 4) unless it is write-protected:

- **Private user, mount and PID namespace** (`unshare -rm --pid --fork`). The archive siblings of the recorded case (`runs/`, `benchmark/`, `worktrees/` and `source/` of the archive root, or the batch directory), the recorded source tree, the tree under test and every `--protect` directory are bind-mounted read-only; a directory that holds the replay's output or scratch is never protected. An empty scratch directory is bind-mounted at the recorded `policy/` path, and another at the recorded grasp-memory path, so the replay runs at exactly the recorded absolute paths (program workspaces, tracebacks and actor-workspace paths in program sources are byte-identical) and programs that write the actor workspace by absolute path write the scratch copy. The worker reads the recording through a read-only view. The driver probes the namespace and checks every protected path with `statvfs` (`ST_RDONLY`) before starting the worker, and the worker checks again. Read-only mounts also stop `truncate`, `utime` and `chmod`, which Landlock ABI 1 does not mediate. The worker is PID 1 of the namespace, so a watchdog exit ends every program subprocess.
- **Landlock** where the kernel supports it (for example ABI 1 on Linux 5.15). ABI 1 also refuses every cross-directory hard link and rename with `EXDEV`, so `storage.scene_blob_links` takes its copy fallback inside a replay; the replay measures that switch's saving from the content-addressed duplicates, not from links it made. The worker and its `program_run` subprocesses may then write only to scratch, the temp directory, `/dev` and the two bind mounts. If the kernel has Landlock but it cannot be activated, the worker refuses; a kernel without Landlock (for example 5.4) runs with the namespace only, and the receipt says so.

Signals ignored by the launcher are reset in the worker: older util-linux `unshare --fork` ignores SIGINT/SIGTERM before it forks, and program subprocesses would otherwise ignore the SIGTERM that `ProgramRunner` sends on cancellation. Bytecode is never written into the tree under test, and SQLite temp files are pinned to the temp directory.

## Guarantees and limits

- **Open loop.** Recorded observations follow the recorded rows. The transport therefore stops at the first outgoing row that differs from the recorded row, or exceeds the recorded row count, and the driver stops feeding. Streams after that point are not compared, and `vs_recording.open_loop_stop` reports the row. Replay proves flag-off identity; it cannot score a change that alters rows, which needs live runs.
- **Same host type.** Byte identity with the recording needs the recording's CPU type, numpy/scipy/BLAS, Pillow/libwebp and vendor `ik_solver` builds. On a different CPU, `geometry_query` and IK results already differ in the last bits.
- **FK bits.** The rebuilt `arm_base_link` pose agrees between arms to about 1e-15, but the native container's own scipy/`ik_solver` build is not available offline, so it is not always bit-identical to the native one. On three of the 77 Level A cases the first row divergence is an IK joint target that differs by 2.3e-7 to 1.9e-6 rad in an EEF stage preview; that this comes from the FK pose bits is likely but unconfirmed. Tree-vs-tree comparisons are unaffected, because both replays use the same reconstruction.
- **Wall-clock residue.** A program's own compute time is real. Values computed from it (`finished_at`, `review_wait_s`) are normalised against the recording only; deadlines that fire inside a program's own compute, and time read by the model's own program code, are not reproduced. Read tools that ran concurrently live are serialised.
- **Shell-written actor files** exist only in their end-of-run version, released at their modification time. A file the actor rewrote with shell commands has only its last version. A file that `fileChange` items only updated (it was created some other way) has its pre-first-edit content rebuilt, but its creation time is unknown, so it is present from the start of the replay. Files that existed only as an intermediate version (for example a module later overwritten by a heredoc) cannot be rebuilt; the receipt lists programs that reference the actor workspace in `programs_reading_actor_workspace`.
- **Gateway part replicated.** The replay calls the tree's `start_with_shutdown`, `wait_benchmark` and `Workbench.stop`, but the few lines of `gateway.server` that sequence them, and `CodexSession._prepare` (credentials, provider config and app-server launch are replaced by a proxy that is built but never started), are replicated. A tree whose `CodexSession` has the shared builders `_model_proxy_arguments` and `_publish_actor_source` gets its relay arguments and actor snapshot from the code its live `_prepare` runs; an older tree gets the arguments its own `_prepare` passed. The terminal hold (`hold_until_native_terminal`) and observer finalisation are not replayed.
- **Egress is synthetic.** Model request bodies are archived only as digests, and Codex's own request serialisation is not reproduced, so `egress` is a replay-vs-replay check of the tree's projection pipeline on a synthetic request, not a check against what was sent.
- **Old archives.** Archives without `segmented_surface` state, or with gaps in captures 1..N+1, cannot be replayed beyond those points.

Tests: `tests/test_g2_tool_replay.py` covers request reconstruction from a synthetic recording, depth/RGB exactness, the virtual clock and patches, normalisation and exact comparison, admission-time inversion, first-divergence detection (including the transport's open-loop stop), workspace history and mtime-gated seeding, the fail-closed write guard and protected-path selection, the clock seams against a real `ProgramRunner` program, the storage-encoding and SAM injections, the app-server playback through the real SDK and `RecordedClient`, `compare`'s acceptance rules and FK reconstruction. The FK test is skipped unless `AURIGA_G2_IK_SDK` names the IK-SDK directory and `ik_solver` is importable. `tests/test_w2_storage.py` covers pruned recordings: exact rebuild from a retained twin, nearest-frame and zero-depth substitution, the substitution guard, the fail-closed receipt check and `--as-run` protection.
