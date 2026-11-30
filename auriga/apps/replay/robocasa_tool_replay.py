"""Model-free replay of a recorded RoboCasa run through this tree's tools, Harness and RoboCasa worker.

Every actor tool call of the recording (``<run>/codex-raw.jsonl``: the ``item/tool/call`` requests the Codex
app-server sent and the results the Codex client sent back) is fed, in arrival order, to ``Harness.handle_tool`` of
this tree, built as the Workbench builds it for the given configuration: the same tool specs
(``apps.gateway.workbench._configured_tool_specs``), Store, grasp-memory Store, ``Harness`` arguments and startup
reads, and the real RoboCasa backend with its worker process. Each call takes the Codex session's dispatch (its
native namespace check, then ``Harness.handle_tool``) and the reply path of the tree's Codex client
(``RecordedClient._approval``: the error reply of a raising handler, then the actor presentation), and the reply is
compared with the recorded reply after the normalisation in ``NORMALISATION``. The tools in ``SKIPPED_TOOLS`` are
listed, never fed. No agent session, model relay or SAM service is created, so ``model_calls`` is 0 by construction.

    python -m auriga.apps.replay.robocasa_tool_replay --run <recorded run> --work <new dir> --config <config> ...
    python -m auriga.apps.replay.robocasa_tool_replay summarize <replay dir or a parent of replay dirs> ...

The recording is never written: its files are only opened for reading, a work directory inside it (or containing it)
is refused, and a fingerprint of its files before and after the replay is compared. ``--probe-success``,
``--motion-patch`` and ``--record-progress`` run the worker through ``robocasa_probe_worker`` (replay only). Usage,
outputs and limits:
docs/development/robocasa-tool-replay.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

SCHEMA = "auriga-robocasa-tool-replay-v1"
WORKER_MODULE = "auriga.robot.backends.robocasa.worker"
PROBE_MODULE = "auriga.apps.replay.robocasa_probe_worker"
# Recorded calls that are listed in replies.jsonl but never fed to the Harness.
SKIPPED_TOOLS = {
    "object_table": "calls the SAM 3.1 segmentation service, whose masks the recording does not hold",
    "program_run": "runs model-written code in a subprocess; programs cannot call the RoboCasa robot_action (actor "
                   "only), so skipping them changes no physics",
    "program_status": "reads a program_run job, which is not replayed",
}
# Dict keys dropped (at any depth of a JSON text item) before a replayed reply is compared with the recorded one. A key
# is split into lower-case tokens at '_', '-', '.' and camelCase boundaries; every key no rule names is compared.
NORMALISATION = {
    "wall_clock_instant": "keys whose last token is 'at', or with a token 'timestamp' or 'utc': UTC instants of the "
                          "run's own clock (captured_at, created_at, fetched_at, started_at, finished_at, ...)",
    "wall_clock_span": "keys with a token 'elapsed', 'wall', 'duration' or 'latency', a last token 'ms', or a token "
                       "'time' unless the first token is 'sim' (sim_time_s is the simulated clock and is compared): "
                       "wall-clock durations and budgets (elapsed_s, latency_s, build_ms, ...)",
    "generated_id": "keys whose last token is 'id' or 'uuid' (observation_id, action_id, frame_id, tool_call_id, "
                    "plan_id, ...): identifiers minted per run; the stable ones (camera_id, robot_model_id) are fixed "
                    "by the configuration, so dropping them hides nothing",
    "digest": "keys with a token 'sha', 'sha256' (and other sizes), 'md5', 'digest', 'hash', 'checksum' or "
              "'fingerprint', and byte_size: identities and sizes of encoded artifacts",
    "ref": "keys whose last token is 'ref' or 'refs': Store artifact references",
    "clock_domain": "the clock_domain label, which embeds the environment instance id",
    "float": "every float is rounded to 6 decimals (-0.0 becomes 0.0; a non-finite float becomes its repr)",
    "content_items": "a reply is compared as its success flag plus its text items in order: a JSON text item is "
                     "parsed (object key order is ignored) and normalised, any other text is compared verbatim; image "
                     "items are not compared (their bytes come from the renderer and which views are attached follows "
                     "image-delivery state); their counts are reported per call",
}
EXIT_FAILED, EXIT_REFUSED = 2, 4
DEFAULT_IDENTITY = dict(run_id="robocasa-replay", episode_id="ep-replay", env_instance_id="env-replay", env_generation=1)
# Fields of the worker's close report (RobotProcess.close) copied into result.json: the close acknowledgement, whether
# the native environment closed (and the exception type when its close raised), process and reader exit.
WORKER_CLOSE_FIELDS = ("native_close_acknowledged", "environment_close_completed", "environment_close_error",
                       "process_exit_confirmed", "reader_exit_confirmed", "forced_termination", "exit_mode",
                       "returncode", "errors")
_INSTANT_TOKENS = frozenset({"timestamp", "utc"})
_SPAN_TOKENS = frozenset({"elapsed", "wall", "duration", "latency"})
_DIGEST_TOKENS = frozenset({"sha", "sha1", "sha224", "sha256", "sha384", "sha512", "md5", "digest", "digests", "hash",
                            "hashes", "checksum", "checksums", "fingerprint", "fingerprints"})


class ReplayRefused(ValueError):
    """The replay refuses to start; nothing has been written."""


# --------------------------------------------------------------------------
# Normalisation and comparison (pure)
# --------------------------------------------------------------------------

def key_tokens(key):
    """Lower-case tokens of a dict key, split at '_', '-', '.' and camelCase boundaries."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    return [token for token in re.split(r"[^a-z0-9]+", spaced.lower()) if token]


def volatile_rule(key):
    """The NORMALISATION rule that drops ``key``, or None when the key is compared."""
    if not isinstance(key, str):
        return None
    tokens = key_tokens(key)
    if not tokens:
        return None
    present = set(tokens)
    if tokens[-2:] == ["clock", "domain"]:
        return "clock_domain"
    if tokens[-1] == "at" or present & _INSTANT_TOKENS:
        return "wall_clock_instant"
    if present & _SPAN_TOKENS or tokens[-1] == "ms" or ("time" in present and tokens[0] != "sim"):
        return "wall_clock_span"
    if tokens[-1] in ("id", "uuid"):
        return "generated_id"
    if present & _DIGEST_TOKENS or tokens[-2:] == ["byte", "size"]:
        return "digest"
    if tokens[-1] in ("ref", "refs"):
        return "ref"
    return None


def normalise(value):
    """``value`` with every NORMALISATION key dropped and every float rounded to 6 decimals."""
    if isinstance(value, dict):
        return {key: normalise(item) for key, item in value.items() if volatile_rule(key) is None}
    if isinstance(value, list):
        return [normalise(item) for item in value]
    if isinstance(value, float):
        return round(value, 6) + 0.0 if math.isfinite(value) else repr(value)
    return value


def compared_reply(reply):
    """(compared form, media item count) of one tool reply as the Codex client wrote it ({success, contentItems});
    anything else (a JSON-RPC error) is compared whole, normalised."""
    if not isinstance(reply, dict) or "contentItems" not in reply:
        return dict(reply=normalise(reply)), 0
    text, media = [], 0
    for item in reply.get("contentItems") or ():
        if isinstance(item, dict) and item.get("type") == "inputText" and isinstance(item.get("text"), str):
            try:
                text.append(normalise(json.loads(item["text"])))
            except ValueError:
                text.append(item["text"])
        else:
            media += 1
    return dict(success=reply.get("success"), text=text), media


def canonical_form(value):
    """The exact JSON text two compared forms must share (types count: true is not 1, 1 is not 1.0)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def same_reply(recorded, replayed):
    return canonical_form(recorded) == canonical_form(replayed)


# --------------------------------------------------------------------------
# The recording (read only)
# --------------------------------------------------------------------------

def _read_json(path):
    """A JSON document opened read-only; None when the file is absent."""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _rpc_key(identifier):
    return json.dumps(identifier, sort_keys=True)


class Recording:
    """Read-only view of a recorded run directory: codex-raw.jsonl, manifest.json, summary.json and
    effective_config.json. Files are only opened for reading, and nothing is created below the directory."""

    def __init__(self, root):
        root = Path(root).expanduser()
        if not root.is_dir():
            raise ReplayRefused(f"recording_not_a_directory: {root}")
        self.root = root.resolve()
        self.raw_path = self.root / "codex-raw.jsonl"
        if not self.raw_path.is_file():
            raise ReplayRefused(f"recording_without_codex_raw: {self.raw_path}")
        try:
            self.manifest = _read_json(self.root / "manifest.json") or {}
            self.summary = _read_json(self.root / "summary.json") or {}
            config = _read_json(self.root / "effective_config.json")
        except ValueError as error:
            raise ReplayRefused(f"recording_json_unreadable: {error}") from None
        self.effective_config = config if isinstance(config, dict) else (self.manifest.get("effective_config") or {})
        self.timeline, self.calls, self.unanswered, self.unparsed_lines = self._read_raw()

    def _read_raw(self):
        """Tool calls in arrival order, each with its recorded reply, interleaved with the native context compactions.

        A call is an ``item/tool/call`` request the app-server sent (not a sent message); its reply is the later sent
        message with the same JSON-RPC id and a ``result``. Calls never answered are listed apart and not replayed."""
        timeline, calls, pending, unparsed = [], [], {}, 0
        with self.raw_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    unparsed += 1
                    continue
                message = record.get("message") if isinstance(record, dict) else None
                if not isinstance(message, dict):
                    continue
                direction, method = record.get("direction"), message.get("method")
                if method == "item/tool/call" and direction != "sent" and "id" in message:
                    params = message.get("params") if isinstance(message.get("params"), dict) else {}
                    call = dict(rpc_id=message["id"], params=params, reply=None, answered=False)
                    pending[_rpc_key(message["id"])] = call
                    timeline.append(("call", call))
                elif (direction == "sent" and method is None and _rpc_key(message.get("id")) in pending
                      and ("result" in message or "error" in message)):
                    call = pending.pop(_rpc_key(message.get("id")))
                    call.update(answered=True, reply=message["result"] if "result" in message
                                else dict(rpc_error=message["error"]))
                elif method in ("item/started", "item/completed") and direction != "sent":
                    params = message.get("params") if isinstance(message.get("params"), dict) else {}
                    item = params.get("item")
                    if isinstance(item, dict) and item.get("type") == "contextCompaction":
                        timeline.append(("context_compaction", dict(thread_id=params.get("threadId"),
                                                                    item_id=item.get("id"), phase=method)))
        unanswered = []
        for kind, entry in timeline:
            if kind != "call":
                continue
            if entry["answered"]:
                entry["call"] = len(calls)
                calls.append(entry)
            else:
                unanswered.append(dict(rpc_id=entry["rpc_id"], tool=entry["params"].get("tool")))
        timeline = [(kind, entry) for kind, entry in timeline if kind != "call" or entry["answered"]]
        return timeline, calls, unanswered, unparsed

    def episode(self):
        """Task, split, seed, layout, GPU, run identity and actor thread of the recorded episode."""
        from ...core.contracts import IDENTITY
        manifest, config = self.manifest, self.effective_config
        run = config.get("run") or {}
        capabilities = manifest.get("capabilities") or {}

        def first(*values):
            return next((value for value in values if value is not None), None)
        task = first(manifest.get("task"), run.get("task"), capabilities.get("task"))
        seed = first(manifest.get("seed"), run.get("seed"), capabilities.get("seed"))
        if not isinstance(task, str) or not task or type(seed) is not int:
            raise ReplayRefused("recording_without_task_and_seed: manifest.json or effective_config.json must name them")
        thread_id = manifest.get("thread_id") or next(
            (call["params"].get("threadId") for call in self.calls if call["params"].get("threadId")), None)
        return dict(task=task, seed=seed, layout_id=first(manifest.get("layout_id"), run.get("layout_id"), 0),
                    split=first((config.get("robocasa") or {}).get("split"), capabilities.get("split"),
                                (config.get("backend") or {}).get("split")),
                    gpu=run.get("gpu"), thread_id=thread_id,
                    identity={key: manifest[key] for key in IDENTITY} if all(key in manifest for key in IDENTITY) else None)

    def host_paths(self):
        """The recorded RPent checkout, RoboCasa interpreter and asset tree (v1 kept the assets under backend)."""
        backend, robocasa = self.effective_config.get("backend") or {}, self.effective_config.get("robocasa") or {}
        return dict(root=backend.get("root"), python=backend.get("python"),
                    assets=robocasa.get("assets_path") or backend.get("assets_path"))

    def recorded(self):
        native = self.summary.get("native_episode") or {}
        return dict(recorded_native_steps=native.get("native_action_count"),
                    recorded_success=self.summary.get("task_success"),
                    recorded_termination=self.summary.get("termination_reason"))

    def fingerprint(self):
        """Every directory and file below the recording with its size and mtime (symlinks not followed), hashed."""
        digest, entries = hashlib.sha256(), 0
        for directory, names, files in os.walk(self.root):
            names.sort()
            for name in sorted(names) + sorted(files):
                path = os.path.join(directory, name)
                try:
                    stat = os.lstat(path)
                except FileNotFoundError:
                    continue
                digest.update(f"{os.path.relpath(path, self.root)}\0{stat.st_mode}\0{stat.st_size}\0"
                              f"{stat.st_mtime_ns}\n".encode("utf-8", "surrogateescape"))
                entries += 1
        return dict(entries=entries, sha256=digest.hexdigest())


# --------------------------------------------------------------------------
# Write guard, configuration and the runtime the Workbench would build
# --------------------------------------------------------------------------

def check_work_dir(work, recording_root):
    """The resolved work directory, refused when it is (or is inside) the recording, contains it, or holds anything."""
    work = Path(work).expanduser().resolve()
    if work == recording_root or work.is_relative_to(recording_root):
        raise ReplayRefused(f"work_dir_inside_recording: {work} (the recording is never written)")
    if recording_root.is_relative_to(work):
        raise ReplayRefused(f"recording_inside_work_dir: {recording_root} is below {work}")
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise ReplayRefused(f"work_dir_not_empty: {work} (every replay writes a fresh directory)")
    return work


def check_writable_paths(config, work, recording_root):
    """Fail closed: every directory the replay's run writes is inside the work directory, never in the recording."""
    for name, value in (("run.run_dir", config.run.run_dir), ("features.grasp_memory_dir", config.features.grasp_memory_dir),
                        ("scene.root", config.scene.root)):
        path = Path(value).expanduser().resolve()
        if not path.is_relative_to(work) or path.is_relative_to(recording_root):
            raise ReplayRefused(f"replay_path_outside_work_dir: {name}={path}")


def parse_motion_patch(value):
    """--motion-patch: inline JSON (leading '{' or '[') or a JSON file; validated before anything starts."""
    if value is None:
        return None
    from .robocasa_probe_worker import validate_motion_patch
    try:
        if value.lstrip().startswith(("{", "[")):
            patch = json.loads(value)
        elif Path(value).expanduser().is_file():
            patch = json.loads(Path(value).expanduser().read_text())
        else:
            raise ReplayRefused(f"motion_patch_unreadable: {value!r} is neither inline JSON nor a file")
    except ValueError as error:
        if isinstance(error, ReplayRefused):
            raise
        raise ReplayRefused(f"motion_patch_unreadable: {error}") from None
    try:
        return validate_motion_patch(patch)
    except ValueError as error:
        raise ReplayRefused(str(error)) from None


def replay_config(config_path, recording, episode, work, *, backend_root=None, robocasa_python=None, assets=None,
                  gpu=None):
    """The replay's Config, loaded as the gateway loads a run's (defaults, configs/auriga.json, the local config when
    present, ``config_path``) with the recorded episode (task, seed, layout, split, GPU), private paths in ``work``
    and the host paths: each from its CLI option, else the recording's effective config, else the loaded config.
    Returns (config, path of the layered local config or None)."""
    from ...core import config as configuration
    recorded = recording.host_paths()
    run = dict(task=episode["task"], seed=episode["seed"], layout_id=episode["layout_id"], run_dir=str(work / "run"))
    if gpu is not None or episode["gpu"] is not None:
        run["gpu"] = gpu if gpu is not None else episode["gpu"]
    overrides = dict(run=run, features=dict(grasp_memory_dir=str(work / "memory")), scene=dict(root=str(work / "scene")))
    backend = {key: str(Path(value).expanduser()) for key, value in (("root", backend_root or recorded["root"]),
                                                                     ("python", robocasa_python or recorded["python"]))
               if value}
    if backend:
        overrides["backend"] = backend
    robocasa = {}
    if episode["split"]:
        robocasa["split"] = episode["split"]
    if assets or recorded["assets"]:
        robocasa["assets_path"] = str(Path(assets or recorded["assets"]).expanduser())
    if robocasa:
        overrides["robocasa"] = robocasa
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise ReplayRefused(f"config_not_found: {path}")
    config = configuration.Config.load(path, environ={}, overrides=overrides)
    if config.backend.environment != "robocasa":
        raise ReplayRefused(f"replay_requires_a_robocasa_config: backend.environment={config.backend.environment}")
    local = configuration.LOCAL_CONFIG_PATH
    return config, (str(local) if local.exists() else None)


def route_worker(robot, added):
    """Start the replay-only entry ``robocasa_probe_worker`` in place of the worker module (same arguments, same
    protocol), with the ``added`` variables in the worker's environment."""
    launch, added = robot.start_process, dict(added)

    def start_process(command, *, cwd, environment):
        index = command.index("-m") if "-m" in command else -1
        if index < 0 or command[index + 1] != WORKER_MODULE:
            raise RuntimeError(f"replay_unexpected_worker_command: {command[:4]}")
        command = command[:index + 1] + [PROBE_MODULE] + command[index + 2:]
        return launch(command, cwd=cwd, environment=dict(environment, **added))
    robot.start_process = start_process
    return robot


class ReplayRuntime:
    """The objects a Workbench builds for ``config`` (apps/gateway/workbench.py), without an agent session: the
    configured tool specs, the run Store, the RoboCasa backend (its worker not started yet), the grasp-memory Store and
    the Harness with the Workbench's arguments and Codex delivery channels."""

    def __init__(self, config, episode, *, worker_environment=None):
        from ..gateway.workbench import _configured_tool_specs
        from ...core.observation_policy import has_calibration
        from ...core.storage.images import store_image_settings
        from ...core.storage.store import Store
        from ...robot.backends.factory import create_backend
        from ...runtime.harness import Harness, REMINDER_IN_COMPACT_REQUEST
        if not has_calibration(config.features.observation_profile):
            config = config.with_overrides({"features": {"motion_review": False, "robotic_view": False,
                                                         "stereo_guide": False}})
        owner = SimpleNamespace(harness=None)
        specs = _configured_tool_specs(config, (), owner)
        run_dir = Path(config.run.run_dir)
        self.store = Store(run_dir, dict(episode["identity"] or DEFAULT_IDENTITY))
        self.memory = self.robot = self.harness = None
        try:
            features = config.features
            self.robot = create_backend(task=config.run.task, gpu_id=config.run.gpu, seed=config.run.seed,
                                        layout_id=config.run.layout_id, run_dir=run_dir / "private" / "robot",
                                        observation_profile=features.observation_profile,
                                        tracking_guard=features.tracking_guard, joint_replan=features.joint_replan,
                                        config=config)
            if worker_environment:
                route_worker(self.robot, worker_environment)
            config = config.with_overrides({"images": store_image_settings(self.store, config.images.to_dict())})
            self.memory = Store(Path(config.features.grasp_memory_dir).expanduser().resolve(), self.store.identity)
            self.harness = owner.harness = Harness(
                self.store, self.robot, config.run.max_actions, actor_payload_profile=features.actor_payload_profile,
                enable_wait=features.enable_wait, observation_profile=features.observation_profile,
                motion_review=config.features.motion_review, grasp_memory_store=self.memory,
                vision_compare=features.vision_compare, config=config, task_plan_required=True, tool_specs=specs)
        except BaseException:
            self.close()
            raise
        # Codex delivery channels (a RoboCasa run requires the Codex backend).
        self.harness.delivery_channel = "codex_tool"
        self.harness.decision_reminder_channel = REMINDER_IN_COMPACT_REQUEST
        self.config = config
        self.deferred_tools = frozenset()
        self._client = SimpleNamespace(tool_handler=self.dispatch, store=self.store)

    def start(self, thread_id):
        """Workbench.start's Harness steps before the first actor turn, in its order: the program runner, harness.start
        (worker start and first observation), the startup capability read and robot-information read through the
        actor delivery path, the session's actor catalogue (its deferred tools), the actor thread, and the projection
        of the delivered capabilities onto its context."""
        from ...runtime.programs.runner import ProgramRunner
        harness = self.harness
        harness.programs = ProgramRunner(harness.program_services())
        harness.start()
        capabilities = harness.invoke("robot_capabilities", {"detail": "summary"},
                                      {"tool_call_id": "initialize-capabilities"}, role="actor")
        harness.actor_output.present(capabilities)
        if callable(getattr(harness, "robot_information", None)):
            harness.actor_output.present(harness.robot_information())
        # The actor catalogue the session starts with names the tools Codex calls in its dynamic-tool namespace.
        self.deferred_tools = frozenset(tool["name"] for tool in harness.tool_registry.catalog(harness, role="actor")
                                        if tool.get("deferLoading", False))
        harness.thread_id = thread_id
        harness.model_proxy = None
        harness.context_epoch_volatile = False      # Codex delivers deltas
        harness._capability_delivery.project(harness.capabilities, epoch=harness._model_context_epoch(),
                                             current_action_budget=harness.action_budget())

    def dispatch(self, params):
        """CodexSession's tool callback: the native namespace check (a deferred tool is called in the dynamic-tool
        namespace, every other tool in none), then Harness.handle_tool."""
        from ...cortex.session.codex import DYNAMIC_TOOL_NAMESPACE
        namespace = DYNAMIC_TOOL_NAMESPACE if params.get("tool") in self.deferred_tools else None
        if params.get("namespace") != namespace:
            raise ValueError("native_tool_call_namespace_mismatch")
        return self.harness.handle_tool(params)

    def reply(self, params):
        """What this tree's Codex client writes back for one ``item/tool/call`` (RecordedClient._approval)."""
        from ...cortex.session.codex import RecordedClient
        return RecordedClient._approval(self._client, "item/tool/call", params)

    def context_compaction(self, marker):
        """A recorded native contextCompaction of the actor thread: the image-context epoch CodexSession sets."""
        if marker["thread_id"] == self.harness.thread_id:
            self.store.set_state("runtime", "image_context_epoch", dict(
                source="native_context_compaction", thread_id=marker["thread_id"], item_id=marker["item_id"],
                phase=marker["phase"]))

    def close(self):
        """Close the programs, the worker (its exit evidence is returned) and both Stores."""
        report = None
        try:
            if self.harness is not None and self.harness.programs is not None:
                self.harness.programs.close()
        finally:
            try:
                if self.robot is not None:
                    report = self.robot.close()
            finally:
                for store in (self.store, self.memory):
                    if store is not None:
                        store.close()
        return report


# --------------------------------------------------------------------------
# Replay and summary
# --------------------------------------------------------------------------

def tree_identity():
    """The checkout this module runs from: root, git HEAD and whether tracked files differ from it."""
    root = Path(__file__).resolve().parents[3]
    revision = dirty = None
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        revision = (head.stdout.strip() or None) if head.returncode == 0 else None
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=20)
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return dict(root=str(root), revision=revision, dirty=dirty)


def read_probe(path):
    """first_success_step, the last native step count (final when the worker closed) and probe errors."""
    probe = dict(first_success_step=None, native_steps=None, final=False, errors=[])
    if not Path(path).is_file():
        return probe
    for line in Path(path).read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            probe["errors"].append("unparsed_probe_line")
            continue
        if "first_success_step" in record and probe["first_success_step"] is None:
            probe["first_success_step"] = record["first_success_step"]
        if "native_steps" in record and "probe_error" not in record:
            probe.update(native_steps=record["native_steps"], final=bool(record.get("final")))
        if "probe_error" in record:
            probe["errors"].append(record["probe_error"])
    return probe


def run_replay(arguments):
    """Replay one recording into a fresh work directory; returns the exit code (0 completed, 2 failed, 4 refused)."""
    started = time.monotonic()
    try:
        recording = Recording(arguments.run)
        work = check_work_dir(arguments.work, recording.root)
        motion_patch = parse_motion_patch(arguments.motion_patch)
        episode = recording.episode()
        if episode["thread_id"] is None and recording.calls:
            raise ReplayRefused("recording_without_actor_thread")
        config, local_config = replay_config(arguments.config, recording, episode, work,
                                             backend_root=arguments.backend_root,
                                             robocasa_python=arguments.robocasa_python, assets=arguments.assets,
                                             gpu=arguments.gpu)
        check_writable_paths(config, work, recording.root)
    except (ReplayRefused, ValueError, OSError) as error:
        print(f"robocasa_tool_replay refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    before = recording.fingerprint()
    work.mkdir(parents=True, exist_ok=True)
    (work / "effective_config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    probe_path = work / "probe.jsonl" if arguments.probe_success else None
    progress_path = work / "progress.jsonl" if arguments.record_progress else None
    worker_environment = None
    if probe_path is not None or motion_patch is not None or progress_path is not None:
        from .robocasa_probe_worker import MOTION_PATCH_ENVIRONMENT, PROBE_ENVIRONMENT, PROGRESS_ENVIRONMENT
        worker_environment = {}
        if probe_path is not None:
            worker_environment[PROBE_ENVIRONMENT] = str(probe_path)
        if motion_patch is not None:
            worker_environment[MOTION_PATCH_ENVIRONMENT] = json.dumps(motion_patch, sort_keys=True)
        if progress_path is not None:
            worker_environment[PROGRESS_ENVIRONMENT] = str(progress_path)
    result = dict(schema=SCHEMA, status="running", case=recording.root.name, recording=str(recording.root),
                  work=str(work), tree=tree_identity(),
                  config=dict(path=str(Path(arguments.config).expanduser().resolve()), local_config=local_config),
                  episode=dict(task=config.run.task, split=config.robocasa.split, seed=config.run.seed,
                               layout_id=config.run.layout_id),
                  gpu=config.run.gpu, worker_module=PROBE_MODULE if worker_environment else WORKER_MODULE,
                  probe_success=probe_path is not None, motion_patch=motion_patch,
                  record_progress=progress_path is not None, model_calls=0,
                  normalisation=NORMALISATION, skipped_tools=sorted(SKIPPED_TOOLS),
                  recorded_calls=len(recording.calls), unanswered_calls=recording.unanswered,
                  unparsed_raw_lines=recording.unparsed_lines, **recording.recorded())
    compared = identical = 0
    first = None
    skipped = Counter()
    runtime = None
    try:
        runtime = ReplayRuntime(config, episode, worker_environment=worker_environment)
        runtime.start(episode["thread_id"])
        with (work / "replies.jsonl").open("w", encoding="utf-8") as replies:
            for kind, entry in recording.timeline:
                if kind == "context_compaction":
                    runtime.context_compaction(entry)
                    continue
                tool = entry["params"].get("tool")
                if tool in SKIPPED_TOOLS:
                    skipped[tool] += 1
                    replies.write(json.dumps(dict(call=entry["call"], rpc_id=entry["rpc_id"], tool=tool, skipped=True,
                                                  reason=SKIPPED_TOOLS[tool])) + "\n")
                    continue
                if arguments.max_calls is not None and compared >= arguments.max_calls:
                    result["truncated_at_call"] = entry["call"]
                    break
                params = json.loads(json.dumps(entry["params"]))
                replay_error = None
                try:
                    reply = runtime.reply(params)
                except Exception as error:   # the client could not even form a reply: a divergence, not a crash
                    reply, replay_error = None, f"{type(error).__name__}: {error}"
                recorded_form, recorded_media = compared_reply(entry["reply"])
                replay_form, replay_media = (compared_reply(reply) if replay_error is None
                                             else (dict(replay_error=replay_error), 0))
                same = same_reply(recorded_form, replay_form)
                identical += same
                if not same and first is None:
                    first = dict(call=entry["call"], compared=compared, rpc_id=entry["rpc_id"], tool=tool)
                replies.write(json.dumps(dict(call=entry["call"], compared=compared, rpc_id=entry["rpc_id"], tool=tool,
                                              skipped=False, same_as_recorded=same,
                                              media_items=[recorded_media, replay_media],
                                              recorded=recorded_form, replay=replay_form), ensure_ascii=False) + "\n")
                replies.flush()
                compared += 1
        harness = runtime.harness
        terminal = harness.episode_terminal or {}
        result.update(status="completed", harness_episode_done=harness.episode_done.is_set(),
                      replay_native_steps=harness.native_action_count,
                      replay_episode_end=dict(reason=terminal.get("reason"),
                                              native_action_count=terminal.get("native_action_count"))
                      if harness.episode_done.is_set() else None)
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        if result["status"] == "running":       # interrupted (KeyboardInterrupt, SystemExit)
            result.update(status="interrupted")
        if runtime is not None:
            try:
                close = runtime.close() or {}
                result["worker_close"] = {key: close[key] for key in WORKER_CLOSE_FIELDS if key in close}
            except Exception as error:
                result.update(status="failed", error=result.get("error") or f"close_failed: {type(error).__name__}: {error}")
        result.update(calls=compared, identical_calls=identical, first_divergent_call=first, skipped_calls=dict(skipped),
                      probe=read_probe(probe_path) if probe_path is not None else None,
                      progress_records=(len(progress_path.read_text().splitlines()) if progress_path.is_file()
                                        else 0) if progress_path is not None else None,
                      wall_s=round(time.monotonic() - started, 1))
        unchanged = recording.fingerprint() == before
        result["recording_unchanged"] = unchanged
        if not unchanged:
            result.update(status="failed", error="recording_changed_during_replay: the recording must be a sealed run")
        (work / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(summarize_replay(work)))
    return 0 if result["status"] == "completed" else EXIT_FAILED


def summarize_replay(directory):
    """One summary of a replay directory, recomputed from replies.jsonl (so a replay that never finished is
    summarized too; a torn last line is ignored) plus result.json and probe.jsonl when present."""
    directory = Path(directory)
    result = _read_json(directory / "result.json") or {}
    compared = identical = 0
    first = None
    skipped = Counter()
    replies = directory / "replies.jsonl"
    if replies.is_file():
        for line in replies.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:          # the last line of a replay that was killed while writing it
                continue
            if row.get("skipped"):
                skipped[row.get("tool")] += 1
                continue
            same = row.get("same_as_recorded") is True
            identical += same
            if not same and first is None:
                first = dict(call=row.get("call"), compared=row.get("compared"), tool=row.get("tool"))
            compared += 1
    probe = result.get("probe") or (read_probe(directory / "probe.jsonl") if (directory / "probe.jsonl").is_file()
                                    else {})
    return dict(replay=directory.name, case=result.get("case"), status=result.get("status", "incomplete"),
                calls=compared, identical_calls=identical, first_divergent_call=first, skipped_calls=dict(skipped),
                first_success_step=probe.get("first_success_step"), probe_native_steps=probe.get("native_steps"),
                replay_native_steps=result.get("replay_native_steps"),
                recorded_native_steps=result.get("recorded_native_steps"),
                recorded_success=result.get("recorded_success"))


def replay_directories(paths):
    """Each path that is a replay directory (it holds replies.jsonl or result.json), else its replay subdirectories."""
    found = []
    for path in map(Path, paths):
        if (path / "replies.jsonl").is_file() or (path / "result.json").is_file():
            found.append(path)
        elif path.is_dir():
            found += [child for child in sorted(path.iterdir())
                      if child.is_dir() and ((child / "replies.jsonl").is_file() or (child / "result.json").is_file())]
    return found


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["summarize"]:
        parser = argparse.ArgumentParser(prog="robocasa_tool_replay summarize",
                                         description="One JSON line per replay directory.")
        parser.add_argument("paths", nargs="+", help="replay directories, or directories holding replay directories")
        arguments = parser.parse_args(argv[1:])
        directories = replay_directories(arguments.paths)
        for directory in directories:
            print(json.dumps(summarize_replay(directory)))
        return 0 if directories else 1
    parser = argparse.ArgumentParser(prog="robocasa_tool_replay", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="recorded run directory (codex-raw.jsonl, manifest.json, ...); "
                                                     "only read")
    parser.add_argument("--work", required=True, help="new or empty output directory outside the recording")
    parser.add_argument("--config", required=True, help="new-layout config file, e.g. configs/robocasa-v1-parity.json")
    parser.add_argument("--backend-root", help="RPent checkout (backend.root); default the recording's, else the config's")
    parser.add_argument("--robocasa-python", help="RoboCasa interpreter (backend.python); default the recording's, "
                                                  "else the config's")
    parser.add_argument("--assets", help="RoboCasa asset tree (robocasa.assets_path); default the recording's, else "
                                         "the config's")
    parser.add_argument("--gpu", type=int, help="physical GPU of the worker (run.gpu); default the recording's")
    parser.add_argument("--max-calls", type=int, help="replay at most this many compared calls")
    parser.add_argument("--probe-success", action="store_true",
                        help="run the worker through robocasa_probe_worker: record the first native step after which "
                             "env._check_success() holds and the final native step count (observer only)")
    parser.add_argument("--motion-patch", help="research only: JSON object (or file) of motion constants for the "
                                               "worker (robocasa_probe_worker.MOTION_PATCH)")
    parser.add_argument("--record-progress", action="store_true",
                        help="run the worker through robocasa_probe_worker: write <work>/progress.jsonl, one record per "
                             "arm motion with the slow-progress stop (robocasa.motion_early_stop) armed in the mode "
                             "'observe', which stops nothing; read it with scripts/robocasa_early_stop_eval.py traces")
    arguments = parser.parse_args(argv)
    if arguments.max_calls is not None and arguments.max_calls < 0:
        parser.error("--max-calls must be >= 0")
    return run_replay(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
