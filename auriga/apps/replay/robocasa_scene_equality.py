"""Model-free scene-equality check of ``robocasa.trial_protocol=official_sequential`` against the official loop.

Per task, on the official simulator stack (RoboCasa 1.0.1 with its numpy and MuJoCo pins and the counter fixture's
insertion-ordered geoms), every process this app starts with ``PYTHONHASHSEED=0`` and one numeric thread
(``trial.TRIAL_ENVIRONMENT``):

* ``reference``: the official openpi loop itself, in one process: ``np.random.seed(seed)``, then
  ``gymnasium.make("robocasa/<task>", split=split, seed=seed)`` with its own defaults (camera observations on), and per
  trial k the random state before the reset, ``env.reset()``, the scene fingerprint, the trial's scripted steps of the
  hold action through the gym ``step`` (ended by the first ``info["success"]``, as the loop ends a trial), the random
  state and the physics fingerprint after them.
* ``worker``: per trial one fresh process (``trial``) running the real ``RoboCasaAdapter`` under official_sequential:
  the worker's own bootstrap (stack check, the predecessor's snapshot verified and restored, ``OfficialKitchen``
  construction, the trial's reset), the fingerprint after it, one observation and one observation-record write (renders
  run as in a trial), the same scripted steps of ``MotionExecutor.hold_action`` through the counted ``env.step``, then
  ``finish_trial`` for a step count ``H`` (hold to the horizon or a success) or ``close`` (an unended snapshot). Its
  random state before the reset is the kitchen's, after its last step the snapshot's; its physics fingerprint is taken
  after the last step, before the close.
* ``compare``: per trial the scene fingerprints, the ``env.rng`` states before the reset and after the steps, the
  physics fingerprints after the steps, the step counts and the successes must be equal; the numpy global state is
  reported (its draws only colour invisible collision geoms, and the reference seeds it once per process, as a one-task
  official invocation), and so is whether the exact simulation state bytes after the steps agree.

A step specification is one entry per trial, comma separated: a number of hold steps, or ``H`` for the task's horizon,
e.g. ``0,5,H,20`` (four trials; the defaults cover no steps, a few, the full horizon and a padding-free unended trial).
``--rpent-trial0`` also fingerprints trial 0 of the independent path (RPent's facade, two resets in one process),
which should equal the reference trial 0.

The scene fingerprint (``scene_fingerprint``): the episode metadata (instruction, layout and style ids, object configs
with asset-relative model paths, fixture references, camera configs, the robot base's initial pose), every object's
free-joint pose, the full ``qpos`` and ``qvel`` vectors after the reset's settling, all rounded to 1e-4, and the sha256
of the model XML with its ``rgba`` attributes removed (the numpy global state colours collision geoms). The physics
fingerprint (``physics_fingerprint``): the simulation time, ``qpos``, ``qvel`` and ``act`` after the trial's last step,
rounded to 1e-4, with the sha256 of their exact bytes (reported, not compared: the reference renders camera
observations between steps, which reads the simulation only).

    python -m auriga.apps.replay.robocasa_scene_equality run --tasks CloseFridge,PreSoakPan --split pretrain --seed 7 \
        --steps 0,5,H,20 --gpus 1,2 --per-gpu 2 --backend-root <RPent checkout> --assets <asset tree> --out <new dir>

Runs under the RoboCasa interpreter (Python 3.10); module-level imports are the standard library and the worker's own.
The comparison (``compare_trials``) and the step specification are pure and tested on the CPU; the simulator runs are
for the GPU host. Usage and outputs: docs/development/robocasa.md (Official sequential protocol).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue as slot_queue
import re
import subprocess
import sys
import time

SCHEMA = "auriga-robocasa-scene-equality-v1"
MODULE = "auriga.apps.replay.robocasa_scene_equality"
DIGITS = 4
DEFAULT_STEPS = "0,5,H,20"
# The official condition's worker settings (configs/robocasa-official.json), as RobotBackend.command passes them: the
# compliant settings and the development condition's receipt, motion and carry-safety flags (none of which draws a
# random number or steps the kitchen outside a stage program).
WORKER_SETTINGS = (("--robot-model-id", "panda-omron"), ("--observation-profile", "rgb_proprio_v1"),
                   ("--success-check", "every_step"), ("--horizon", "official"), ("--cameras", "official_v1"),
                   ("--state-record", "observation_v1"), ("--episode-identity", "instruction_only"))
WORKER_FLAGS = ("--object-table", "--stage-step-receipts", "--preview-step-estimates", "--speed-control",
                "--step-economy", "--carry-safety")
RGBA = re.compile(r'\s+rgba="[^"]*"')


# ---------------------------------------------------------------------------------------------------------------
# Pure parts: step specification, fingerprint normalisation, comparison
# ---------------------------------------------------------------------------------------------------------------

def parse_steps(spec):
    """``"0,5,H,20"`` -> ``[0, 5, "H", 20]``: one entry per trial, a nonnegative step count or ``H`` (the horizon)."""
    values = []
    for item in str(spec).split(","):
        item = item.strip()
        if item == "H":
            values.append("H")
        elif re.fullmatch(r"[0-9]+", item):
            values.append(int(item))
        else:
            raise ValueError("invalid_step_specification: " + repr(spec))
    if not values:
        raise ValueError("invalid_step_specification: " + repr(spec))
    return values


def step_limit(entry, horizon):
    """The env.step calls a trial of ``entry`` may make: the horizon for ``H``, else the count capped by it."""
    return int(horizon) if entry == "H" else min(int(entry), int(horizon))


def relative_asset(text):
    """An asset path made machine-independent: from its ``objects``, ``fixtures``, ``textures`` or ``arenas`` part on,
    else its last four parts; other strings unchanged."""
    if not isinstance(text, str) or "/" not in text:
        return text
    parts = [part for part in text.split("/") if part]
    for anchor in ("objects", "fixtures", "textures", "arenas"):
        if anchor in parts:
            return "/".join(parts[parts.index(anchor):])
    return "/".join(parts[-4:])


def normalise(value, digits=DIGITS):
    """JSON form of a fingerprint part: dicts by sorted key, sequences and arrays as lists, floats rounded (``-0.0`` is
    ``0.0``), asset paths relative, other objects by type name."""
    if isinstance(value, dict):
        return {str(key): normalise(item, digits) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return normalise(value.tolist(), digits)
    if isinstance(value, (list, tuple)):
        return [normalise(item, digits) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        rounded = round(value, digits)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, str):
        return relative_asset(value)
    return type(value).__name__


def first_difference(left, right, path="$"):
    """The first path at which two normalised fingerprints differ, or None when equal."""
    if type(left) is not type(right):
        return path
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}.{key}"
            found = first_difference(left[key], right[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return f"{path}[len {len(left)} != {len(right)}]"
        for index, (one, two) in enumerate(zip(left, right)):
            found = first_difference(one, two, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if left == right else path


def compare_trials(reference, worker, rpent=None):
    """Per-trial equality of a reference run and a worker chain (their ``trials`` lists, in trial order), and of an
    optional independent-path trial 0. A trial is equal when its fingerprints, its env.rng states before the reset and
    after the steps, its step count and its success agree; the numpy global states are reported only."""
    rows = []
    references, candidates = reference.get("trials") or [], worker.get("trials") or []
    for index in range(max(len(references), len(candidates))):
        ref = references[index] if index < len(references) else None
        cand = candidates[index] if index < len(candidates) else None
        if ref is None or cand is None or ref.get("error") or cand.get("error"):
            rows.append(dict(trial_index=index, equal=False, status="missing_or_failed",
                             reference_error=(ref or {}).get("error", "missing" if ref is None else None),
                             worker_error=(cand or {}).get("error", "missing" if cand is None else None)))
            continue
        physics = (ref.get("physics_after_steps") or {}, cand.get("physics_after_steps") or {})
        checks = dict(fingerprint=ref["fingerprint"] == cand["fingerprint"],
                      env_rng_before_reset=ref["rng_before_reset"]["env_rng"] == cand["rng_before_reset"]["env_rng"],
                      env_rng_after_steps=ref["rng_after_steps"]["env_rng"] == cand["rng_after_steps"]["env_rng"],
                      physics_after_steps=bool(physics[0].get("state")) and physics[0].get("state") == physics[1].get("state"),
                      steps=ref["steps"] == cand["steps"], success=ref["success"] == cand["success"])
        rows.append(dict(trial_index=index, equal=all(checks.values()), status="compared", checks=checks,
                         first_difference=first_difference(ref["fingerprint"], cand["fingerprint"]),
                         numpy_global_before_reset_equal=(ref["rng_before_reset"]["numpy_global"]
                                                         == cand["rng_before_reset"]["numpy_global"]),
                         numpy_global_after_steps_equal=(ref["rng_after_steps"]["numpy_global"]
                                                        == cand["rng_after_steps"]["numpy_global"]),
                         physics_first_difference=first_difference(physics[0].get("state"), physics[1].get("state")),
                         physics_exact_equal=(physics[0].get("exact_sha256") is not None
                                              and physics[0].get("exact_sha256") == physics[1].get("exact_sha256")),
                         steps=dict(reference=ref["steps"], worker=cand["steps"]),
                         success=dict(reference=ref["success"], worker=cand["success"]),
                         worker_snapshot_kind=cand.get("snapshot_kind"),
                         fingerprint_sha256=dict(reference=fingerprint_sha256(ref["fingerprint"]),
                                                 worker=fingerprint_sha256(cand["fingerprint"]))))
    result = dict(schema=SCHEMA, task=reference.get("task"), split=reference.get("split"), seed=reference.get("seed"),
                  trials=len(rows), equal=bool(rows) and all(row["equal"] for row in rows),
                  unequal_trials=[row["trial_index"] for row in rows if not row["equal"]],
                  numpy_global_unequal_trials=[row["trial_index"] for row in rows if row["status"] == "compared" and not (
                      row["numpy_global_before_reset_equal"] and row["numpy_global_after_steps_equal"])],
                  rows=rows)
    if rpent is not None:
        first = references[0] if references else None
        result["independent_trial0"] = dict(
            equal=bool(first) and not rpent.get("error") and rpent.get("fingerprint") == first.get("fingerprint"),
            first_difference=None if rpent.get("error") or not first else first_difference(first["fingerprint"],
                                                                                           rpent["fingerprint"]),
            error=rpent.get("error"))
    return result


def fingerprint_sha256(fingerprint):
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def worker_argv(task, split, seed, run_dir, *, trial_index, snapshot_in=None, snapshot_in_sha256=None, gpu=None,
                protocol="official_sequential"):
    """The worker command-line arguments of one trial of the official condition (RobotBackend.command's, for
    configs/robocasa-official.json); ``protocol='independent'`` drops the trial flags (the RPent path)."""
    argv = ["--task", task, "--seed", str(int(seed)), "--split", split, "--run-dir", str(run_dir)]
    for flag, value in WORKER_SETTINGS:
        argv += [flag, value]
    argv += list(WORKER_FLAGS)
    if gpu is not None:
        argv += ["--gpu", str(int(gpu))]
    if protocol == "official_sequential":
        argv += ["--trial-protocol", protocol, "--trial-index", str(int(trial_index))]
        if snapshot_in is not None:
            argv += ["--trial-snapshot-in", str(snapshot_in), "--trial-snapshot-in-sha256", str(snapshot_in_sha256)]
    return argv


# ---------------------------------------------------------------------------------------------------------------
# Simulator parts (RoboCasa interpreter, GPU host)
# ---------------------------------------------------------------------------------------------------------------

def scene_fingerprint(env):
    """The scene of the robosuite kitchen ``env`` right after a reset (see the module docstring)."""
    meta = env.get_ep_meta()
    record = {key: meta.get(key) for key in ("lang", "layout_id", "style_id", "fixture_refs", "object_cfgs",
                                             "cam_configs", "init_robot_base_pos", "init_robot_base_ori")}
    objects = {}
    for name, obj in sorted(getattr(env, "objects", {}).items()):
        try:
            objects[name] = env.sim.data.get_joint_qpos(obj.joints[0])
        except Exception as error:
            objects[name] = "unavailable:" + type(error).__name__
    record["object_poses"] = objects
    record["qpos"] = env.sim.data.qpos
    record["qvel"] = env.sim.data.qvel
    try:
        record["model_xml_sha256_without_rgba"] = hashlib.sha256(RGBA.sub("", env.model.get_xml()).encode()).hexdigest()
    except Exception as error:
        record["model_xml_sha256_without_rgba"] = "unavailable:" + type(error).__name__
    return normalise(record)


def physics_fingerprint(env):
    """The simulation state of the robosuite kitchen ``env`` after a trial's last step: ``state`` (time, ``qpos``,
    ``qvel`` and ``act``, rounded to 1e-4) and ``exact_sha256`` (their exact float64 bytes)."""
    import numpy as np
    data = env.sim.data
    arrays = [np.asarray(value, dtype=np.float64) for value in (data.time, data.qpos, data.qvel, data.act)]
    return dict(state=normalise(dict(time=float(data.time), qpos=data.qpos, qvel=data.qvel, act=data.act)),
                exact_sha256=hashlib.sha256(b"".join(np.ascontiguousarray(value).tobytes() for value in arrays)).hexdigest())


def _gripper_command(env):
    """The executor's initial gripper command for the kitchen's current state (MotionExecutor: open above 3 cm)."""
    qpos = list(env._get_observations().get("robot0_gripper_qpos", [0.04, -0.04]))
    width = abs(float(qpos[0]) - float(qpos[1])) if len(qpos) >= 2 else 0.0
    return -1.0 if width > 0.03 else 1.0


def hold_action_dict(gripper):
    """The gym wrapper's action of the executor's hold step: zero end-effector, base and torso motion, the gripper
    command (gripper_close 1 for +1, 0 for -1) and control_mode 0 (base_mode -1)."""
    import numpy as np
    return {"action.end_effector_position": np.zeros(3), "action.end_effector_rotation": np.zeros(3),
            "action.gripper_close": np.array([1.0 if gripper > 0 else 0.0]), "action.base_motion": np.zeros(4),
            "action.control_mode": np.array([0.0])}


def run_reference(task, split, seed, steps, gpu=None):
    """The official loop in this process (see the module docstring); returns the reference record."""
    from auriga.robot.backends.robocasa import trial
    from auriga.robot.backends.robocasa.environment import configure_render_device
    from auriga.robot.backends.robocasa.termination import official_horizon
    configure_render_device(gpu)
    import gymnasium
    import numpy as np
    import robocasa.wrappers.gym_wrapper  # noqa: F401
    horizon = official_horizon(task)
    stack = trial.stack_identity()
    np.random.seed(int(seed))
    env = gymnasium.make(f"robocasa/{task}", split=split, seed=int(seed))
    raw = env.unwrapped.env
    trials = []
    for index, entry in enumerate(steps):
        before = trial.capture_states(raw.rng)
        env.reset()
        fingerprint = scene_fingerprint(raw)
        hold = hold_action_dict(_gripper_command(raw))
        executed, success = 0, False
        while executed < step_limit(entry, horizon):
            _obs, _reward, _done, _truncated, info = env.step({key: value.copy() for key, value in hold.items()})
            executed += 1
            if info["success"]:
                success = True
                break
        trials.append(dict(trial_index=index, steps_requested=entry, steps=executed, success=success,
                           fingerprint=fingerprint, rng_before_reset=before,
                           rng_after_steps=trial.capture_states(raw.rng), physics_after_steps=physics_fingerprint(raw)))
    env.close()
    return dict(schema=SCHEMA, kind="reference", task=task, split=split, seed=int(seed), horizon=horizon,
                steps=steps, stack=stack, trials=trials)


def run_trial(task, split, seed, trial_index, entry, work, *, snapshot_in=None, snapshot_in_sha256=None, gpu=None,
              protocol="official_sequential"):
    """One trial of the worker path in this process (see the module docstring); returns the trial record."""
    from auriga.robot.backends.robocasa import trial, worker
    from auriga.robot.backends.robocasa.termination import NativeEpisodeOver
    work = Path(work)
    args = worker.parse_args(worker_argv(task, split, seed, work / "robot", trial_index=trial_index,
                                         snapshot_in=snapshot_in, snapshot_in_sha256=snapshot_in_sha256, gpu=gpu,
                                         protocol=protocol))
    adapter = worker.RoboCasaAdapter(args)
    fingerprint = scene_fingerprint(adapter.facade.env)
    record = dict(trial_index=trial_index, steps_requested=entry, fingerprint=fingerprint, protocol=protocol)
    if protocol != "official_sequential":
        adapter.close()
        return record
    before = adapter.kitchen.pre_reset_states
    adapter.observe()
    adapter._dump_state({"action": "scene_equality_probe"}, None)
    if entry == "H":
        adapter.finish_trial(cause="scene_equality_check")
    else:
        action = adapter.motion.hold_action()
        for index in range(step_limit(entry, adapter.step_limit)):
            try:
                adapter.env.step(action)
            except NativeEpisodeOver:
                break
            if index == int(entry) // 2:
                adapter.observe()
                adapter._dump_state({"action": "scene_equality_probe"}, None)
    steps, success = adapter.native_steps, adapter.first_success_step is not None
    physics = physics_fingerprint(adapter.facade.env)
    adapter.close()
    snapshot, digest = trial.read_snapshot(work / "robot" / trial.SNAPSHOT_FILE)
    record.update(steps=steps, success=success, rng_before_reset=before, rng_after_steps=snapshot["states"],
                  physics_after_steps=physics,
                  snapshot=str(work / "robot" / trial.SNAPSHOT_FILE), snapshot_sha256=digest,
                  snapshot_kind=snapshot["kind"], construction=adapter.trial.get("construction"))
    return record


def _environment(backend_root=None, assets=None):
    environment = dict(os.environ)
    from auriga.robot.backends.robocasa.trial import TRIAL_ENVIRONMENT
    project = str(Path(__file__).resolve().parents[3])
    environment.update(TRIAL_ENVIRONMENT, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=os.pathsep.join(part for part in (project, backend_root, environment.get("PYTHONPATH"))
                                                  if part))
    if assets:
        environment["ROBOCASA_ASSETS_PATH"] = str(Path(assets).expanduser())
    return environment


def _run(argv, log, *, python, backend_root, assets, timeout):
    with open(log, "a") as stream:
        completed = subprocess.run([python, "-u", "-m", MODULE, *argv], cwd=backend_root or None, stdout=stream,
                                   stderr=subprocess.STDOUT, env=_environment(backend_root, assets), timeout=timeout)
    return completed.returncode


def run_worker_chain(task, split, seed, steps, work, *, gpu, python, backend_root, assets, timeout):
    """One fresh process per trial, each starting from its predecessor's snapshot; returns the worker record."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    trials, snapshot, digest = [], None, None
    for index, entry in enumerate(steps):
        trial_dir = work / f"t{index}"
        argv = ["trial", "--task", task, "--split", split, "--seed", str(seed), "--trial-index", str(index),
                "--steps", str(entry), "--work", str(trial_dir)]
        if gpu is not None:
            argv += ["--gpu", str(gpu)]
        if snapshot is not None:
            argv += ["--snapshot-in", snapshot, "--snapshot-in-sha256", digest]
        code = _run(argv, work / "trials.log", python=python, backend_root=backend_root, assets=assets, timeout=timeout)
        result = trial_dir / "trial.json"
        if code != 0 or not result.is_file():
            trials.append(dict(trial_index=index, error=f"trial process exited {code}"))
            break
        record = json.loads(result.read_text())
        trials.append(record)
        snapshot, digest = record["snapshot"], record["snapshot_sha256"]
    return dict(schema=SCHEMA, kind="worker", task=task, split=split, seed=int(seed), steps=steps, trials=trials)


def run_task(task, args, gpu):
    """Reference, worker chain (and the optional independent trial 0) of one task, then their comparison."""
    out = Path(args.out) / task
    out.mkdir(parents=True, exist_ok=False)
    common = dict(python=args.python, backend_root=args.backend_root, assets=args.assets, timeout=args.timeout_s)
    gpu_args = ["--gpu", str(gpu)] if gpu is not None else []
    _run(["reference", "--task", task, "--split", args.split, "--seed", str(args.seed), "--steps", args.steps,
          "--out", str(out / "reference.json"), *gpu_args], out / "reference.log", **common)
    worker = run_worker_chain(task, args.split, args.seed, parse_steps(args.steps), out / "worker", gpu=gpu, **common)
    (out / "worker.json").write_text(json.dumps(worker, indent=1))
    rpent = None
    if args.rpent_trial0:
        _run(["trial", "--task", task, "--split", args.split, "--seed", str(args.seed), "--trial-index", "0",
              "--steps", "0", "--work", str(out / "independent-t0"), "--protocol", "independent", *gpu_args],
             out / "independent.log", **common)
        path = out / "independent-t0" / "trial.json"
        rpent = json.loads(path.read_text()) if path.is_file() else {"error": "independent trial failed"}
    path = out / "reference.json"
    reference = json.loads(path.read_text()) if path.is_file() else dict(task=task, trials=[], error="reference failed")
    result = compare_trials(reference, worker, rpent)
    (out / "compare.json").write_text(json.dumps(result, indent=1))
    return result


def run_all(args):
    """Every task of ``--tasks`` on GPU slots (``--per-gpu`` processes per GPU of ``--gpus``)."""
    tasks = [task for task in args.tasks.split(",") if task]
    Path(args.out).mkdir(parents=True, exist_ok=False)
    slots = slot_queue.Queue()
    gpus = [int(gpu) for gpu in args.gpus.split(",")] if args.gpus else [None]
    for _ in range(max(1, args.per_gpu)):
        for gpu in gpus:
            slots.put(gpu)

    def one(task):
        gpu = slots.get()
        try:
            return run_task(task, args, gpu)
        except Exception as error:
            return dict(task=task, equal=False, error=f"{type(error).__name__}: {error}")
        finally:
            slots.put(gpu)
    started = time.time()
    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        results = list(pool.map(one, tasks))
    summary = dict(schema=SCHEMA, split=args.split, seed=args.seed, steps=args.steps, tasks=len(results),
                   equal_tasks=sum(result.get("equal") is True for result in results),
                   unequal=[dict(task=result.get("task"), unequal_trials=result.get("unequal_trials"),
                                 error=result.get("error")) for result in results if result.get("equal") is not True],
                   independent_trial0_unequal=[result.get("task") for result in results
                                               if (result.get("independent_trial0") or {}).get("equal") is False],
                   numpy_global_unequal=[dict(task=result.get("task"), trials=result.get("numpy_global_unequal_trials"))
                                         for result in results if result.get("numpy_global_unequal_trials")],
                   elapsed_s=round(time.time() - started, 1))
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if summary["equal_tasks"] == len(results) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="reference, worker chain and comparison for every task")
    run.add_argument("--tasks", required=True, help="comma-separated task names")
    run.add_argument("--gpus", default="", help="comma-separated GPU indices (empty: the default device)")
    run.add_argument("--per-gpu", type=int, default=1, help="processes per GPU")
    run.add_argument("--python", default=sys.executable, help="the official-stack RoboCasa interpreter")
    run.add_argument("--backend-root", default=None, help="checkout providing rpent.utils.egl (the RPent checkout)")
    run.add_argument("--assets", default=None, help="RoboCasa asset tree (ROBOCASA_ASSETS_PATH)")
    run.add_argument("--timeout-s", type=float, default=7200, help="s, per subprocess")
    run.add_argument("--rpent-trial0", action="store_true", help="also fingerprint trial 0 of the independent path")
    run.add_argument("--out", required=True, help="new output directory")
    for sub in (run,):
        sub.add_argument("--split", default="pretrain")
        sub.add_argument("--seed", type=int, default=7)
        sub.add_argument("--steps", default=DEFAULT_STEPS, help="hold steps per trial, e.g. 0,5,H,20")
    reference = commands.add_parser("reference", help="the official loop in this process (one task)")
    trial = commands.add_parser("trial", help="one worker trial in this process")
    for sub in (reference, trial):
        sub.add_argument("--task", required=True)
        sub.add_argument("--split", default="pretrain")
        sub.add_argument("--seed", type=int, default=7)
        sub.add_argument("--gpu", type=int, default=None)
    reference.add_argument("--steps", default=DEFAULT_STEPS)
    reference.add_argument("--out", required=True)
    trial.add_argument("--trial-index", type=int, required=True)
    trial.add_argument("--steps", required=True, help="hold steps of this trial, or H")
    trial.add_argument("--work", required=True)
    trial.add_argument("--snapshot-in", default=None)
    trial.add_argument("--snapshot-in-sha256", default=None)
    trial.add_argument("--protocol", default="official_sequential", choices=("official_sequential", "independent"))
    compare = commands.add_parser("compare", help="compare a reference record with a worker record")
    compare.add_argument("--reference", required=True)
    compare.add_argument("--worker", required=True)
    compare.add_argument("--independent", default=None)
    compare.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        parse_steps(args.steps)
        return run_all(args)
    if args.command == "reference":
        record = run_reference(args.task, args.split, args.seed, parse_steps(args.steps), args.gpu)
        Path(args.out).write_text(json.dumps(record, indent=1))
        return 0
    if args.command == "trial":
        (entry,) = parse_steps(args.steps)
        Path(args.work).mkdir(parents=True, exist_ok=False)
        record = run_trial(args.task, args.split, args.seed, args.trial_index, entry, args.work,
                           snapshot_in=args.snapshot_in, snapshot_in_sha256=args.snapshot_in_sha256, gpu=args.gpu,
                           protocol=args.protocol)
        (Path(args.work) / "trial.json").write_text(json.dumps(record, indent=1))
        return 0
    reference_record = json.loads(Path(args.reference).read_text())
    worker_record = json.loads(Path(args.worker).read_text())
    independent = json.loads(Path(args.independent).read_text()) if args.independent else None
    result = compare_trials(reference_record, worker_record, independent)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))
    return 0 if result["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
