"""Replay-only entry of the RoboCasa worker: the unchanged worker plus an observer-only success probe and optional
research motion patches. Never part of a run.

``auriga.apps.replay.robocasa_tool_replay`` starts it in place of ``auriga.robot.backends.robocasa.worker`` when
``--probe-success`` or ``--motion-patch`` is given, with the worker's own command-line arguments, protocol and adapter:

    python -u -m auriga.apps.replay.robocasa_probe_worker <the worker's arguments>

It runs under the RoboCasa interpreter (Python 3.10). Module-level imports are the standard library and the worker
module, whose own module-level imports are limited to ``auriga.core`` and ``auriga.robot``.

Success probe (``AURIGA_ROBOCASA_REPLAY_PROBE`` names a JSON-lines file; records are appended):

* ``{"first_success_step": k}``, once. After every counted ``env.step`` (the worker's own native step counter,
  ``RoboCasaAdapter._count_steps``, which receipts report), until the first success, the probe reads
  ``_check_success()`` of the robosuite environment: the read the official RoboCasa gym wrapper makes after every
  step. ``k`` is the step count after which it first holds. robosuite already evaluates ``_check_success`` inside
  ``env.step`` (reward), so the extra read at the same state adds no physics, and nothing the worker publishes changes.
* ``{"native_steps": n}`` after every stage execution, and ``{"native_steps": n, "final": true}`` when the worker
  closes. The worker leaves with ``os._exit`` after the close acknowledgement, so ``atexit`` would never run.
* ``{"probe_error": "<type>: <message>", "native_steps": k}``, once, if the read raises; probing stops there.

Motion patch (``AURIGA_ROBOCASA_REPLAY_MOTION_PATCH``, a JSON object; research only): changes the native motion
constants and defaults of ``auriga.robot.backends.robocasa.motion`` in this worker process before the kitchen is built,
for model-free feasibility studies of step reductions on recorded tool calls. ``MOTION_PATCH`` lists the keys. A
patched replay is not a parity replay: its receipts are expected to diverge from the recording. The tool texts the
model saw are built in the host process and are not changed. With the probe on, ``{"motion_patch": {...}}`` is the
first probe record.

Progress trace (``AURIGA_ROBOCASA_REPLAY_PROGRESS`` names a JSON-lines file; records are appended): the executor arms
the slow-progress stop of robocasa.motion_early_stop on every arm motion it acts on, in the mode 'observe' when the
replayed run has the switch off, so no motion stops and no receipt changes, and writes one record per armed motion
(``motion.progress_trace_record``: its settings, step cap, stall window and per-step progress). With the switch on the
replay keeps it and the records show where it stopped. ``scripts/robocasa_early_stop_eval.py traces`` evaluates the rule
on them.
"""
from __future__ import annotations

import json
import math
import os

from auriga.robot.backends.robocasa import worker

PROBE_ENVIRONMENT = "AURIGA_ROBOCASA_REPLAY_PROBE"
MOTION_PATCH_ENVIRONMENT = "AURIGA_ROBOCASA_REPLAY_MOTION_PATCH"
PROGRESS_ENVIRONMENT = "AURIGA_ROBOCASA_REPLAY_PROGRESS"
# key -> (meaning, kind, minimum, maximum); kind is "number", "integer" or "boolean", bounds are inclusive.
MOTION_PATCH = {
    "step_m_scale": ("multiplies the Cartesian lead step_m (m per control step) of every MotionExecutor.move whose "
                     "step_m is at least min_scaled_step_m; the scaled lead is capped at 0.05 m", "number", 0.01, 10.0),
    "min_scaled_step_m": ("m, the smallest step_m that step_m_scale changes (default 0.02)", "number", 0.0, 0.05),
    "joint_settle_steps": ("JOINT_PATH_SETTLE_STEPS: control steps held at the end of a joint-path move (6)",
                           "integer", 0, 100),
    "joint_step_rad": ("JOINT_PATH_STEP_RAD: rad of the largest joint between joint-path waypoints (0.08)",
                       "number", 0.001, 1.0),
    "skip_hold2": ("true drops every MotionExecutor.hold(2), the settle after a move", "boolean", None, None),
    "stall_scale": ("multiplies every ARM_STALL_WINDOWS window (at least 3 control steps) and the move default",
                    "number", 0.01, 10.0),
    "grip_open_steps": ("GRIP_OPEN_STEPS: control steps of a gripper open, also the gripper() default (15)",
                        "integer", 1, 200),
    "converge_fraction": ("CONVERGE_FRACTION: fraction of the tolerance a motion converges to (0.5)",
                          "number", 0.01, 1.0),
}


def validate_motion_patch(patch):
    """The patch as given, or ValueError naming the first invalid key. An empty object is a valid no-op."""
    if not isinstance(patch, dict):
        raise ValueError("motion_patch_must_be_a_json_object")
    unknown = sorted(set(patch) - set(MOTION_PATCH))
    if unknown:
        raise ValueError("motion_patch_unknown_keys:" + ",".join(unknown))
    for key, value in patch.items():
        _meaning, kind, minimum, maximum = MOTION_PATCH[key]
        if kind == "boolean":
            valid = type(value) is bool
        elif kind == "integer":
            valid = type(value) is int and minimum <= value <= maximum
        else:
            valid = (type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum)
        if not valid:
            bounds = "" if kind == "boolean" else f" in [{minimum}, {maximum}]"
            raise ValueError(f"motion_patch_invalid_value:{key} must be a {kind}{bounds}")
    return patch


def apply_motion_patch(patch, motion=None):
    """Apply ``patch`` to the motion module (the RoboCasa motion stack by default); returns a callable that restores
    every changed constant, default and method. Each key keeps the semantics of the motion-patch replays made on the
    v1 release (Auriga-Robocasa e3313d6)."""
    validate_motion_patch(patch)
    if motion is None:
        from auriga.robot.backends.robocasa import motion
    executor = motion.MotionExecutor
    saved_constants = {name: getattr(motion, name) for name in
                       ("JOINT_PATH_SETTLE_STEPS", "JOINT_PATH_STEP_RAD", "CONVERGE_FRACTION", "GRIP_OPEN_STEPS")}
    saved_windows = dict(motion.ARM_STALL_WINDOWS)
    saved_move, saved_hold, saved_gripper = executor.__dict__["move"], executor.__dict__["hold"], executor.__dict__["gripper"]
    saved_move_kwdefaults = dict(saved_move.__kwdefaults__ or {})
    saved_gripper_defaults = saved_gripper.__defaults__

    def restore():
        for name, value in saved_constants.items():
            setattr(motion, name, value)
        motion.ARM_STALL_WINDOWS.clear()
        motion.ARM_STALL_WINDOWS.update(saved_windows)
        saved_move.__kwdefaults__.clear()
        saved_move.__kwdefaults__.update(saved_move_kwdefaults)
        saved_gripper.__defaults__ = saved_gripper_defaults
        executor.move, executor.hold, executor.gripper = saved_move, saved_hold, saved_gripper

    if "joint_settle_steps" in patch:
        motion.JOINT_PATH_SETTLE_STEPS = int(patch["joint_settle_steps"])
    if "joint_step_rad" in patch:
        motion.JOINT_PATH_STEP_RAD = float(patch["joint_step_rad"])
    if "converge_fraction" in patch:
        motion.CONVERGE_FRACTION = float(patch["converge_fraction"])
    if "stall_scale" in patch:
        # stages.py imports the same dict object, so its press/probe/sweep windows follow.
        for key in list(motion.ARM_STALL_WINDOWS):
            motion.ARM_STALL_WINDOWS[key] = max(3, int(round(motion.ARM_STALL_WINDOWS[key] * float(patch["stall_scale"]))))
        saved_move.__kwdefaults__["stall_steps"] = motion.ARM_STALL_WINDOWS["move"]
    if "grip_open_steps" in patch:
        defaults = list(saved_gripper.__defaults__)
        defaults[0] = int(patch["grip_open_steps"])
        saved_gripper.__defaults__ = tuple(defaults)
        motion.GRIP_OPEN_STEPS = int(patch["grip_open_steps"])
    if "step_m_scale" in patch:
        scale, floor = float(patch["step_m_scale"]), float(patch.get("min_scaled_step_m", 0.02))

        def move(self, position, rotation=None, *, step_m=0.03, **kwargs):
            if step_m >= floor:
                step_m = min(0.05, step_m * scale)
            return saved_move(self, position, rotation, step_m=step_m, **kwargs)
        executor.move = move
    if patch.get("skip_hold2"):
        def hold(self, steps=3):
            if steps == 2:
                return None
            return saved_hold(self, steps)
        executor.hold = hold
    return restore


def install_progress_trace(progress_path):
    """The progress trace in this process (before the adapter is built): every attached executor arms the
    slow-progress stop of its arm motions ('observe' unless the run has robocasa.motion_early_stop on) and appends one
    JSON line per armed motion to ``progress_path``. Returns a callable that uninstalls it."""
    path = str(progress_path)
    adapter = worker.RoboCasaAdapter
    attach = adapter.__dict__["_attach"]

    def write(record):
        with open(path, "a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def traced_attach(self, kitchen, motion, stages):
        attach(self, kitchen, motion, stages)
        if getattr(motion, "motion_early_stop", False) is not True:
            motion.motion_early_stop = "observe"     # every motion armed, none stopped: the replay stays the recording
        motion.progress_trace = write

    adapter._attach = traced_attach

    def uninstall():
        adapter._attach = attach
    return uninstall


def install(probe_path=None, motion_patch=None, progress_path=None):
    """Install the motion patch, the progress trace and the success probe in this process (before the adapter is
    built); returns a callable that uninstalls all of them. ``probe_path`` None installs no probe and
    ``progress_path`` None no progress trace."""
    restore_patch = apply_motion_patch(motion_patch) if motion_patch else (lambda: None)
    restore_trace = install_progress_trace(progress_path) if progress_path is not None else (lambda: None)

    def restore_motion():
        restore_trace()
        restore_patch()
    if probe_path is None:
        return restore_motion
    path = str(probe_path)

    def write(record):
        with open(path, "a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    if motion_patch:
        write({"motion_patch": motion_patch})
    adapter = worker.RoboCasaAdapter
    count_steps, execute, close = adapter.__dict__["_count_steps"], adapter.__dict__["execute"], adapter.__dict__["close"]

    def probed_count_steps(self):
        count_steps(self)                      # the worker's own counter wraps env.step first
        counted, environment = self.env.step, self.facade.env
        state = {"open": True}

        def step(action):
            result = counted(action)
            if state["open"]:
                try:
                    success = bool(environment._check_success())
                except Exception as error:      # recorded, never raised into the episode
                    state["open"] = False
                    write({"probe_error": f"{type(error).__name__}: {error}", "native_steps": self.native_steps})
                else:
                    if success:
                        state["open"] = False
                        write({"first_success_step": self.native_steps})
            return result
        self.env.step = step

    def probed_execute(self, action, progress, cancel):
        try:
            return execute(self, action, progress, cancel)
        finally:
            write({"native_steps": self.native_steps})

    def probed_close(self, progress=None):
        write({"native_steps": getattr(self, "native_steps", None), "final": True})
        return close(self, progress)

    adapter._count_steps, adapter.execute, adapter.close = probed_count_steps, probed_execute, probed_close

    def uninstall():
        adapter._count_steps, adapter.execute, adapter.close = count_steps, execute, close
        restore_motion()
    return uninstall


def install_from_environment(environ=None):
    """install() from AURIGA_ROBOCASA_REPLAY_PROBE, AURIGA_ROBOCASA_REPLAY_MOTION_PATCH and
    AURIGA_ROBOCASA_REPLAY_PROGRESS."""
    environ = os.environ if environ is None else environ
    patch = environ.get(MOTION_PATCH_ENVIRONMENT)
    return install(environ.get(PROBE_ENVIRONMENT) or None, json.loads(patch) if patch else None,
                   environ.get(PROGRESS_ENVIRONMENT) or None)


def main(argv=None):
    install_from_environment()
    worker.main(argv)


if __name__ == "__main__":
    main()
