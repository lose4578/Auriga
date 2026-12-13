"""Lifecycle of native policy-input captures written by the robot worker and lightweight IK head-frame ring buffer.

A capture is an uncompressed npz in the worker's private run directory holding
head-camera RGB of consecutive executed steps and (for full captures) the final
three-camera RGB and end-effector state. It is an input of an external policy
only: it never enters the Store, a receipt, or an actor/program projection, and
it is deleted once the policy bridge has consumed it.
"""
from collections import deque
from pathlib import Path
import threading
import uuid


def capture_path(capture):
    path = capture.get("path") if isinstance(capture, dict) else None
    if not isinstance(path, str) or not path.endswith(".npz"):
        raise ValueError("invalid_policy_capture")
    return Path(path)


def discard_policy_capture(capture):
    """Best-effort removal; a leftover file is private worker scratch, never evidence."""
    try:
        capture_path(capture).unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def keep_final_head(capture):
    """Cut a full capture down to its final head frame (the current step), in place; returns the matching record.

    The robot worker prefixes the call-start capture with the head frames of its ring (steps recorded outside policy
    execution). An Atom session in strict recent mode must not receive them (2026-12-07; evidence and rule at the
    call start in ``delegation._closed_loop``): this leaves exactly the frame a capture without ring frames holds. A
    capture with one frame is returned unchanged and its file is not touched.
    """
    frames = capture.get("frames") if isinstance(capture, dict) else None
    if type(frames) is not int or frames <= 1:
        return capture
    import numpy as np

    path = capture_path(capture)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["head"] = arrays["head"][-1:]
    if "sim_steps" in arrays:
        arrays["sim_steps"] = arrays["sim_steps"][-1:]
    np.savez(path, **arrays)
    trimmed = dict(capture, frames=1)
    if isinstance(capture.get("sim_steps"), list):
        trimmed["sim_steps"] = capture["sim_steps"][-1:]
    return trimmed


def capture_summary(capture):
    """Observer-safe description without the private file path."""
    return {key: capture.get(key) for key in ("frames", "final_sim_step") if isinstance(capture, dict)}


class HeadFrameRing:
    """Lightweight thread-safe ring buffer of recent head-camera RGB frames across IK actions.

    Retains up to ``maxlen`` (default 64, covering the 60-step Atom short-term window) strictly ordered
    ``(sim_step, head_rgb)`` entries so mid-episode delegations have continuous ``Recent view`` frames
    instead of starting blind with ``rec = 0``.
    """

    def __init__(self, maxlen=64):
        if type(maxlen) is not int or maxlen < 1:
            raise ValueError("head_frame_ring_maxlen_must_be_positive_int")
        self.maxlen = maxlen
        self._lock = threading.Lock()
        self._frames = deque(maxlen=maxlen)

    def clear(self):
        with self._lock:
            self._frames.clear()

    def __len__(self):
        with self._lock:
            return len(self._frames)

    def record(self, sim_step, image):
        import numpy as np

        if type(sim_step) is not int or sim_step < 0:
            raise ValueError("sim_step_must_be_nonnegative_int")
        arr = np.asarray(image)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4) or min(arr.shape[:2]) <= 0:
            raise ValueError("head_frame_must_be_uint8_hwc3")
        rgb = np.ascontiguousarray(arr[..., :3]).copy()
        with self._lock:
            if self._frames:
                last_step = self._frames[-1][0]
                if sim_step == last_step:
                    self._frames[-1] = (sim_step, rgb)
                    return
                if sim_step < last_step:
                    # Insert/update in sorted order if an older frame arrives.
                    entries = [item for item in self._frames if item[0] != sim_step]
                    entries.append((sim_step, rgb))
                    entries.sort(key=lambda item: item[0])
                    self._frames = deque(entries[-self.maxlen:], maxlen=self.maxlen)
                    return
            self._frames.append((sim_step, rgb))

    def snapshot(self, *, before_sim_step=None, exclude_steps=()):
        excluded = set(int(s) for s in exclude_steps)
        with self._lock:
            selected = [
                (step, img)
                for step, img in self._frames
                if (before_sim_step is None or step < before_sim_step) and step not in excluded
            ]
        return [img for _, img in selected], [step for step, _ in selected]

    def write_history_capture(self, directory, *, before_sim_step=None, exclude_steps=(), step_ticks=None):
        """Persist buffered head frames as a private head-only capture npz; None when empty.

        ``step_ticks`` (optional, int >= 1): simulator ticks per policy/control step of the recorded ``sim_step``
        values, stored with the capture (take it from the regular capture of the same call).
        """
        if step_ticks is not None and (isinstance(step_ticks, bool) or int(step_ticks) != step_ticks
                                       or int(step_ticks) < 1):
            raise ValueError("capture_step_ticks_must_be_positive_int")
        heads, sim_steps = self.snapshot(before_sim_step=before_sim_step, exclude_steps=exclude_steps)
        if not heads:
            return None
        import numpy as np

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"head-ring-{uuid.uuid4().hex}.npz"
        ticks = {} if step_ticks is None else {"step_ticks": int(step_ticks)}
        np.savez(path, head=np.stack(heads), sim_steps=np.asarray(sim_steps, dtype=np.int64),
                 **{key: np.asarray(value, dtype=np.int64) for key, value in ticks.items()})
        return dict(
            path=str(path),
            frames=len(heads),
            sim_steps=list(sim_steps),
            final_sim_step=sim_steps[-1],
            head_only=True,
            **ticks,
        )
