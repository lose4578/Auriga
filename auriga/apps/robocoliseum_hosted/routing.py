"""Embodiment, runtime and task routing from the first request of a hosted session.

Routing uses only the CoRobot request itself (``challenge-route-inference``
``references/protocol.md``, "Embodiment routing and dimensions" and "Runtime
differences"): ``robot_type`` + ``ee_type`` name the robot; for ``ee_type='wuji'`` the
runtime is read from the fields each runtime adds (Rubik ``action_contract``, libuipc
``task_progress``, main-Isaac depth/calibration; a request with none of them is native Newton,
whether or not it carries ``end_pose``), and for the CTEK 90d jaw the wbc robot is told apart by
``states.chassis_states`` (sent only for a robot with a chassis). An unknown robot classifies to
None and a robot outside ``enabled`` routes to None: the session is refused (session.py).

Task names: the request's ``task_name`` is the Genie preset's ``benchmark.sub_task_name``
(main Isaac) or the native runtime's ``task_name``. Auriga's ``run.task`` is the preset
file name (it selects the per-family notes), so :class:`TaskIndex` maps one to the other
from the native checkout's ``config/*.yaml``. A name that matches no preset of the routed
robot becomes ``<first robot prefix><task_name>``: a deterministic name that keeps
prefix-scoped (family) notes and matches no per-task note. Several matches (Season I: the
``g2op_if_<name>`` preset and its ``g2op_robust_<perturbation>_<name>`` variants, which the
request does not tell apart) resolve to the one match with the fewest name segments, the
unperturbed preset (status ``ambiguous_base``); without a unique one, to the deterministic name.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .embodiments import DEFAULT_WBC_EMBODIMENT, EMBODIMENTS, WBC_EMBODIMENTS, WUJI_BY_RUNTIME

PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")
# Legacy Genie (1c925cde) G2 tags, which may come without ee_type (protocol.ROBOT_TYPES).
LEGACY_G2_TYPES = ("G2_omnipicker", "G2_omnipicker_sim", "G2_omnipicker_scoop")
OMNIPICKER = "zhiyuan_gripper_omnipicker"
CTEK90D = "zhiyuan_gripper_ctek90d"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


@dataclass(frozen=True)
class Route:
    embodiment: str   # key of embodiments.EMBODIMENTS
    runtime: str      # isaac | libuipc | newton | mujoco
    basis: str        # the request fields that decided it (session record only)


def _params(request):
    params = request.get("params") if isinstance(request, dict) else None
    return params if isinstance(params, dict) else {}


def _wuji_runtime(params):
    if "action_contract" in params:
        return "mujoco", "action_contract"
    if "task_progress" in params:
        return "libuipc", "task_progress"
    images = params.get("images") if isinstance(params.get("images"), dict) else {}
    if any(name.endswith("_depth") for name in images) or any(
            isinstance(record, dict) and "calibration" in record for record in images.values()):
        return "isaac", "depth_or_calibration"
    # The main Isaac client's first request always has depth on with calibrated cameras; native Newton sends
    # neither (its end_pose is null today but the protocol example includes dual-frame EEF observations).
    return "newton", "no_depth_or_calibration"


def route(request, *, wbc_embodiment=DEFAULT_WBC_EMBODIMENT, enabled=None):
    """The Route of a session's first request, or None for a robot this mode does not drive."""
    found = classify(request, wbc_embodiment=wbc_embodiment)
    if found is not None and enabled is not None and found.embodiment not in enabled:
        return None
    return found


def classify(request, *, wbc_embodiment=DEFAULT_WBC_EMBODIMENT):
    """The Route of a request regardless of ``enabled``, or None for an unknown robot."""
    if wbc_embodiment not in WBC_EMBODIMENTS:
        raise ValueError("hosted_wbc_embodiment_unknown:" + str(wbc_embodiment))
    params = _params(request)
    robot, ee = params.get("robot_type"), params.get("ee_type")
    states = params.get("states") if isinstance(params.get("states"), dict) else {}
    found = None
    if robot in LEGACY_G2_TYPES and ee in (None, OMNIPICKER) or robot == "g2a_sim" and ee == OMNIPICKER:
        found = Route("g2_omnipicker", "isaac", "robot_type+ee_type")
    elif robot == "g2a_sim" and ee == CTEK90D:
        found = (Route(wbc_embodiment, "isaac", "chassis_states") if "chassis_states" in states
                 else Route("g2_crsb_90d", "isaac", "robot_type+ee_type"))
    elif robot == "g2a_sim" and ee == "wuji":
        runtime, basis = _wuji_runtime(params)
        found = Route(WUJI_BY_RUNTIME[runtime], runtime, basis)
    elif robot == "a2d_sim" and ee == OMNIPICKER:
        found = Route("g1_omnipicker", "isaac", "robot_type+ee_type")
    elif robot == "arx_sim" and ee == "arx_gripper":
        found = Route("arx", "isaac", "robot_type+ee_type")
    elif robot == "agilex_sim" and ee == "agilex_gripper":
        found = Route("agilex", "isaac", "robot_type+ee_type")
    return found


def refine_by_task(found, task_name, tasks, *, wbc_embodiment=DEFAULT_WBC_EMBODIMENT):
    """The CTEK 90d jaw serves both finemanip (``g2_crsb_90d``) and wbc; robocoliseum.ai sends
    ``states.chassis_states`` for both, so ``classify`` alone routes finemanip to wbc. When the task name has
    a preset only under the other embodiment of the same robot, that embodiment is the right one.

    The pair is ``("g2_crsb_90d", wbc_embodiment)``: a wbc task reached without ``chassis_states`` goes to the
    configured wbc variant (the session's ``Settings.wbc_embodiment``), never to the first of
    ``WBC_EMBODIMENTS`` (the arms-only overlay)."""
    if wbc_embodiment not in WBC_EMBODIMENTS:
        raise ValueError("hosted_wbc_embodiment_unknown:" + str(wbc_embodiment))
    if found is None or not isinstance(task_name, str) or not task_name:
        return found
    pair = ("g2_crsb_90d", wbc_embodiment)
    if found.embodiment not in ("g2_crsb_90d",) + WBC_EMBODIMENTS or tasks.candidates(task_name, found.embodiment):
        return found
    for other in pair:
        if other != found.embodiment and other in EMBODIMENTS and tasks.candidates(task_name, other):
            return Route(other, found.runtime, found.basis + "+task_preset")
    return found


def _values(text, key):
    return set(re.findall(r"^\s*" + key + r":\s*['\"]?([A-Za-z0-9_.-]+)['\"]?\s*(?:#.*)?$", text, re.M))


class TaskIndex:
    """Genie preset names keyed by the task name a request carries (public config files only)."""

    def __init__(self, entries=()):
        # entries: (preset stem, request task name)
        self.entries = tuple(entries)

    @classmethod
    def from_native_root(cls, native_root):
        directory = Path(native_root) / PACKAGE / "config"
        entries = []
        for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else ():
            if path.name.startswith("_"):
                continue
            text = path.read_text(errors="replace")
            sub, task = _values(text, "sub_task_name"), _values(text, "task_name")
            key = sub if sub else task
            if len(key) == 1:
                entries.append((path.stem, next(iter(key))))
        return cls(entries)

    def candidates(self, task_name, embodiment):
        """Preset stems of the routed robot whose request task name is ``task_name`` (sorted)."""
        prefixes = EMBODIMENTS[embodiment]["task_prefixes"]
        return sorted(stem for stem, key in self.entries if key == task_name and stem.startswith(prefixes))

    def resolve(self, task_name, embodiment):
        """(Auriga run.task, status) with status 'preset', 'ambiguous_base', 'unmatched' or 'ambiguous'."""
        prefixes = EMBODIMENTS[embodiment]["task_prefixes"]
        name = task_name if isinstance(task_name, str) and task_name else "unknown_task"
        matches = self.candidates(name, embodiment)
        if len(matches) == 1:
            return matches[0], "preset"
        if matches:
            fewest = min(stem.count("_") for stem in matches)
            base = [stem for stem in matches if stem.count("_") == fewest]
            if len(base) == 1:
                return base[0], "ambiguous_base"
        return prefixes[0] + _SAFE.sub("_", name)[:160], ("ambiguous" if matches else "unmatched")
