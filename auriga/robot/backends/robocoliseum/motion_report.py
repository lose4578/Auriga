"""Season II round 1 receipt and kinematics reports (default-off ``robocoliseum`` switches).

Seven independent switches (plus their default-off refinements), each off by
default; with all of them off the backend never calls this module, so previews, receipts, observations and the
tool catalogue stay byte-identical:

* ``grasp_settle_rows`` (> 0): after every gripper target change on a compiled
  row where the arms and body stand still, that row is repeated until the new
  jaw target has been held ``grasp_settle_rows`` rows. The rows go inside the
  same route (one chunk under ``chunk_dispatch``, so no extra dispatch; without
  it each added row is its own reply and dispatch, which the preview text then
  says) and the preview lists them in ``grasp_settle``. Measured in the Season II A/B native
  logs (``[gripper-obs]``): an empty full close or open moves with a time
  constant of about 12 rows and is within 0.02 Auriga rad of its target after
  about 45-50 rows on both the OmniPicker and the CTEK 90d; grasp programs held
  the close for only 20-25 rows before lifting.
* ``grasp_outcome_receipts``: the receipt labels every gripper whose command
  changed in the action or is a close (``grasp_outcome``), from the measured
  jaw against the commanded target in Auriga gripper radians (-0.785 open, 0
  closed; the 90d is mapped on the wire, so one threshold set serves both):
  ``closed_to_limit_empty`` (closing, within ``grasp_empty_gap_rad`` of the
  target), ``still_moving`` (held fewer than the settle rows, or still changing
  between the last two consecutive measured rows), ``stalled_holding_at <rad>``
  (settled short of the target; ``thin_object_ambiguous`` when the gap is at
  most ``grasp_thin_gap_rad``: a coin or straw stalls close to the limit),
  ``opened`` and ``opening_blocked_at <rad>``. Jaw positions only: never
  contact truth or task success. Settled empty closes stop within 0.001 rad of
  the target on both robots, held pens/scrapers (OmniPicker) 0.006-0.008 rad and
  a coin (CTEK 90d) 0.016-0.018 rad short, so ``grasp_empty_gap_rad`` 0.003
  separates them (the default 0.02 does not). ``grasp_outcome_version='v2'``
  words closed_to_limit_empty as "most likely empty" with those gaps.
* ``motion_risk_report``: previews and receipts report per arm the total joint
  travel, the flange rotation along the route (URDF forward kinematics of every
  compiled row under its waist) and the gripper-centre heights, and warn when
  the joint travel or the rotation exceeds its threshold within
  ``motion_risk_near_m`` of the route's final height or of the lowest height
  that arm reached this episode (once it worked at least that far below its
  first height), or while the gripper command is closed. A joint command that
  reuses an IK solution of an earlier preview under a different waist is
  flagged with the predicted gripper-centre displacement.
  ``motion_risk_near_reference='descent'`` uses the route's final height only
  when the route ends at least ``motion_risk_near_m`` below its start, so a
  level transit or a wrist turn high above the table is not "near contact".
* ``ik_jaw_symmetry``: a parallel jaw is symmetric under 180 degrees about the
  flange approach axis z. ``report`` solves the flipped orientation of every
  new EEF target from the same seed and reports both candidates' joint change
  (``jaw_symmetry``); ``nearest`` uses the flipped orientation when it is
  admissible and changes the joints at least ``JAW_FLIP_MARGIN_RAD`` less (or
  the requested one is refused); the executed target then is the flipped pose.
  By default the comparison uses the chain seed only and runs before the
  multi-seed rescue and the alternatives search; ``ik_jaw_symmetry_after_preview``
  runs the full preview of the request first (its verdict is the requested
  admissibility) and keeps a flip only if the flipped command passes its own
  full preview.
* ``pinch_point`` (g2_crsb_90d only): the jaw pinch point, flange + [0, 0,
  ``pinch_point_offset_m``], in observations, previews and receipts, and
  ``robot_action`` ``eef_reference='pinch_point'`` (:mod:`.motion_extensions`).
  Default 0.2095 m: midpoint of the inner finger-pad face of the closed jaw
  (0.190-0.229 m along the flange +z axis; ``gripper_*_support_link`` visual
  mesh of ``assets-v36/robot/G2_crsB_90d/robot_fix.usda`` placed by the URDF
  ``G2_crsB_90D.urdf`` joint chain, which matches the USD link frames). The
  pads also slide 1.8 cm toward the tips while closing (open: 0.173-0.212 m).
  The 0.185 m gripper centre stays as it is.
* ``jaw_axis_report``: each jaw's closing axis and approach axis in base_link,
  planned (previews) and measured (receipts). The OmniPicker fingers move along
  flange x (contact_geometry); the CTEK 90d fingers along flange y (URDF
  ``idx51_ee_l_joint`` turns the gripper base 90 degrees about z).
* ``blocked_contact_receipts``: an arm whose measured flange ends farther than
  ``blocked_contact_residual_m`` from the forward kinematics of its last
  executed joint target is labelled ``blocked_by_contact_target_not_reached``.

``motion_reports_scope='g2_crsb_90d'`` (round 5) treats the six switches above other than
``pinch_point`` as off unless ``embodiment_profile`` is ``g2_crsb_90d``.
``grasp_outcome_version='v3'`` (round 5) makes closed_to_limit_empty conservative
(see ``grasp_outcomes``).

Only formal proprioception, the public robot URDF tree and the robot's own IK
are used. No scene, object, collision or evaluator state is read. This module
is not part of ``actor_source.SOURCE_FILES``.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ....core.config import RoboColiseumConfig
from .contract import FRAME, GRIPPER_MIN_RAD, MAX_HORIZON, require_supported_controls, validate_command
from .kinematics import ARM_JOINTS, BODY_JOINTS, frame_transform, pose_matrix, pose_vector

_DEFAULTS = RoboColiseumConfig()
CLOSED_INTENT_RAD = GRIPPER_MIN_RAD / 2   # a command above this (nearer 0) asks the jaw to close
LABEL_SETTLE_ROWS = 60                    # rows a jaw needs to settle (see the module docstring)
OPEN_TOLERANCE_RAD = .05
STILL_RAD = .005
STALL_ROW_RAD = 2e-4                      # v3: a jaw moving no more than this per consecutive row has stopped
JAW_FLIP_MARGIN_RAD = .05
MAX_JAW_ENTRIES = 16
MAX_SOLVED_TARGETS = 64
STALE_WAIST_MATCH_RAD = 2e-3
STALE_WAIST_RAD = .01
STATIONARY_RAD = 1e-3                     # a row moving no joint more than this stands still
END_LINKS = {"left": "arm_l_end_link", "right": "arm_r_end_link"}
# Jaw closing axis in flange axes per embodiment profile.
JAW_AXIS_LOCAL = {"g2_omnipicker": (1., 0., 0.), "g2_crsb_90d": (0., 1., 0.)}
SIDES = (("left", 0), ("right", 7))


class Settings:
    """Effective switch values; ``rc`` is a RoboColiseumConfig, a partial stand-in or None (all off)."""

    def __init__(self, rc=None):
        def get(name):
            return getattr(rc, name, getattr(_DEFAULTS, name)) if rc is not None else getattr(_DEFAULTS, name)
        self.grasp_settle_rows = int(get("grasp_settle_rows"))
        self.grasp_outcome_receipts = bool(get("grasp_outcome_receipts"))
        self.grasp_empty_gap_rad = float(get("grasp_empty_gap_rad"))
        self.grasp_thin_gap_rad = float(get("grasp_thin_gap_rad"))
        self.motion_risk_report = bool(get("motion_risk_report"))
        self.travel_rad = float(get("motion_risk_joint_travel_rad"))
        self.rotation_deg = float(get("motion_risk_wrist_rotation_deg"))
        self.near_m = float(get("motion_risk_near_m"))
        self.jaw_symmetry = get("ik_jaw_symmetry")
        self.pinch_point = bool(get("pinch_point"))
        self.pinch_offset_m = float(get("pinch_point_offset_m"))
        self.jaw_axis_report = bool(get("jaw_axis_report"))
        self.blocked_contact_receipts = bool(get("blocked_contact_receipts"))
        self.blocked_residual_m = float(get("blocked_contact_residual_m"))
        self.center_offset_m = float(get("gripper_center_offset_m"))
        self.until_still = bool(get("gripper_until_still"))
        self.chunk_dispatch = bool(get("chunk_dispatch"))
        self.grasp_outcome_version = get("grasp_outcome_version")
        self.near_reference = get("motion_risk_near_reference")
        self.jaw_after_preview = bool(get("ik_jaw_symmetry_after_preview"))
        self.profile = get("embodiment_profile") or "g2_omnipicker"
        self.grasp_empty_tight_gap_rad = float(get("grasp_empty_tight_gap_rad"))
        self.grasp_v3_settled_rows = int(get("grasp_v3_settled_rows"))
        self.grasp_v3_converging_gap_rad = float(get("grasp_v3_converging_gap_rad"))
        self.scope = get("motion_reports_scope")
        self.scope_suppressed = self.scope == "g2_crsb_90d" and self.profile != "g2_crsb_90d"
        if self.scope_suppressed:
            # robocoliseum.motion_reports_scope='g2_crsb_90d': the motion block is off on other embodiments.
            self.grasp_settle_rows = 0
            self.grasp_outcome_receipts = False
            self.motion_risk_report = False
            self.jaw_symmetry = "off"
            self.jaw_axis_report = False
            self.blocked_contact_receipts = False

    @property
    def preview_active(self):
        return bool(self.grasp_settle_rows or self.motion_risk_report or self.jaw_symmetry != "off"
                    or self.pinch_point or self.jaw_axis_report)

    @property
    def receipt_active(self):
        return (self.grasp_outcome_receipts or self.motion_risk_report or self.pinch_point
                or self.jaw_axis_report or self.blocked_contact_receipts)

    @property
    def active(self):
        return self.preview_active or self.receipt_active


def _r(value, digits=4):
    return None if value is None else round(float(value), digits)


def _vec(values, digits=4):
    return [round(float(x), digits) for x in values]


# --------------------------------------------------------------------------- forward kinematics

class ChainFK:
    """Flange poses in base_link from the public robot tree (``RobotBackend._model``).

    Only the joints between base_link and ``arm_{l,r}_end_link`` are evaluated
    (waist and arm); a model without that chain (injected test kinematics) is
    ``available=False``. Verified against Genie's published ``end_pose`` on the
    Season II A/B recordings: G2_crsB_90D and G2_omnipicker URDFs agree within
    7e-6 m.
    """

    def __init__(self, model):
        joints = model.get("joints", []) if isinstance(model, dict) else []
        self.base = model.get("base_link", FRAME) if isinstance(model, dict) else FRAME
        by_child = {joint.get("child"): joint for joint in joints if isinstance(joint, dict)}
        self.chains = {side: self._chain(by_child, link) for side, link in END_LINKS.items()}
        self.available = all(chain is not None for chain in self.chains.values())

    def _chain(self, by_child, link):
        chain, seen = [], set()
        while link != self.base:
            joint = by_child.get(link)
            if joint is None or link in seen:
                return None
            seen.add(link)
            axis = np.asarray(joint.get("axis", [1., 0., 0.]), dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            chain.append(dict(name=joint.get("name"), type=joint.get("type"), mimic=joint.get("mimic"),
                              origin=np.asarray(joint["T_parent_joint"], dtype=np.float64),
                              axis=axis / norm if norm > 1e-12 else axis))
            link = joint.get("parent")
        return list(reversed(chain))

    def flange(self, side, values):
        """4x4 base_link pose of ``arm_*_end_link``; ``values`` maps joint names to radians/metres."""
        matrix = np.eye(4)
        for joint in self.chains[side]:
            motion = np.eye(4)
            kind = joint["type"]
            if kind in ("revolute", "continuous", "prismatic"):
                mimic = joint["mimic"]
                value = (float(values.get(mimic["joint"], 0.))*mimic["multiplier"] + mimic["offset"]
                         if mimic else float(values.get(joint["name"], 0.)))
                if kind == "prismatic":
                    motion[:3, 3] = joint["axis"]*value
                else:
                    motion[:3, :3] = Rotation.from_rotvec(joint["axis"]*value).as_matrix()
            matrix = matrix @ joint["origin"] @ motion
        return matrix


def joint_values(side, arm_q7, waist):
    values = dict(zip(ARM_JOINTS[side], arm_q7))
    if waist:
        values.update(zip(BODY_JOINTS, waist))
    return values


def point_on_flange(matrix, offset_m):
    return (matrix[:3, 3] + matrix[:3, :3] @ np.array([0., 0., offset_m])).tolist()


def measured_flanges(payload):
    """{side: 4x4} from the published base_link end poses (None when missing)."""
    poses = payload["states"].get("end_pose", {}).get(FRAME, {})
    result = {}
    for side in ("left", "right"):
        pose = poses.get(side + "_arm")
        result[side] = None if pose is None else pose_matrix(list(pose["position"]) + list(pose["orientation"]))
    return result


# --------------------------------------------------------------------------- jaw axes and pinch point

def jaw_axes(settings, flanges, source):
    local = np.asarray(JAW_AXIS_LOCAL.get(settings.profile, JAW_AXIS_LOCAL["g2_omnipicker"]))
    arms = {}
    for side, matrix in flanges.items():
        if matrix is None:
            continue
        arms[side] = dict(closing_axis_base=_vec(matrix[:3, :3] @ local),
                          approach_axis_base=_vec(matrix[:3, 2]))
    flange_axis = {0: "x", 1: "y", 2: "z"}[int(np.argmax(np.abs(local)))]
    return dict(arms=arms, frame_id=FRAME, source_kind=source,
                semantics=(f"Unit vectors in base_link: the fingers close along closing_axis_base (flange {flange_axis}); "
                           "approach_axis_base is flange +z (palm to fingertips). A parallel jaw is symmetric under "
                           "180 degrees about the approach axis. Align the closing axis across the object's narrow width."))


def pinch_points(settings, flanges, source):
    arms = {side: dict(position_m=_vec(point_on_flange(matrix, settings.pinch_offset_m)))
            for side, matrix in flanges.items() if matrix is not None}
    return dict(arms=arms, frame_id=FRAME, offset_local_m=[0., 0., settings.pinch_offset_m], source_kind=source,
                semantics=(f"Jaw pinch point: flange + [0, 0, {settings.pinch_offset_m:g}] m, the midpoint of the closed "
                           f"finger pads (gripper centre: flange + [0, 0, {settings.center_offset_m:g}] m). Thin or flat "
                           "objects are pinched here, nearer the fingertips than the gripper centre."))


def observation_pinch_point(settings, robot_state):
    """Add ``pinch_point`` to each arm of an observation robot_state (measured flange pose)."""
    for side, arm in robot_state.get("arms", {}).items():
        pose = arm.get("ee_pose") or {}
        if "position_m" not in pose or "quaternion_xyzw" not in pose:
            continue
        matrix = pose_matrix(list(pose["position_m"]) + list(pose["quaternion_xyzw"]))
        arm["pinch_point"] = dict(position_m=_vec(point_on_flange(matrix, settings.pinch_offset_m)),
                                  offset_local_m=[0., 0., settings.pinch_offset_m], frame_id=FRAME,
                                  source_kind="forward_kinematics")
    return robot_state


# --------------------------------------------------------------------------- grasp settle rows

def _row_values(command, index):
    return {key: (value["values"][index] if isinstance(value, dict) else value[index]) for key, value in command.items()}


def _arms_body_close(command, a, b):
    """Arm and body targets of rows ``a`` and ``b`` agree within STATIONARY_RAD (IK re-solves of one pose drift)."""
    for name in ("left_arm", "right_arm", "waist", "head"):
        if name in command and max(abs(x-y) for x, y in zip(command[name]["values"][a], command[name]["values"][b])) > STATIONARY_RAD:
            return False
    return True


def _same_row(command, a, b):
    return (_arms_body_close(command, a, b) and command["left_effector"][a] == command["left_effector"][b]
            and command["right_effector"][a] == command["right_effector"][b])


def _stationary(command, index, seed_arms):
    """Arm and body targets of ``index`` equal the previous row's (row 0: the measured arm joints)."""
    if index == 0:
        arms = command["left_arm"]["values"][0] + command["right_arm"]["values"][0]
        return max(abs(a-b) for a, b in zip(arms, seed_arms)) <= STATIONARY_RAD
    return _arms_body_close(command, index, index-1)


def insert_settle_rows(command, seed_arms, seed_grippers, rows, budget):
    """Return ``(command, report)`` with hold rows after stationary gripper changes.

    A change at row i (either effector differs from the previous row, row 0 from
    ``seed_grippers``) on a stationary row starts a run of identical rows; when
    that run is shorter than ``rows``, copies of its last row are inserted after
    it. At most ``budget`` rows are added in total (earliest changes first).
    """
    count = len(command["left_arm"]["values"])
    previous = list(seed_grippers)
    plan = []
    for index in range(count):
        grips = [command["left_effector"][index][0], command["right_effector"][index][0]]
        changed = [side for side, a, b in zip(("left", "right"), grips, previous) if abs(a-b) > 1e-9]
        previous = grips
        if not changed or not _stationary(command, index, seed_arms):
            continue
        end = index + 1
        while end < count and _same_row(command, end, end-1):
            end += 1
        missing = rows - (end - index)
        if missing > 0:
            plan.append(dict(row=index, arms=changed, held_rows=end - index, end=end, missing=missing))
    report, inserted, remaining = [], {}, max(0, budget)
    for item in plan:
        added = min(item["missing"], remaining)
        remaining -= added
        entry = dict(row=item["row"], arms=item["arms"], held_rows=item["held_rows"], added_rows=added)
        if added < item["missing"]:
            entry["truncated_by_horizon"] = True
        report.append(entry)
        if added:
            inserted[item["end"]] = inserted.get(item["end"], 0) + added
    if not inserted:
        return command, report
    result = {key: ({**deepcopy(value), "values": []} if isinstance(value, dict) else []) for key, value in command.items()}
    for index in range(count + 1):
        for _ in range(inserted.get(index, 0)):
            for key, value in _row_values(command, index - 1).items():
                (result[key]["values"] if isinstance(result[key], dict) else result[key]).append(deepcopy(value))
        if index < count:
            for key, value in _row_values(command, index).items():
                (result[key]["values"] if isinstance(result[key], dict) else result[key]).append(deepcopy(value))
    return result, report


def apply_settle_rows(settings, result, observation, last_grippers, settle_allowance, line=False):
    """Insert settle rows into an admissible preview; returns the updated preview."""
    if result.get("status") != "admissible" or not result.get("command"):
        return result
    if settings.until_still or line:
        return dict(result, grasp_settle=dict(rows=settings.grasp_settle_rows, inserted=[],
            unavailable_reason="gripper_until_still_enabled" if settings.until_still else "line_path_rows_are_bound"))
    states = observation["states"]
    seed_grippers = list(last_grippers) if last_grippers is not None else list(states["gripper_states"])
    budget = MAX_HORIZON - settle_allowance - result["native_rows"]
    command, report = insert_settle_rows(result["command"], list(states["arm_joint_states"]), seed_grippers,
                                         settings.grasp_settle_rows, budget)
    added = sum(item["added_rows"] for item in report)
    result = dict(result, grasp_settle=dict(rows=settings.grasp_settle_rows, inserted=report, added_rows=added,
        semantics=("After a gripper target change on a stationary row the route holds that row until the jaw "
                   "target has been held this many rows (a jaw needs about 50-60 rows to settle); the rows are part "
                   + ("of this route and cost no extra dispatch." if settings.chunk_dispatch else
                      "of this route and each added row is sent as its own reply, so each costs one dispatch."))))
    if not added:
        return result
    rows = deepcopy(result.get("rows") or [])
    # Attribute added rows to the target row whose compiled rows they follow.
    bounds, first = [], 0
    for item in rows:
        bounds.append((first, first + item.get("native_rows", 0), item))
        first += item.get("native_rows", 0)
    for entry in report:
        if not entry["added_rows"]:
            continue
        for start, stop, item in bounds:
            if start <= entry["row"] < stop:
                item["native_rows"] = item.get("native_rows", 0) + entry["added_rows"]
                break
    native = len(command["left_arm"]["values"])
    return dict(result, command=command, rows=rows, native_rows=native,
                max_native_rows=native + settle_allowance)


# --------------------------------------------------------------------------- grasp outcomes

GRASP_SEMANTICS = ("Measured jaw vs the last commanded target. closed_to_limit_empty: the jaw reached its close "
                   "target, so it holds nothing. stalled_holding_at q: settled short of the target, something is "
                   "between the fingers; with thin_object_ambiguous (gap at most thin_gap_rad) a thin or flat "
                   "object may or may not be held: confirm in a fresh view of the object lifted clear. "
                   "still_moving: the target was held fewer than settle_rows rows or the jaw was still moving; "
                   "hold longer before judging. opened / opening_blocked_at q: an open command reached / "
                   "stopped short of its target. Jaw positions only, not contact truth.")
# robocoliseum.grasp_outcome_version='v2'. Season II native logs ([gripper-obs], settled closes): empty closes
# stop within 0.001 rad of the target on both robots; held objects stop 0.006-0.008 rad short (OmniPicker: pen,
# scraper) and 0.016-0.018 rad short (CTEK 90d: coin).
GRASP_SEMANTICS_V2 = (
    "Measured jaw vs the last commanded target. closed_to_limit_empty: the jaw closed to within empty_gap_rad of "
    "its target, so most likely nothing is between the fingers (empty closes stop within about 0.001 rad; a pen, "
    "scraper handle or coin stops 0.006-0.02 rad short); a paper-thin object can still be held: confirm it in a "
    "fresh view. stalled_holding_at q: settled short of the target, something is between the fingers; with "
    "thin_object_ambiguous (gap at most thin_gap_rad) a thin or flat object may or may not be held: confirm in a "
    "fresh view of the object lifted clear. still_moving: the target was held fewer than settle_rows rows or the "
    "jaw was still moving; hold longer before judging. opened / opening_blocked_at q: an open command reached / "
    "stopped short of its target. Jaw positions only, not contact truth.")

# robocoliseum.grasp_outcome_version='v3' (round 5). Round 3/4 trash runs: the pressing fist was relabelled
# closed_to_limit_empty in every receipt (37-84 labels per run), and the one paper-ball hold confirmed by the
# checker inside its action ended 0.0022 rad from the target after 83 rows (inside the 0.003 empty gap). Empty
# closes end within 0.0009 rad only after about 78 rows; shorter closes read up to 0.0044 short (see
# grasp_outcomes). A paper ball is soft: the jaw can slow on it and then squeeze it nearly flat, and only
# chunk-end readings reach the policy.
GRASP_SEMANTICS_V3 = (
    "Measured jaw vs the last commanded target. closed_to_limit_empty: the jaw closed to within tight_empty_gap_rad "
    "of its target and no reading showed it stopped short on the way, so most likely nothing is between the "
    "fingers. uncertain_check_view: the reading cannot tell a miss from a hold; look in a fresh view (object lifted "
    "clear, or still on the table) before regrasping. It is given when the jaw ended near its closed limit but not "
    "within the tight gap (empty_gap_rad) after the close had settled_rows rows, or when the jaw closed further "
    "after an earlier reading had it stalled short of the target: a soft or compressible object (a paper ball, cloth, foam, a sponge) can be squeezed nearly flat and "
    "still be held, or it slipped out. stalled_holding_at q: settled short of the target, something is between the "
    "fingers; with thin_object_ambiguous (gap at most thin_gap_rad) a thin or flat object may or may not be held: "
    "confirm in a fresh view of the object lifted clear. still_moving: the target was held fewer than settle_rows "
    "rows, the jaw was still moving, or it was within converging_gap_rad of the target before settled_rows rows "
    "(an empty close is still converging); hold longer before judging. still_converging on closed_to_limit_empty: "
    "near the limit before settled_rows rows, read as empty. rows_in_close: rows since the close target was set. "
    "opened / opening_blocked_at q: an open command reached / stopped short of its target. A close held unchanged "
    "from an earlier action is labelled only when the jaw moved during this action. Jaw positions only, not "
    "contact truth. For uncertain_check_view this overrides any general guidance that a gripper at its commanded "
    "closed position holds nothing.")


def _stopped_short_v3(settings, side, final, executed, held, trace):
    """v3: True when a measurement inside the final close hold of this action had the jaw stopped short of the
    target.

    A trace sample's row is placed from its control_row relative to the last sample (the end of ``executed``
    rows). Stopped: more than grasp_v3_converging_gap_rad (at least empty_gap_rad) short (slow empty closes still read 0.003-0.0044 short
    after 65-77 rows) and either moving at most STALL_ROW_RAD to the next consecutive row (an empty jaw closes
    0.002-0.005 rad per row while it is that far short) or taken at least grasp_v3_settled_rows rows after the
    close began (an empty close is within the converging gap by then). Needs at
    least two trace samples: per-row actions, or a chunk with max_settle_rows > 0; a plain chunk_dispatch action
    has one chunk-end sample and is judged by the cross-action rule in grasp_outcomes only."""
    samples = [(item.get("control_row"), item["state"]["arms"][side]["gripper"]["q_rad"][0])
               for item in (trace or []) if isinstance(item, dict) and item.get("state")]
    if len(samples) < 2 or any(row is None for row, _ in samples):
        return False
    last_row = samples[-1][0]
    start = executed - (held if held is not None else executed)
    short = max(settings.grasp_v3_converging_gap_rad, settings.grasp_empty_gap_rad)
    for (row, q), (next_row, next_q) in zip(samples, samples[1:]):
        index = executed - 1 - (last_row - row)
        if index < start or final - q <= short:
            continue
        if ((next_row - row == 1 and abs(next_q - q) <= STALL_ROW_RAD)
                or index - start + 1 >= settings.grasp_v3_settled_rows):
            return True
    return False


def grasp_outcomes(settings, command, executed, grippers_before, latest, trace=None, measured_before=None,
                   history=None):
    """Per-arm jaw labels after ``executed`` rows of ``command`` (rows beyond it repeat the last row).

    ``measured_before`` (the measured jaws when the action started) and ``history`` (a per-episode dict the
    caller keeps, side -> the close's start row and whether a stop short of the target was seen) are used only
    by ``grasp_outcome_version`` 'v3'."""
    count = len(command["left_arm"]["values"])
    arms = {}
    measured_all = latest["states"]["gripper_states"]
    v3 = settings.grasp_outcome_version == "v3"
    rows_now = None
    if v3 and trace and isinstance(trace[-1], dict) and isinstance(trace[-1].get("control_row"), int):
        rows_now = trace[-1]["control_row"]  # native row counter at the end of this action
    for index, side in enumerate(("left", "right")):
        rows = [row[0] for row in command[side + "_effector"][:min(executed, count)]]
        if not rows:
            continue
        rows += [rows[-1]] * max(0, executed - count)
        final = rows[-1]
        previous = grippers_before[index]
        changed = any(abs(value - previous) > 1e-9 for value in rows)
        closing = final > CLOSED_INTENT_RAD
        if not changed and not closing:
            continue
        held = None
        if changed:
            held = 0
            for value in reversed(rows):
                if abs(value - final) > 1e-9:
                    break
                held += 1
        measured = float(measured_all[index])
        gap = final - measured  # > 0: the jaw is more open than commanded
        before_q = None if measured_before is None else float(measured_before[index])
        if v3 and not changed and (before_q is None or abs(measured - before_q) <= STILL_RAD):
            continue  # v3: a close held from an earlier action whose jaw did not move adds nothing
        moving = None
        samples = [(item.get("control_row"), item["state"]["arms"][side]["gripper"]["q_rad"][0])
                   for item in (trace or [])[-2:] if isinstance(item, dict) and item.get("state")]
        if len(samples) == 2 and None not in (samples[0][0], samples[1][0]) and samples[1][0] - samples[0][0] == 1:
            moving = abs(samples[1][1] - samples[0][1]) > STILL_RAD
        unsettled = held is not None and held < LABEL_SETTLE_ROWS
        entry = dict(commanded_rad=_r(final), measured_rad=_r(measured), gap_rad=_r(gap),
                     rows_at_command=held, command_changed=changed)
        if v3:
            prior = (history or {}).get(side) if not changed else None
            if changed:
                close_rows = held
                start_row = None if rows_now is None else rows_now - held
            else:
                start_row = (prior or {}).get("start_row")
                close_rows = None if start_row is None or rows_now is None else rows_now - start_row
            if close_rows is not None:
                entry["rows_in_close"] = close_rows
        if closing and v3:
            # v3: a stop short of the target (contact) seen earlier in this close, then closing further, is a
            # squeeze or a slip. Across actions only a stalled_holding_at reading more than the converging gap
            # short counts as that stop: a jaw that was still_moving at the end of the earlier action is judged
            # on its final gap alone.
            stopped = (_stopped_short_v3(settings, side, final, executed, held, trace)
                       or bool(prior and prior.get("stopped")))
            # Chunk-end gaps of empty closes shrink with the rows the close has had (r3/r4 trash, 18 runs: 0.003
            # at 37 rows, 0.0012-0.0031 at 57-66 rows, 0.0011 at 70, 0.0039 and 0.0044 at 77 (right arm, ball never
            # picked), at most 0.0009 from 78 rows; the one confirmed near-limit paper-ball hold read 0.0022 after
            # 83 rows), so the near-limit band and the band up to grasp_v3_converging_gap_rad are judged only once
            # the close has had grasp_v3_settled_rows rows.
            converging = close_rows is not None and close_rows < settings.grasp_v3_settled_rows
            if gap <= settings.grasp_empty_tight_gap_rad and not stopped:
                outcome = "closed_to_limit_empty"
            elif gap <= settings.grasp_empty_gap_rad and not stopped and converging:
                outcome = "closed_to_limit_empty"
                entry["still_converging"] = True
            elif gap <= settings.grasp_empty_gap_rad:
                outcome = "uncertain_check_view"
                entry["uncertain_reason"] = ("closed_further_after_stopping_short" if stopped
                                             else "near_limit_outside_tight_gap")
            elif moving or (moving is None and unsettled) or (converging and gap <= settings.grasp_v3_converging_gap_rad):
                outcome = "still_moving"
            else:
                outcome = "stalled_holding_at"
                entry["thin_object_ambiguous"] = gap <= settings.grasp_thin_gap_rad
            if before_q is not None and not changed:
                entry["measured_before_rad"] = _r(before_q)
        elif closing:
            if gap <= settings.grasp_empty_gap_rad:
                outcome = "closed_to_limit_empty"
            elif moving or (moving is None and unsettled):
                outcome = "still_moving"
            else:
                outcome = "stalled_holding_at"
                entry["thin_object_ambiguous"] = gap <= settings.grasp_thin_gap_rad
        elif abs(gap) <= OPEN_TOLERANCE_RAD:
            outcome = "opened"
        elif moving or (moving is None and unsettled):
            outcome = "still_moving"
        else:
            outcome = "opening_blocked_at"
        entry["outcome"] = outcome
        entry["label"] = f"{outcome} {measured:.3f}" if outcome.endswith("_at") else outcome
        arms[side] = entry
        if v3 and history is not None:
            history[side] = dict(start_row=start_row, stopped=bool(closing and (stopped or (
                outcome == "stalled_holding_at" and gap > settings.grasp_v3_converging_gap_rad))))
    if not arms:
        return None
    if v3:
        return dict(arms=arms, units="Auriga gripper rad (-0.785 open, 0 closed)",
                    thresholds=dict(tight_empty_gap_rad=settings.grasp_empty_tight_gap_rad,
                                    settled_rows=settings.grasp_v3_settled_rows,
                                    converging_gap_rad=settings.grasp_v3_converging_gap_rad,
                                    empty_gap_rad=settings.grasp_empty_gap_rad, thin_gap_rad=settings.grasp_thin_gap_rad,
                                    settle_rows=LABEL_SETTLE_ROWS, open_tolerance_rad=OPEN_TOLERANCE_RAD),
                    semantics=GRASP_SEMANTICS_V3)
    return dict(arms=arms, units="Auriga gripper rad (-0.785 open, 0 closed)",
                thresholds=dict(empty_gap_rad=settings.grasp_empty_gap_rad, thin_gap_rad=settings.grasp_thin_gap_rad,
                                settle_rows=LABEL_SETTLE_ROWS, open_tolerance_rad=OPEN_TOLERANCE_RAD),
                semantics=GRASP_SEMANTICS_V2 if settings.grasp_outcome_version == "v2" else GRASP_SEMANTICS)


# --------------------------------------------------------------------------- blocked contact

def contact_tracking(settings, fk, command, executed, before, latest, receipt):
    count = len(command["left_arm"]["values"])
    if not executed or receipt.get("status") not in ("completed", "partial") or receipt.get("reason") in (
            "native_episode_ended", "execution_deadline", "cancelled", "progress_delivery_failed"):
        return None
    last = min(executed, count) - 1
    measured = measured_flanges(latest)
    waist = (command["waist"]["values"][last] if "waist" in command
             else list(latest["states"].get("waist_joint_states") or []))
    before_q = before["states"]["arm_joint_states"]
    arms = {}
    for side, offset in SIDES:
        target = command[side + "_arm"]["values"][last]
        if command[side + "_arm"]["kind"] != "JOINT_ABS" or max(abs(a-b) for a, b in zip(target, before_q[offset:offset+7])) <= .01:
            continue
        if fk is not None and fk.available and measured[side] is not None:
            predicted = fk.flange(side, joint_values(side, target, waist))
            error = float(np.linalg.norm(predicted[:3, 3] - measured[side][:3, 3]))
            source = "forward_kinematics_of_last_joint_target"
        else:
            residual = (receipt.get("endpoint_residuals") or {}).get(side) or {}
            error = residual.get("position_error_m")
            source = "endpoint_residuals"
            if error is None:
                continue
        blocked = error > settings.blocked_residual_m
        arms[side] = dict(final_flange_residual_m=_r(error), source_kind=source,
                          label="blocked_by_contact_target_not_reached" if blocked else "not_blocked")
    if not arms:
        return None
    return dict(arms=arms, threshold_m=settings.blocked_residual_m,
                semantics=("blocked_by_contact_target_not_reached: the flange stopped farther than threshold_m from where "
                           "its commanded joints place it; contact blocked the motion and the target was not reached."))


# --------------------------------------------------------------------------- motion risk

def _rotation_deg(a, b):
    return math.degrees((Rotation.from_matrix(a[:3, :3]).inv()*Rotation.from_matrix(b[:3, :3])).magnitude())


def route_risk(settings, fk, command, start, rows_used=None, heights=None, solved=None):
    """Joint travel, flange rotation and heights per arm of the first ``rows_used`` rows of ``command``."""
    states = start["states"]
    seed = list(states["arm_joint_states"])
    waist0 = list(states.get("waist_joint_states") or [])
    count = len(command["left_arm"]["values"]) if rows_used is None else min(rows_used, len(command["left_arm"]["values"]))
    joint_command = command["left_arm"]["kind"] == "JOINT_ABS"
    use_fk = fk is not None and fk.available and joint_command and bool(waist0)
    warnings, arms = [], {}
    for side, offset in SIDES:
        qs = [seed[offset:offset+7]] + [list(row) for row in command[side + "_arm"]["values"][:count]]
        waists = [waist0] + ([list(row) for row in command["waist"]["values"][:count]] if "waist" in command
                             else [waist0]*count)
        grips = [None] + [row[0] for row in command[side + "_effector"][:count]]
        steps = [sum(abs(a-b) for a, b in zip(qs[i], qs[i+1])) for i in range(count)]
        per_joint = [sum(abs(qs[i+1][j]-qs[i][j]) for i in range(count)) for j in range(7)]
        entry = dict(joint_travel_rad=_r(sum(steps)), max_joint_travel_rad=_r(max(per_joint) if per_joint else 0.))
        poses, rotations = None, None
        if use_fk:
            poses, cache = [], {}
            for q, waist in zip(qs, waists):
                key = (tuple(q), tuple(waist))
                if key not in cache:
                    cache[key] = fk.flange(side, joint_values(side, q, waist))
                poses.append(cache[key])
            rotations = [_rotation_deg(poses[i], poses[i+1]) for i in range(count)]
            heights_z = [point_on_flange(pose, settings.center_offset_m)[2] for pose in poses]
            entry.update(flange_rotation_deg=_r(sum(rotations), 2), net_flange_rotation_deg=_r(_rotation_deg(poses[0], poses[-1]), 2),
                         gripper_center_z_m=dict(start=_r(heights_z[0]), end=_r(heights_z[-1]), min=_r(min(heights_z))))
            references = []
            if settings.near_reference == "route_end" or heights_z[0] - heights_z[-1] >= settings.near_m:
                # 'descent' (motion_risk_near_reference): only a route that descends ends near something.
                references.append(("route_end", heights_z[-1]))
            worked = (heights or {}).get(side)
            if worked is not None and worked[0] - worked[1] >= settings.near_m:
                references.append(("lowest_this_episode", worked[1]))
            near = [any(abs(z - ref) <= settings.near_m for _, ref in references) for z in heights_z]
            near_steps = [i for i in range(count) if near[i] or near[i+1]]
            entry["near_contact"] = dict(reference_z_m={name: _r(value) for name, value in references},
                                         joint_travel_rad=_r(sum(steps[i] for i in near_steps)),
                                         flange_rotation_deg=_r(sum(rotations[i] for i in near_steps), 2))
        else:
            entry["flange_rotation_unavailable_reason"] = ("eef_route_not_compiled" if not joint_command
                                                           else "kinematic_model_has_no_arm_chain")
        closed_steps = [i for i in range(count) if grips[i+1] is not None and grips[i+1] > CLOSED_INTENT_RAD]
        entry["closed_gripper"] = dict(joint_travel_rad=_r(sum(steps[i] for i in closed_steps)),
                                       flange_rotation_deg=(_r(sum(rotations[i] for i in closed_steps), 2)
                                                            if rotations is not None else None))
        for kind, part in (("large_motion_near_contact", entry.get("near_contact")),
                           ("large_motion_with_closed_gripper", entry["closed_gripper"])):
            if part is None:
                continue
            travel_over = part["joint_travel_rad"] > settings.travel_rad
            rotation_over = part["flange_rotation_deg"] is not None and part["flange_rotation_deg"] > settings.rotation_deg
            if travel_over or rotation_over:
                warnings.append(dict(arm=side, kind=kind, joint_travel_rad=part["joint_travel_rad"],
                                     flange_rotation_deg=part["flange_rotation_deg"]))
        arms[side] = entry
    if joint_command and solved and fk is not None and fk.available:
        warnings.extend(_stale_waist(settings, fk, command, count, waist0, solved))
    report = dict(arms=arms, warnings=warnings,
                  thresholds=dict(joint_travel_rad=settings.travel_rad, flange_rotation_deg=settings.rotation_deg,
                                  near_m=settings.near_m),
                  semantics=("joint_travel_rad sums |joint change| over the route; flange_rotation_deg sums the flange "
                             "rotation between compiled rows (forward kinematics of each row under its waist). near_contact "
                             + ("counts the part of the route within near_m of the route's final gripper-centre height or of "
                                if settings.near_reference == "route_end" else
                                "counts the part of the route within near_m of its final gripper-centre height (only when the "
                                "route ends at least near_m below its start) or of ") +
                             "the lowest height this arm reached this episode; closed_gripper the part with a closed jaw "
                             "command. A warning means a large joint or wrist motion close to the table/target or while "
                             "holding: inspect the previewed pose in a fresh view first, or split the motion. No collision "
                             "check is made."))
    if joint_command and "waist" in command and fk is not None and fk.available and count:
        report["predicted_final_gripper_center_m"] = {
            side: _vec(point_on_flange(fk.flange(side, joint_values(side, command[side + "_arm"]["values"][count-1],
                                                                    command["waist"]["values"][count-1])),
                                       settings.center_offset_m)) for side, _ in SIDES}
    return report


def _stale_waist(settings, fk, command, count, waist0, solved):
    warnings, seen = [], set()
    for side, _ in SIDES:
        for index in range(count):
            q = command[side + "_arm"]["values"][index]
            waist = command["waist"]["values"][index] if "waist" in command else waist0
            for item in reversed(solved):
                if item["side"] != side or not item["waist"] or not waist:
                    continue
                if max(abs(a-b) for a, b in zip(q, item["q"])) > STALE_WAIST_MATCH_RAD:
                    continue
                difference = max(abs(a-b) for a, b in zip(waist, item["waist"]))
                if difference > STALE_WAIST_RAD and (side, tuple(item["q"])) not in seen:
                    seen.add((side, tuple(item["q"])))
                    intended = point_on_flange(fk.flange(side, joint_values(side, q, item["waist"])), settings.center_offset_m)
                    actual = point_on_flange(fk.flange(side, joint_values(side, q, waist)), settings.center_offset_m)
                    warnings.append(dict(arm=side, kind="stale_waist_joint_target", row=index,
                                         solved_waist_rad=_vec(item["waist"]), commanded_waist_rad=_vec(waist),
                                         predicted_gripper_center_m=_vec(actual),
                                         solved_gripper_center_m=_vec(intended),
                                         displacement_m=_r(np.linalg.norm(np.asarray(actual) - intended))))
                break
    return warnings


def remember_solutions(solved, preview_result, observation, command):
    """Record the EEF joint solutions of an admissible preview with the waist they were solved under."""
    if command["left_arm"]["kind"] != "EEF_ABS" or preview_result.get("status") != "admissible":
        return
    waist = list(observation["states"].get("waist_joint_states") or [])
    for target in preview_result.get("joint_targets") or []:
        for side, offset in SIDES:
            q = list(target[offset:offset+7])
            if not any(item["side"] == side and item["q"] == q and item["waist"] == waist for item in solved[-8:]):
                solved.append(dict(side=side, q=q, waist=waist))
    del solved[:-MAX_SOLVED_TARGETS]


def update_heights(settings, heights, payload):
    """Track per arm [first, lowest] measured gripper-centre height (base_link z)."""
    for side, matrix in measured_flanges(payload).items():
        if matrix is None:
            continue
        z = point_on_flange(matrix, settings.center_offset_m)[2]
        if side not in heights:
            heights[side] = [z, z]
        else:
            heights[side][1] = min(heights[side][1], z)


# --------------------------------------------------------------------------- IK jaw symmetry

def _assess(q, got, target, limits, knobs):
    from .motion_extensions import _assess as assess
    return assess(q, got, target, limits, knobs)


def jaw_symmetry(settings, command, observation, kinematics, knobs, requested_admissible=None):
    """Solve each new EEF target and its 180-degree jaw-equivalent from the same chain seed.

    Returns ``(command, report)``; with ``ik_jaw_symmetry='nearest'`` the command
    uses the flipped orientation for targets where it is admissible and changes
    the joints at least JAW_FLIP_MARGIN_RAD less (max |joint change| from the
    chain seed), or where only it is admissible. The chain seed is the measured
    joints, then the chosen solution of the previous target of that arm.
    ``requested_admissible`` (``ik_jaw_symmetry_after_preview``) is True when the full preview of the
    requested command (multi-seed rescue, alternatives) admitted it; it then replaces the chain-seed
    verdict of every requested row.
    """
    # robocoliseum.chassis_control: admit wheels here so kinematics.preview reports EEF targets with a base move.
    clean = require_supported_controls(validate_command(command), chassis=getattr(kinematics, "chassis", None) is not None)
    if clean["left_arm"]["kind"] != "EEF_ABS":
        return command, None
    frame = clean["left_arm"]["base_link"]
    transform = frame_transform(observation) if frame == FRAME else np.eye(4)
    seed = list(observation["states"]["arm_joint_states"])
    flip = Rotation.from_euler("z", 180, degrees=True)
    adjusted = deepcopy(clean)
    entries, flipped_rows = [], 0
    for side, offset in SIDES:
        name = side + "_arm"
        chain = seed[offset:offset+7]
        limits = kinematics.arm_limits[offset:offset+7]
        previous, previous_value = None, None
        for index, value in enumerate(clean[name]["values"]):
            if previous is not None and value == previous_value:
                adjusted[name]["values"][index] = list(adjusted[name]["values"][index-1])
                continue
            previous_value = value
            other = [*value[:3], *(Rotation.from_quat(value[3:])*flip).as_quat().tolist()]
            candidates = {}
            for label, pose in (("requested", value), ("flipped", other)):
                local = pose_vector(np.linalg.inv(transform) @ pose_matrix(pose))
                q, got = kinematics.solve(side, local, chain, knobs["ik_iterations"])
                verdict = _assess(q, got, local, limits, knobs)
                candidates[label] = dict(q=list(q), admissible=verdict["admissible"],
                                         max_joint_change_rad=max(abs(a-b) for a, b in zip(q, chain)),
                                         joint_travel_rad=sum(abs(a-b) for a, b in zip(q, chain)))
            requested, flipped = candidates["requested"], candidates["flipped"]
            if requested_admissible:
                requested["admissible"] = True
            choice = "requested"
            if settings.jaw_symmetry == "nearest" and flipped["admissible"] and (
                    not requested["admissible"]
                    or flipped["max_joint_change_rad"] < requested["max_joint_change_rad"] - JAW_FLIP_MARGIN_RAD):
                choice = "flipped"
                adjusted[name]["values"][index] = other
                flipped_rows += 1
            previous = candidates[choice]
            moving = requested["max_joint_change_rad"] > 1e-3  # an idle arm keeps its pose
            if moving and len(entries) < MAX_JAW_ENTRIES:
                entries.append(dict(row=index, arm=side, chosen=choice,
                    requested=dict(admissible=requested["admissible"],
                                   max_joint_change_rad=_r(requested["max_joint_change_rad"]),
                                   joint_travel_rad=_r(requested["joint_travel_rad"])),
                    flipped=dict(quaternion_xyzw=_vec(other[3:], 6), admissible=flipped["admissible"],
                                 max_joint_change_rad=_r(flipped["max_joint_change_rad"]),
                                 joint_travel_rad=_r(flipped["joint_travel_rad"]))))
            chain = previous["q"]
    report = dict(mode=settings.jaw_symmetry, rows=entries, flipped_rows=flipped_rows,
                  **(dict(requested_admissibility="full_preview" if requested_admissible else "chain_seed")
                     if settings.jaw_after_preview else {}),
                  semantics=("flipped is the requested pose turned 180 degrees about the flange approach axis z: the "
                             "same grasp for a parallel jaw (the wrist camera view turns with it). Both are solved from "
                             "the same seed; joint changes are from that seed (max and summed |change|). "
                             + ("'nearest' executes the flipped pose where it is admissible and moves the joints less."
                                if settings.jaw_symmetry == "nearest" else
                                "Use the flipped quaternion when it moves the joints much less.")))
    return (adjusted if flipped_rows else command), report


def keep_requested(report):
    """``ik_jaw_symmetry_after_preview``: the flipped command failed its full preview; report the request as chosen."""
    rows = [dict(entry, chosen="requested") for entry in report["rows"]]
    return dict(report, rows=rows, flipped_rows=0, flipped_command_refused_by_preview=True)


# --------------------------------------------------------------------------- preview / receipt entry points

def planned_flanges(fk, result, observation):
    """Final planned flange pose per arm (forward kinematics of the last compiled row)."""
    compiled = result.get("command")
    if fk is None or not fk.available or not compiled:
        return None
    waist = (compiled["waist"]["values"][-1] if "waist" in compiled
             else list(observation["states"].get("waist_joint_states") or []))
    if not waist:
        return None
    return {side: fk.flange(side, joint_values(side, compiled[side + "_arm"]["values"][-1], waist)) for side, _ in SIDES}


def annotate_preview(settings, result, observation, fk, *, last_grippers=None, settle_allowance=0, line=False,
                     heights=None, solved=None, jaw=None):
    if jaw is not None:
        result = dict(result, jaw_symmetry=jaw)
    if settings.grasp_settle_rows:
        result = apply_settle_rows(settings, result, observation, last_grippers, settle_allowance, line)
    if result.get("status") != "admissible" or not result.get("command"):
        return result
    if settings.motion_risk_report:
        result = dict(result, motion_risk=route_risk(settings, fk, result["command"], observation,
                                                     heights=heights, solved=solved))
    if settings.jaw_axis_report or settings.pinch_point:
        flanges = planned_flanges(fk, result, observation)
        if settings.jaw_axis_report:
            result = dict(result, jaw_axes=(jaw_axes(settings, flanges, "planned_forward_kinematics_of_final_row")
                                            if flanges else dict(unavailable_reason="kinematic_model_has_no_arm_chain")))
        if settings.pinch_point:
            result = dict(result, pinch_point=(pinch_points(settings, flanges, "planned_forward_kinematics_of_final_row")
                                               if flanges else dict(unavailable_reason="kinematic_model_has_no_arm_chain")))
    return result


def annotate_receipt(settings, receipt, command, before, latest, grippers_before, fk, *, heights=None, solved=None,
                     jaw_history=None):
    if latest is None or receipt.get("status") == "unknown":
        return receipt
    executed = receipt.get("completed_native_steps") or 0
    if settings.grasp_outcome_receipts and executed:
        outcome = grasp_outcomes(settings, command, executed, grippers_before, latest, receipt.get("actual_trace"),
                                 measured_before=(list(before["states"]["gripper_states"])
                                                  if settings.grasp_outcome_version == "v3" and before is not None
                                                  else None),
                                 history=jaw_history)
        if outcome is not None:
            receipt["grasp_outcome"] = outcome
    if settings.motion_risk_report and executed:
        receipt["motion_risk"] = route_risk(settings, fk, command, before, rows_used=executed,
                                            heights=heights, solved=solved)
    if settings.blocked_contact_receipts and executed:
        tracking = contact_tracking(settings, fk, command, executed, before, latest, receipt)
        if tracking is not None:
            receipt["contact_tracking"] = tracking
    if settings.jaw_axis_report or settings.pinch_point:
        flanges = measured_flanges(latest)
        if settings.jaw_axis_report:
            receipt["jaw_axes"] = jaw_axes(settings, flanges, "measured_end_pose")
        if settings.pinch_point:
            receipt["pinch_point"] = pinch_points(settings, flanges, "measured_end_pose")
    return receipt


def information(settings):
    """robot_information additions for the pinch point and jaw axis switches."""
    result = {}
    if settings.jaw_axis_report:
        local = JAW_AXIS_LOCAL.get(settings.profile, JAW_AXIS_LOCAL["g2_omnipicker"])
        result["jaw_axes"] = dict(closing_axis_flange=list(local), approach_axis_flange=[0., 0., 1.],
            note="The fingers close along closing_axis_flange; previews and receipts give it in base_link (jaw_axes).")
    if settings.pinch_point:
        result["pinch_point"] = dict(offset_local_m=[0., 0., settings.pinch_offset_m],
            note=(f"Jaw pinch point = flange + [0, 0, {settings.pinch_offset_m:g}] m in flange axes: the midpoint of the "
                  "closed finger pads (0.190-0.229 m); the pads slide about 1.8 cm toward the tips while closing. Thin "
                  "objects are pinched here. robot_action eef_reference='pinch_point' targets it."))
    return result
