"""G2 crsB 90d whole-body tasks (``g2crsb90d_wbc_*``, Genie 3.6 ``G2_crsB_90d_wbc.json``).

wbc keeps profile ``g2_crsb_90d`` (same arms, CTEK 90d jaw, waist 5 and head 3 as finemanip,
same wire ``robot_type``/``ee_type``) with native config ``G2_crsB_90d_wbc.json``, whose
robot USD ``robot_full_body_collision.usda`` adds the wheel-parking chassis. So ``SPECS``
stays empty and ``active_spec`` stays None: every consumer runs its g2_crsb_90d code. The
arms-only path needs only the wbc control binding
(``third_party/robocoliseum/native-control-G2_crsB_90d_wbc.json``, same limits as the 90d
binding).

Everything else here is default off:

- ``robocoliseum.s2_robot_notes_scope='all'``: :func:`evaluator_notes` (Genie 3.6 checker
  notes for the wbc checker kinds) and :func:`mechanism_notes` (per-task notes), reached
  through ``embodiments.family_notes``; :func:`robot_note` for robot_information.
- ``robocoliseum.chassis_control`` (requires the wbc config and ``chunk_dispatch``):
  :class:`Chassis` compiles ``wheels`` POSE_DELTA chunks (every row carries the full
  delta, padded to the rows the move needs, refused past 256 rows) and keeps the commanded
  SE(2) odometry and a base epoch; :func:`base_move_action` builds the ``robot_base_move``
  tool's action (``runtime/actions/robocoliseum_base_move.py``); :func:`instructions` is the
  execution-contract paragraph.
- ``robocoliseum.chassis_engage_hold``: the first actor reply of the episode carries
  ``wheels`` [0, 0, 0] so Genie installs its persistent base pose servo (backend).
- ``robocoliseum.wbc_contact_warning``: :func:`contact_warning` adds the receipt field
  ``wbc_contact_warning`` (measured arm residuals, base move marked commanded_not_measured).

Genie 3.6 facts used here (package ``source/geniesim_benchmark/src/geniesim_benchmark``
at 083793f): ``benchmark/policy/corobotpolicy.py`` ``_parse_result`` accepts ``wheels``
{kind POSE_DELTA, values [H, 3]} and copies the LAST row to every step of the chunk;
``benchmark/envs/pi_env.py`` ``_submit_chassis_target`` locks the anchor to the measured
base pose at chunk start and servoes towards anchor (+) [dx forward, dy left, dyaw CCW]
for chunk_len/30 s, then keeps holding that world target (``chassis_pose.py``) until
reset; a chunk without wheels leaves the last target in place. Limits ``pi_env.py:57-58``
1.0 m/s, 1.57 rad/s; the asset's wheel acceleration limit (15 rad/s^2 x 0.07 m) is about
1.05 m/s^2. ``chassis_states`` is always [0, 0, 0] (``pi_env.py`` get_observation): no
world pose of the base reaches the policy. None of this has run live yet.

This module is not part of ``actor_source.SOURCE_FILES``.
"""
from __future__ import annotations

from copy import deepcopy
import math

SPECS = {}

WBC_PROFILE = "g2_crsb_90d"
WBC_ROBOT_CONFIG = "G2_crsB_90d_wbc.json"
TASK_PREFIX = "g2crsb90d_wbc_"
ROWS_PER_S = 30
MAX_ROWS = 256
MAX_TRANSLATION_M = 5.0
WHEEL_RADIUS_M = .07
WHEEL_ACCEL_RAD_S2 = 15.0  # robot_full_body_collision.usda wheelParking:maxWheelAcceleration
CHASSIS_UNAVAILABLE_NOTE = "base motion is unavailable in this configuration (robocoliseum.chassis_control is off)"


def _config_error(reason):
    from .....core.config import ConfigError
    return ConfigError(reason)


def is_wbc(rc):
    return (getattr(rc, "embodiment_profile", None) == WBC_PROFILE
            and getattr(rc, "native_robot_config", None) == WBC_ROBOT_CONFIG)


def check_config(rc):
    """RoboColiseumConfig.__post_init__: chassis switches need the wbc robot (and chunk_dispatch)."""
    if (rc.chassis_control or rc.chassis_engage_hold) and not is_wbc(rc):
        raise _config_error("chassis_control_requires_g2_crsb_90d_wbc")
    if rc.chassis_control and not rc.chunk_dispatch:
        raise _config_error("chassis_control_requires_chunk_dispatch")
    if getattr(rc, "wbc_contact_warning", False) and not is_wbc(rc):
        raise _config_error("wbc_contact_warning_requires_g2_crsb_90d_wbc")


def _ramp_time(distance, speed, accel):
    """Rest-to-rest time over ``distance`` with a speed cap and a symmetric acceleration ramp."""
    if distance <= 0:
        return 0.
    if distance >= speed*speed/accel:
        return distance/speed + speed/accel
    return 2*math.sqrt(distance/accel)


def _compose(pose, delta):
    """SE(2) pose (+) delta, delta in the frame of ``pose``."""
    x, y, yaw = pose
    dx, dy, dyaw = delta
    c, s = math.cos(yaw), math.sin(yaw)
    heading = math.atan2(math.sin(yaw+dyaw), math.cos(yaw+dyaw))
    return [x + c*dx - s*dy, y + s*dx + c*dy, heading]


def frame_change(delta):
    """How base_link coordinates measured before a move map to the commanded new base_link.

    p_new = R(-dyaw) (p_old - [dx, dy, 0]); heights are unchanged (commanded, not measured)."""
    dx, dy, dyaw = (float(x) for x in delta)
    c, s = math.cos(dyaw), math.sin(dyaw)
    return dict(rule="p_new = R(-dyaw) @ (p_old - [dx, dy, 0]); z unchanged",
                rotation_new_from_old=[[c, s, 0.], [-s, c, 0.], [0., 0., 1.]],
                translation_old_m=[dx, dy, 0.], source_kind="commanded_not_measured")


class Chassis:
    """robocoliseum.chassis_control: base-move row budget, wheels compile and commanded odometry."""

    def __init__(self, rc):
        self.speed = float(rc.chassis_speed_mps)
        self.accel = float(rc.chassis_accel_mps2)
        self.yaw_rate = float(rc.chassis_yaw_rate_rps)
        self.yaw_accel = float(rc.chassis_yaw_accel_rps2)
        self.margin_s = float(rc.chassis_margin_s)
        self.pose = [0., 0., 0.]
        self.epoch = 0
        self.moves = 0
        self.uncertain = False

    def limits(self):
        return dict(planning_speed_mps=self.speed, planning_accel_mps2=self.accel,
                    planning_yaw_rate_rps=self.yaw_rate, planning_yaw_accel_rps2=self.yaw_accel,
                    planning_margin_s=self.margin_s, native_max_speed_mps=1.0, native_max_yaw_rate_rps=1.57,
                    max_rows=MAX_ROWS, rows_per_s=ROWS_PER_S)

    def move_time_s(self, delta):
        dx, dy, dyaw = (float(x) for x in delta)
        distance, turn = math.hypot(dx, dy), abs(dyaw)
        if distance == 0 and turn == 0:
            return 0.
        return (_ramp_time(distance, self.speed, self.accel) + _ramp_time(turn, self.yaw_rate, self.yaw_accel)
                + self.margin_s)

    def required_rows(self, delta):
        return max(1, math.ceil(ROWS_PER_S*self.move_time_s(delta) - 1e-9))

    def plan(self, delta, rows):
        """The row budget of one base move; ``rows`` is the route's own row count."""
        delta = [float(x) for x in delta]
        needed = self.required_rows(delta)
        report = dict(delta_xyyaw=delta, required_rows=needed, route_rows=rows, rows=max(rows, needed),
                      padded_rows=max(0, needed-rows), estimated_move_s=round(self.move_time_s(delta), 3),
                      admissible=True, rejection_reason=None)
        if math.hypot(delta[0], delta[1]) > MAX_TRANSLATION_M or abs(delta[2]) > math.pi + 1e-9:
            report.update(admissible=False, rejection_reason="g2_base_move_delta_out_of_range")
        elif report["rows"] > MAX_ROWS:
            report.update(admissible=False, rejection_reason="g2_base_move_exceeds_horizon")
        return report

    @staticmethod
    def pad(compiled, rows):
        """Every wheels row carries the final delta; hold rows (the last row repeated) pad to ``rows``."""
        compiled = deepcopy(compiled)
        final = list(compiled["wheels"]["values"][-1])
        compiled["wheels"]["values"] = [list(final) for _ in compiled["wheels"]["values"]]
        extra = rows - len(compiled["left_arm"]["values"])
        for key, value in compiled.items():
            values = value["values"] if isinstance(value, dict) else value
            values.extend(deepcopy(values[-1]) for _ in range(max(0, extra)))
        return compiled

    def check_route(self, command):
        """Execution guard for a reviewed JOINT_ABS route that carries wheels."""
        values = command["wheels"]["values"]
        if any(list(row) != list(values[-1]) for row in values):
            raise ValueError("g2_base_move_rows_must_repeat_the_final_delta")
        plan = self.plan(values[-1], len(values))
        if not plan["admissible"]:
            raise ValueError(plan["rejection_reason"])
        if plan["padded_rows"]:
            raise ValueError("g2_base_move_rows_below_required")
        return plan

    def odometry(self):
        return dict(commanded_pose_xyyaw=[round(x, 6) for x in self.pose], base_epoch=self.epoch,
                    base_moves=self.moves, frame="episode_start_base_link", source_kind="commanded_not_measured",
                    uncertain=self.uncertain)

    def record(self, delta, rows):
        """A dispatched and acknowledged base move: accumulate the command and bump the base epoch."""
        delta = [float(x) for x in delta]
        self.pose = _compose(self.pose, delta)
        self.epoch += 1
        self.moves += 1
        return dict(commanded_delta_xyyaw=delta, rows=rows, base_epoch=self.epoch,
                    odometry=self.odometry(), frame_change=frame_change(delta),
                    measured=False, note="The base pose is commanded, not measured; check the new view.")

    def mark_uncertain(self):
        """A base move whose dispatch is unknown: the base frame may have changed."""
        self.epoch += 1
        self.uncertain = True


def base_move_action(chassis, payload, last_grippers, args, identity, default_timeout_s):
    """The robocoliseum action of one ``robot_base_move`` call (one chunk, one dispatch).

    Arms hold their measured joints (as robot_wait does), grippers keep their last command
    (the measured opening before any command), waist and head are omitted (they keep their
    native targets); every row carries the full delta [forward_m, left_m, yaw_rad]."""
    from ..contract import ACTION_TYPE, FRAME, TCP
    from .....core.contracts import new_id
    allowed = {"observation_id", "forward_m", "left_m", "yaw_rad", "native_steps", "timeout_s", "action_id"}
    if not isinstance(args, dict) or set(args) - allowed:
        raise ValueError("invalid_g2_base_move_fields")
    delta = []
    for name in ("forward_m", "left_m", "yaw_rad"):
        value = args.get(name, 0.)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("invalid_g2_base_move_" + name)
        delta.append(float(value))
    if not any(delta):
        raise ValueError("g2_base_move_requires_a_nonzero_delta")
    needed = chassis.plan(delta, 1)
    if not needed["admissible"]:
        raise ValueError(needed["rejection_reason"])
    rows = args.get("native_steps", needed["required_rows"])
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError("invalid_g2_base_move_native_steps")
    if rows < needed["required_rows"]:
        raise ValueError("g2_base_move_rows_below_required:" + str(needed["required_rows"]))
    states = payload["states"]
    q = list(states["arm_joint_states"])
    half = len(q)//2
    grippers = list(last_grippers) if last_grippers is not None else list(states["gripper_states"])
    command = dict(left_arm=dict(kind="JOINT_ABS", values=[q[:half] for _ in range(rows)]),
                   right_arm=dict(kind="JOINT_ABS", values=[q[half:] for _ in range(rows)]),
                   left_effector=[[grippers[0]] for _ in range(rows)],
                   right_effector=[[grippers[1]] for _ in range(rows)],
                   wheels=dict(kind="POSE_DELTA", values=[list(delta) for _ in range(rows)]))
    timeout = args.get("timeout_s", max(60., min(300., rows/ROWS_PER_S*10)))
    if type(timeout) not in (int, float) or not 0 < timeout <= 300:
        raise ValueError("invalid_g2_base_move_timeout_s")
    return dict(schema_version="0.1", **identity, world_kind="observed", type=ACTION_TYPE,
                action_id=args.get("action_id") or new_id("action"), based_on_observation_id=args.get("observation_id"),
                mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command, timeout_s=float(timeout),
                hold_native_steps=rows,  # arms hold: measured arm drift while driving is reported, not a failure
                base_move_request=dict(delta_xyyaw=delta, rows=rows, required_rows=needed["required_rows"]))


CONTACT_WARNING_SCOPE = (
    "Measured: Genie arm_joint_states at the end of this dispatch against the last commanded arm row (the targets the "
    "chunk ended on; for robot_base_move the joints measured at its start), and how many rows the simulator "
    "acknowledged (a chunk is acknowledged whole, so after an episode end inside it that count is an upper bound). "
    "Not measured: the base pose (chassis_states is always zero), object poses and contact forces.")


def _arm_residuals(command, joints):
    """Per arm: the largest |measured - last commanded| joint error (rad), its joint index (0-based) and whether
    the arm held one joint target for the whole chunk (every row equal)."""
    result, offset = {}, 0
    for side in ("left", "right"):
        values = command[side+"_arm"]["values"]
        target = values[-1]
        errors = [abs(a-b) for a, b in zip(joints[offset:offset+len(target)], target)]
        offset += len(target)
        worst = max(range(len(errors)), key=errors.__getitem__)
        result[side] = dict(max_joint_error_rad=round(errors[worst], 4), joint_index=worst,
                            held=all(row == values[0] for row in values))
    return result


def contact_warning(threshold_rad, command, latest, receipt, chassis):
    """robocoliseum.wbc_contact_warning: the receipt field ``wbc_contact_warning`` of one executed dispatch.

    ``command`` is the executed JOINT_ABS route (arm rows per native row, optional ``wheels``),
    ``latest`` the observation payload after the dispatch, ``receipt`` the backend receipt so far and
    ``chassis`` the backend's :class:`Chassis` (None when chassis_control is off). Returns None for a
    rejected or unknown dispatch, or one stopped before any row ran (nothing measured after it). An arm is
    ``held`` when every row of its route is the same joint target (robot_base_move holds the joints measured at
    the start of the move). Warnings (each with a plain-text meaning):

    - ``arm_displaced_during_base_move``: a chunk with wheels whose held arm ended farther than
      ``threshold_rad`` from its held joints: something pushed it while driving (a held load, a pushed cart or
      door, or the scene), or a held load sagged under the hold; the base may have stopped short or turned.
    - ``arm_tracking_residual``: an arm with a moving route (any chunk), or a held arm in a chunk without
      wheels, that ended farther than ``threshold_rad`` from its last target. With wheels the chunk cannot
      settle (robot_action rejects settling with a base command), so a moving arm may also simply not have
      caught up with its last row when the chunk ended.
    - ``base_move_not_fully_executed``: a chunk with wheels ended by the episode (Genie drops the rest of a
      chunk at the episode end); ``executed_rows`` is then only an upper bound (``executed_rows_upper_bound``).

    A base move is always reported ``commanded_not_measured``: no warning means only that none of the
    above signals fired, not that the base reached the commanded pose.
    """
    if receipt.get("status") in ("rejected", "unknown") or not receipt.get("physics_advanced") or latest is None:
        return None
    rows = len(command["left_arm"]["values"])
    residuals = _arm_residuals(command, latest["states"]["arm_joint_states"])
    moves_base = chassis is not None and "wheels" in command
    over = sorted(side for side, value in residuals.items() if value["max_joint_error_rad"] > threshold_rad)
    displaced = [side for side in over if moves_base and residuals[side]["held"]]
    tracking = [side for side in over if side not in displaced]
    report = dict(threshold_rad=threshold_rad, arm_residuals=residuals, scope=CONTACT_WARNING_SCOPE, warnings=[])
    if moves_base:
        report["base_move"] = dict(commanded_delta_xyyaw=[float(x) for x in command["wheels"]["values"][-1]],
                                   commanded_rows=rows, executed_rows=receipt.get("executed_native_steps"),
                                   source_kind="commanded_not_measured", achieved="unknown",
                                   verify="Check a fresh camera view before using any coordinate.")
        if receipt.get("native_rows_are_upper_bound"):
            report["base_move"]["executed_rows_upper_bound"] = True
        if receipt.get("reason") == "native_episode_ended":
            report["warnings"].append(dict(kind="base_move_not_fully_executed", status=receipt.get("status"),
                                           reason=receipt.get("reason"),
                                           meaning="The episode ended during the wheels chunk; the simulator drops "
                                                   "the rest of the chunk, so the base may have moved less than "
                                                   "commanded."))
    if displaced:
        report["warnings"].append(dict(kind="arm_displaced_during_base_move", arms=displaced,
                                       meaning="A held arm ended away from its held joints while driving: something "
                                               "pushed it (a held load, a pushed object or contact with the scene), "
                                               "or a held load sagged under the hold; the base may have stopped "
                                               "short or turned."))
    if tracking:
        meaning = ("The arm ended away from its last target: contact or a sweep against an object, a load, or a "
                   "route too fast for its rows.")
        if moves_base:
            meaning += (" With wheels the chunk cannot settle, so the arm may also not have caught up with its last "
                        "row yet.")
        report["warnings"].append(dict(kind="arm_tracking_residual", arms=tracking, meaning=meaning))
    return report


TOOL_DESCRIPTION = (
    "Move the mobile base (wheels) by one pose delta in the current base_link frame: forward_m along +x, left_m along "
    "+y, yaw_rad counter-clockwise about +z, applied together. One call is one chunk and one dispatch: the arms hold "
    "their measured joints, the grippers keep their last command (a held object stays held), waist and head keep "
    "their targets. The chunk has at least the rows the move needs at the planning speed (more rows = more native "
    "steps of the stage's step limit); a move that cannot fit in 256 rows is refused, so split long routes. The "
    "receipt reports the commanded delta and the commanded pose since the episode start, which are not measured: "
    "check the new view. Every base_link coordinate from before the move (object positions, grasp points, remembered "
    "values) refers to the old base pose.")


def tool_definition(rc):
    number = lambda text: dict(type="number", description=text)  # noqa: E731
    properties = dict(
        observation_id=dict(type="string", description="Current formal observation reference."),
        forward_m=number(f"Metres along base +x (forward); default 0; at most {MAX_TRANSLATION_M:g} m together with left_m."),
        left_m=number("Metres along base +y (left); default 0."),
        yaw_rad=number("Radians counter-clockwise about base +z (positive turns left); default 0; |yaw| <= pi."),
        native_steps=dict(type="integer", minimum=1, maximum=MAX_ROWS, description=(
            "Optional total rows of the chunk; default and minimum: the rows the move needs at the planning limits.")),
        timeout_s=dict(type="number", exclusiveMinimum=0, maximum=300, description="Execution wait in seconds."),
    )
    return dict(type="function", name="robot_base_move", description=TOOL_DESCRIPTION,
                inputSchema=dict(type="object", additionalProperties=False, required=["observation_id"],
                                 properties=properties))


# robocoliseum.submission_compliance: the measurement fact alone; without compliance the private wbc_notes module's
# BASE_CHECKS sentences (checker rules) take its place.
_BASE_COMPLIANT = ("The base pose is not measured, so navigate from what the cameras show (landmarks, the target "
                   "object in front of the robot) and the task's step descriptions; after each move take a fresh look "
                   "before using any coordinate. ")


def _base_checks():
    from .wbc_notes import BASE_CHECKS
    return BASE_CHECKS


def instructions(rc):
    """Execution-contract paragraph (robocoliseum.chassis_control)."""
    text = ("Mobile base (robot_base_move): this robot can drive. The simulator reports no base position: "
            "chassis_states is always zero and every observation, depth point and end-effector pose is in the "
            "current base_link frame, which moves with the robot. A base move is one chunk and one dispatch; "
            "fold small corrections into the next move rather than sending separate small moves. "
            + (_BASE_COMPLIANT if getattr(rc, "submission_compliance", False) else _base_checks())
            + "robot_action may carry wheels only with JOINT_ABS arm rows (to carry or push something while "
            "driving); EEF_ABS targets cannot be combined with a base move.")
    if getattr(rc, "chassis_engage_hold", False):
        text += (" The base is held in place from your first motion on; between base moves it keeps its last "
                 "commanded pose.")
    else:
        text += (" Until the first base move the base is not position-held and arm reaches can push it back a "
                 "little; after a base move it holds its last commanded pose.")
    return text


def robot_note(rc):
    """robot_information base note (robocoliseum.s2_robot_notes_scope='all' on the wbc robot)."""
    if not getattr(rc, "chassis_control", False):
        return ("This G2 stands on a wheeled base (Genie robot G2_crsB_90d_wbc), but " + CHASSIS_UNAVAILABLE_NOTE
                + ": stages that need the base somewhere else cannot pass; do what the arms, waist and head can.")
    return ("This G2 stands on a wheeled base (Genie robot G2_crsB_90d_wbc). Move it with robot_base_move "
            "(forward_m, left_m, yaw_rad in the current base_link frame). No world pose is measured; the receipt's "
            "odometry is the sum of commanded moves. Coordinates from before a move refer to the old base pose.")


# ---------------------------------------------------------------- notes (s2_robot_notes_scope='all')
# The checker and task-mechanism notes live in the private wbc_notes module (core/submission_host_guard
# HARNESS_PRIVATE); s2_robot_notes_scope='all' is a forbidden option under robocoliseum.submission_compliance.
_NOTE_NAMES = ("WBC_NOTES", "WBC_FAMILY", "MECHANISM_HEADER", "MECHANISM_NOTES", "MECHANISM_NOTES_V6", "_BASE_CHECKS")


def __getattr__(name):
    if name in _NOTE_NAMES:
        from . import wbc_notes
        return getattr(wbc_notes, "BASE_CHECKS" if name == "_BASE_CHECKS" else name)
    raise AttributeError(name)


def evaluator_notes(task, rc):
    """Genie 3.6 checker notes for a wbc task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if not isinstance(task, str) or not task.startswith(TASK_PREFIX):
        return None
    from .wbc_notes import evaluator_notes as notes
    return notes(task, rc)


def mechanism_notes(task, rc):
    """Curated mechanism notes for a wbc task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if not isinstance(task, str) or not task.startswith(TASK_PREFIX):
        return None
    from .wbc_notes import mechanism_notes as notes
    return notes(task, rc)
