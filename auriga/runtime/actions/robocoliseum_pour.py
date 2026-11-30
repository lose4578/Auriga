"""``robocoliseum_pour``: pivot pour primitive (``robocoliseum.pour_primitive``, default off; Season II p2b).

Registered only when the switch is on (``runtime/tools/builtins.py``), so the tool catalogue is unchanged
otherwise. Geometry: ``robot/backends/robocoliseum/pour_primitive.py``. Every dispatch is an ordinary robot action
through ``ToolContext.execute`` (Harness admission, receipts and dispatch accounting as for robot_action); the
tool only decides, from each dispatch's measured receipt, whether to send the next one. The whole path is planned
and IK-checked (``RobotBackend.compile_motion_from``, which applies robocoliseum.ik_seeds / ik_alternatives when
they are enabled) before anything moves; an unreachable segment or a keep-out violation refuses the call. A
direct call that stops with the container tilted or low over the receiver (any stopped dispatch or refused chunk
preview after the approach began) runs a recovery planned from the measured flange pose (pivot back, rise, move
clear; ``stop_recovery``), and the receipt reports the measured end state. Executed chunks never take a jaw-symmetry
flipped command (it would turn the held object 180 degrees about the approach axis).

Nothing reads scene, object or evaluator state: the spout and mouth points come from the caller, the held object
is assumed rigid with the flange, and measured spout positions are that model applied to the measured flange pose.
The waist is never moved.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ...core.contracts import new_id
from ...core.tool_output import ToolOutput
from ...robot.backends.robocoliseum import pour_primitive as pp
from ...robot.backends.robocoliseum.contract import ACTION_TYPE, FRAME, MAX_HORIZON, TCP, options
from ..tools.registry import ToolSpec
from .robocoliseum import _embodiment, _response, _stage_command, _state

NAME = "robocoliseum_pour"
# Profiles whose arms take EEF_ABS rows through their own IK and report the measured flange pose (end_pose).
PROFILES = ("g2_omnipicker", "g1_omnipicker", "arx", "agilex")
TILT_FAMILIES = ("tilt_about_flange_x_deg", "tilt_about_flange_y_deg")
MAX_HELD_POINTS = 8
STOP_RECOVERY = ("return_and_retreat", "none")
ALL_SEGMENTS = pp.SEGMENTS + pp.RECOVERY_SEGMENTS
# Measured tilt (deg) above which the container counts as tilted (recovery, end state).
TILTED_DEG = 2.
# Metres below the carry height at which a spout near the mouth axis counts as low over the receiver.
LOW_M = 0.005
# Metres a recovery path may bring a tracked point deeper into the keep-out than it already is at the stop.
RECOVERY_KEEPOUT_SLACK_M = 0.002
NO_RECOVERY_REASONS = ("native_episode_ended", "current_observation_unavailable", "result_observation_unavailable")
WARNINGS = dict(
    rigid_grasp_assumed=("Spout positions and tilts are computed from the measured flange pose assuming the held "
                         "object did not move in the grasp; slip or rotation in the jaw is not measured."),
    fill_level_not_measured="The poured volume and the receiver's fill level are not measured.",
    collision_not_checked=("Only the tracked points are checked against the keep-out cylinder; arm links and the "
                           "rest of the held object are not."),
    max_tilt_commanded_not_measured=("pour_chunks='single': the maximum tilt and the hold are inside one chunk, so "
                                     "they are commanded, not measured; only chunk ends are measured."),
    container_left_tilted_or_over_receiver=("The sequence stopped and the measured end state is tilted or low over "
                                            "the receiver (see end_state); it may still be pouring."),
)


def _order(names):
    return sorted(set(names), key=ALL_SEGMENTS.index)


def _tool_offset(rc, spec):
    """Flange -> gripper centre in flange axes (metres)."""
    if spec is not None:
        return [float(x) for x in spec.tool_offset_m]
    return [0., 0., float(rc.gripper_center_offset_m)]


def definition(rc, spec=None):
    d = pp.DEFAULTS
    vector = lambda n, text: dict(type="array", items={"type": "number"}, minItems=n, maxItems=n,  # noqa: E731
                                  description=text)
    def number(lo, hi, default, text):
        return dict(type="number", minimum=lo, maximum=hi, **({} if default is None else dict(default=default)),
                    description=text)
    offset = _tool_offset(rc, spec)
    properties = dict(
        mode=dict(type="string", enum=["preview", "direct"], default="preview", description=(
            "preview plans and IK-checks every segment and moves nothing; direct plans, then executes.")),
        observation_id=dict(type="string", description="Current formal observation reference."),
        arm=dict(type="string", enum=["left", "right"], description=(
            "Arm holding the container; the other arm keeps its measured pose and last commanded gripper.")),
        spout_position_m=vector(3, (
            "base_link metres: the container's pour lip (spout) point in the current observation, e.g. measured from "
            "depth. It is assumed rigid with the flange from now on.")),
        mouth_center_m=vector(3, (
            "base_link metres: centre of the receiver's mouth at its rim top (e.g. the graduated cylinder's opening).")),
        tilt_deg=dict(type="number", minimum=pp.TILT_RANGE_DEG[0], maximum=pp.TILT_RANGE_DEG[1], description=(
            "Degrees: maximum tilt about the pour axis, relative to the flange orientation at the start of the call "
            "(it equals the container's tilt from upright only if the container is upright then). Required.")),
        hold_rows=dict(type="integer", minimum=0, maximum=MAX_HORIZON - 1, default=d["hold_rows"], description=(
            f"Native rows held at tilt_deg; default {d['hold_rows']}. Rows are control rows, not a fixed duration.")),
        pour_direction_xy=vector(2, (
            "Optional horizontal base_link direction (unitless, normalised) in which the spout leans, i.e. from the "
            "container toward the receiver. The pour axis is horizontal, through the spout, perpendicular to it. "
            "Default: horizontal direction from the gripper centre to the spout (right when the hand holds the side "
            "opposite the spout, e.g. a handle).")),
        rim_offset_m=number(0.002, 0.08, d["rim_offset_m"], (
            f"Metres: spout height above mouth_center_m during the pivot; default {d['rim_offset_m']:g}. Must exceed "
            "clearance_m.")),
        approach_height_m=number(0.02, 0.4, d["approach_height_m"], (
            "Metres above mouth_center_m at which the spout is carried to above the mouth (or the current spout "
            f"height if higher); default {d['approach_height_m']:g}. Choose it larger than how far the held object "
            "hangs below its spout, plus margin.")),
        descent_tilt_deg=number(0., 90., d["descent_tilt_deg"], (
            "Degrees of tilt reached while the spout descends from the carry height to the pivot point (and undone "
            f"while it rises again); default {d['descent_tilt_deg']:g}. A container's body hangs below its spout, so "
            "lowering it upright beside the rim can sweep the body into the receiver; tilting lifts the body away. "
            "Must not exceed tilt_deg. Liquid may already flow at this tilt, i.e. during the approach.")),
        max_tilt_deg_per_row=number(0.05, 5., d["max_tilt_deg_per_row"], (
            f"Degrees per native row, upper bound of the tilt rate while tilting and descending; default "
            f"{d['max_tilt_deg_per_row']:g} (a waypoint per step; joint interpolation can only add rows).")),
        return_deg_per_row=number(0.05, 5., None, (
            "Degrees per native row, upper bound of the rate back from tilt_deg; default max_tilt_deg_per_row.")),
        keepout_radius_m=number(0.005, 0.3, d["keepout_radius_m"], (
            "Metres: radius of the keep-out cylinder around the mouth axis; inside it every tracked point must stay "
            f"at least clearance_m above mouth_center_m. Default {d['keepout_radius_m']:g} (set it to the receiver's "
            "outer rim radius plus a margin).")),
        clearance_m=number(0., 0.05, d["clearance_m"], (
            f"Metres above the rim for tracked points inside keepout_radius_m; default {d['clearance_m']:g}. Each "
            "point's margin is also reduced by the planned IK residual there; points are checked at every waypoint "
            "and between waypoints.")),
        held_points_m=dict(type="array", minItems=1, maxItems=MAX_HELD_POINTS,
                           items=vector(3, "base_link point in metres."), description=(
            "Required, 1 to 8 base_link points (metres, current observation) on the held object's body to check "
            "against the keep-out cylinder along the whole path, e.g. the lowest point of its spout-side wall and "
            "its base edge. The spout, flange and gripper centre (flange + "
            f"{offset} m in flange axes) are always checked as well.")),
        retreat_clearance_m=number(0.01, 0.4, d["retreat_clearance_m"], (
            "Metres: after the pour, the spout moves horizontally, against the pour direction, until it is this far "
            f"from the mouth axis, at the carry height; default {d['retreat_clearance_m']:g}.")),
        end_spout_position_m=vector(3, (
            "Optional base_link metres: after the retreat, the spout moves horizontally to above this point at the "
            "carry height and then straight down to it (e.g. above the container's starting spot). Default: stop at "
            "the retreat point.")),
        line_step_m=number(0.002, 0.05, d["line_step_m"], (
            f"Metres: maximum spacing of straight-line waypoints; default {d['line_step_m']:g}.")),
        spout_tolerance_m=number(0.001, 0.02, d["spout_tolerance_m"], (
            "Metres: maximum lateral and vertical measured spout error at the pivot point after the approach (a "
            "larger error stops before the pivot tilt), and the IK and arrival position tolerance of the flange "
            "targets after the approach. The approach uses half of it as its flange position tolerance and an "
            "orientation tolerance of at most (spout_tolerance_m / 2) / spout lever, so a target reached within "
            "tolerance keeps the spout within spout_tolerance_m; the preview refuses when the planned IK residual "
            f"at the pivot point already exceeds it. Default {d['spout_tolerance_m']:g}.")),
        orientation_tolerance_rad=number(0.005, 0.35, round(d["orientation_tolerance_rad"], 4), (
            "Radians: IK and arrival orientation tolerance of the flange targets (the approach may use less, see "
            "spout_tolerance_m), and the maximum measured tilt and off-axis error after the approach; default "
            f"{d['orientation_tolerance_rad']:.4f} (3 degrees).")),
        gripper_rad=dict(type="number", minimum=-.785, maximum=0, description=(
            "Optional gripper command held throughout (-0.785 open, 0 closed = full grip force). Default: keep the "
            "last commanded value.")),
        approach_settle_rows=dict(type="integer", minimum=0, maximum=120, default=d["approach_settle_rows"],
                                  description=(
            "Native rows allowed for settling after the approach if its targets have not arrived (one extra "
            f"dispatch if used); default {d['approach_settle_rows']}; 0 disables.")),
        pour_chunks=dict(type="string", enum=["single", "per_segment"], default=d["pour_chunks"], description=(
            "'single' (default): tilt, hold and return in one dispatch when they fit in 256 rows (split otherwise); "
            "only its end is measured. 'per_segment': tilt, hold and return as separate dispatches, so the tilt "
            "reached and the spout position at maximum tilt are measured; each extra dispatch may let the hold run "
            "longer by the dispatch gap.")),
        timeout_s=dict(type="number", exclusiveMinimum=0, maximum=300, default=d["timeout_s"], description=(
            f"Execution wait per dispatch in seconds; default {d['timeout_s']:g}.")),
        stop_recovery=dict(type="string", enum=list(STOP_RECOVERY), default=STOP_RECOVERY[0], description=(
            "'return_and_retreat' (default): when a direct call stops with the container tilted or below the carry "
            "height near the mouth, plan from the measured flange pose a pivot back to at most descent_tilt_deg, a "
            "rise to the carry height and a horizontal move clear of the receiver, IK- and keep-out-check it and "
            "execute it (extra dispatches, reported under recovery). 'none': leave the container where it stopped "
            "(the receipt's end_state says whether it is still tilted).")),
    )
    return dict(type="function", name=NAME, description=(
        "Pivot pour of a held container into a receiver (robocoliseum pour primitive). Carries the measured spout "
        "point to above the receiver's mouth at a carry height, lowers it to rim_offset_m above the mouth centre "
        "while tilting to descent_tilt_deg, then rotates the container about a horizontal axis through the spout "
        "(spout fixed above the mouth) to tilt_deg at a bounded rate, holds, rotates back along the same path, "
        "rises and moves horizontally away from the receiver before any descent. The whole path is planned, "
        "IK-checked and checked against a keep-out cylinder around the mouth before anything moves; any refused "
        "segment refuses the call. Executes as dispatches: approach, pour, exit (a part over 256 rows is split); "
        "it stops before the pivot tilt when the measured spout misses the pivot point by more than "
        "spout_tolerance_m or the measured tilt misses descent_tilt_deg (liquid may already flow at "
        "descent_tilt_deg). A stop with the container tilted or low over the receiver is followed by a recovery "
        "(stop_recovery). The held object is assumed rigid in the grasp: receipt spout points and tilts are "
        "computed from the measured flange pose, and the fill level is not measured."),
        inputSchema=dict(type="object", additionalProperties=False, properties=properties,
                         required=["observation_id", "arm", "spout_position_m", "mouth_center_m", "tilt_deg",
                                   "held_points_m"]))


def _number(arguments, name, lo, hi, default):
    value = arguments.get(name, default)
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError("invalid_robocoliseum_pour_" + name)
    return float(value)


def _integer(arguments, name, lo, hi, default):
    value = arguments.get(name, default)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("invalid_robocoliseum_pour_" + name)
    return value


def parse(rc, spec, arguments):
    allowed = set(definition(rc, spec)["inputSchema"]["properties"])
    if set(arguments) - allowed:
        raise ValueError("invalid_robocoliseum_pour_fields:" + ",".join(sorted(set(arguments) - allowed)))
    d = pp.DEFAULTS
    mode = arguments.get("mode", "preview")
    if mode not in ("preview", "direct"):
        raise ValueError("invalid_robocoliseum_pour_mode")
    if arguments.get("arm") not in ("left", "right"):
        raise ValueError("invalid_robocoliseum_pour_arm")
    args = dict(mode=mode, arm=arguments["arm"], spout=pp.point(arguments.get("spout_position_m"), "spout_position_m"),
                mouth=pp.point(arguments.get("mouth_center_m"), "mouth_center_m"),
                pour_direction_xy=arguments.get("pour_direction_xy"))
    if "tilt_deg" not in arguments:
        raise ValueError("invalid_robocoliseum_pour_tilt_deg")
    args["tilt_deg"] = _number(arguments, "tilt_deg", *pp.TILT_RANGE_DEG, None)
    for name, lo, hi in (("rim_offset_m", .002, .08), ("approach_height_m", .02, .4), ("descent_tilt_deg", 0., 90.),
                         ("max_tilt_deg_per_row", .05, 5.), ("keepout_radius_m", .005, .3), ("clearance_m", 0., .05),
                         ("retreat_clearance_m", .01, .4), ("line_step_m", .002, .05), ("spout_tolerance_m", .001, .02),
                         ("orientation_tolerance_rad", .005, .35), ("timeout_s", 1e-9, 300.)):
        args[name] = _number(arguments, name, lo, hi, d[name])
    args["return_deg_per_row"] = _number(arguments, "return_deg_per_row", .05, 5., args["max_tilt_deg_per_row"])
    args["hold_rows"] = _integer(arguments, "hold_rows", 0, MAX_HORIZON - 1, d["hold_rows"])
    args["approach_settle_rows"] = _integer(arguments, "approach_settle_rows", 0, 120, d["approach_settle_rows"])
    if args["descent_tilt_deg"] > args["tilt_deg"]:
        raise ValueError("robocoliseum_pour_descent_tilt_deg_exceeds_tilt_deg")
    if args["approach_height_m"] < args["rim_offset_m"]:
        raise ValueError("robocoliseum_pour_approach_height_m_below_rim_offset_m")
    if args["rim_offset_m"] <= args["clearance_m"]:
        # The spout itself sits at rim_offset_m above the mouth inside the keep-out radius.
        raise ValueError("robocoliseum_pour_rim_offset_m_not_above_clearance_m")
    args["stop_recovery"] = arguments.get("stop_recovery", STOP_RECOVERY[0])
    if args["stop_recovery"] not in STOP_RECOVERY:
        raise ValueError("invalid_robocoliseum_pour_stop_recovery")
    args["pour_chunks"] = arguments.get("pour_chunks", d["pour_chunks"])
    if args["pour_chunks"] not in ("single", "per_segment"):
        raise ValueError("invalid_robocoliseum_pour_pour_chunks")
    held = arguments.get("held_points_m")
    if not isinstance(held, list) or not 1 <= len(held) <= MAX_HELD_POINTS:
        raise ValueError("invalid_robocoliseum_pour_held_points_m")
    args["held_points"] = [pp.point(p, "held_points_m") for p in held]
    end = arguments.get("end_spout_position_m")
    args["end_spout_position_m"] = None if end is None else pp.point(end, "end_spout_position_m")
    gripper = arguments.get("gripper_rad")
    if gripper is not None and (type(gripper) not in (int, float) or not -.785 <= gripper <= 0):
        raise ValueError("invalid_robocoliseum_pour_gripper_rad")
    args["gripper_rad"] = None if gripper is None else float(gripper)
    return args


def _round(values, digits=4):
    return [round(float(x), digits) for x in values]


def _targets(frame, rows):
    targets = []
    for segment, spout, tilt in rows:
        position, quaternion = frame.flange(spout, tilt)
        targets.append(dict(segment=segment, spout=spout, tilt_deg=tilt, position_m=position.tolist(),
                            quaternion_xyzw=quaternion.tolist()))
    return targets


def build(rc, spec, args, state):
    """Geometric plan from the measured state: waypoints with flange targets and tracked points (the keep-out is
    checked after the IK compile, with its residuals: ``check_keepout``)."""
    pose = state["arms"][args["arm"]]["ee_pose"]
    f0, q0 = list(pose["position_m"]), list(pose["quaternion_xyzw"])
    center = np.asarray(f0) + Rotation.from_quat(q0).apply(_tool_offset(rc, spec))
    direction, source = pp.pour_direction(args["pour_direction_xy"], args["spout"], center)
    frame = pp.HeldFrame(f0, q0, args["spout"], pp.pour_axis(direction))
    rows, pivot, entry = pp.waypoints(frame, args["spout"], args["mouth"], direction, args)
    tracked = dict(spout=args["spout"], flange=np.asarray(f0), gripper_center=center)
    tracked.update({f"held_point_{index}": p for index, p in enumerate(args["held_points"])})
    targets = _targets(frame, rows)
    geometry = dict(pivot_m=_round(pivot), carry_point_m=_round(entry), pour_direction_xy=_round(direction[:2]),
                    pour_direction_source=source, pour_axis=_round(frame.axis),
                    spout_local_m=_round(frame.spout_local), spout_lever_m=round(float(np.linalg.norm(frame.spout_local)), 4),
                    tilt_deg=args["tilt_deg"], descent_tilt_deg=args["descent_tilt_deg"])
    pivot_index = max(i for i, target in enumerate(targets) if target["segment"] == "descend")
    return dict(frame=frame, rows=rows, targets=targets, tracked_points=tracked, tracked=sorted(tracked),
                direction=direction, carry_z=float(entry[2]), pivot_index=pivot_index, geometry=geometry,
                start=(np.asarray(args["spout"]), 0.))


def check_keepout(args, plan, chunks):
    """Keep-out report of the plan with the compiled IK residuals (rows not compiled count as exact)."""
    plan["keepout"] = pp.keepout_report(plan["frame"], plan["rows"], plan["tracked_points"], args["mouth"],
                                        args["keepout_radius_m"], args["clearance_m"], start=plan["start"],
                                        residuals=_residuals(chunks))
    return plan["keepout"]


def _residuals(chunks):
    return {i: value for chunk in chunks for i, value in chunk["residuals"].items()}


def _stages(args, targets):
    stages = []
    for target in targets:
        stage = dict(arm=args["arm"], kind="move", position_m=target["position_m"],
                     quaternion_xyzw=target["quaternion_xyzw"])
        if args["gripper_rad"] is not None:
            stage["gripper_rad"] = args["gripper_rad"]
        stages.append(stage)
    return stages


def _tolerances(args, lever, group):
    """(position_m, orientation_rad) IK and arrival tolerances of a dispatch group. The approach splits
    spout_tolerance_m between the flange position and the orientation error times the spout lever, so a target
    reached within tolerance keeps the spout within spout_tolerance_m of the pivot point."""
    if group != "approach":
        return args["spout_tolerance_m"], args["orientation_tolerance_rad"]
    half = args["spout_tolerance_m"] / 2
    return half, (min(args["orientation_tolerance_rad"], half / lever) if lever > 1e-6
                  else args["orientation_tolerance_rad"])


def _action(context, runtime, command, args, settle, tolerances):
    return dict(schema_version="0.1", **context.identity, world_kind="observed", type=ACTION_TYPE,
                action_id=new_id("action"), based_on_observation_id=runtime.latest["observation_id"],
                mode="absolute", frame_id=FRAME, tcp_config_id=TCP, timeout_s=args["timeout_s"], command=command,
                **options(dict(max_settle_rows=settle, position_tolerance_m=tolerances[0],
                               orientation_tolerance_rad=tolerances[1])))


def _reachable_tilts(result):
    found = [dict(arm=item.get("arm"), reachable=[entry for entry in item.get("reachable", [])
                                                  if entry.get("family") in TILT_FAMILIES])
             for item in result.get("alternatives") or [] if isinstance(item, dict)]
    return [item for item in found if item["reachable"]]


def _units(args):
    """Dispatch units: (group, segments)."""
    if args["pour_chunks"] == "per_segment":
        return [("approach", ("lift", "transfer", "descend")), ("pour", ("tilt",)), ("pour", ("hold",)),
                ("pour", ("untilt",)), ("exit", ("ascend", "retreat"))]
    return [(group, segments) for group, segments in pp.GROUPS]


def compile_plan(context, runtime, spec, args, targets, lever, units, seed=None):
    """IK-check every dispatch unit, each seeded by the previous chunk's last joint targets (the first by ``seed``,
    None = measured joints); split a unit whose compiled rows (plus settle allowance) exceed 256. Returns
    (chunks, failure or None); each chunk keeps its rows' IK residuals {target index: (position_m, orientation_rad)}."""
    chunks = []
    for group, segments in units:
        index = [i for i, target in enumerate(targets) if target["segment"] in segments]
        if not index:
            continue
        settle = args["approach_settle_rows"] if group == "approach" else 0
        tolerances = _tolerances(args, lever, group)
        limit = MAX_HORIZON - settle
        position, size = 0, min(limit, len(index))
        while position < len(index):
            part = index[position:position + size]
            last = position + size >= len(index)
            stages = _stages(args, [targets[i] for i in part])
            action = _action(context, runtime, _stage_command(runtime, stages, spec)[0], args, settle if last else 0,
                             tolerances)
            result = runtime.robot.compile_motion_from(action, seed)
            rows = result.get("rows") or []
            if result.get("status") == "admissible":
                bound, residuals = {}, {}
                for row, i in zip(rows, part):
                    error = (row.get("residuals") or {}).get(args["arm"])
                    if error is not None:
                        residuals[i] = (float(error["position_error_m"]), float(error["orientation_error_rad"]))
                        value = residuals[i][0] + residuals[i][1] * lever
                        name = targets[i]["segment"]
                        bound[name] = max(bound.get(name, 0.), value)
                chunks.append(dict(group=group, rows=part, native_rows=result.get("native_rows"),
                                   settle_allowance_rows=settle if last else 0, tolerances=tolerances,
                                   residuals=residuals,
                                   planned_spout_error_bound_m={k: round(v, 4) for k, v in bound.items()}))
                seed = (result.get("joint_targets") or [None])[-1]
                position += size
                size = min(limit, len(index) - position)
                continue
            horizon = len(rows) == len(part) and all(row.get("admissible", True) for row in rows)
            if horizon and size > 1:
                size = max(1, size // 2)
                continue
            failed = next((row for row in rows if not row.get("admissible", True)), None)
            failed_index = part[failed["index"]] if failed is not None and failed["index"] < len(part) else None
            target = targets[failed_index] if failed_index is not None else None
            failure = dict(status="rejected", reason=result.get("rejection_reason") or "ik_refused", group=group,
                           segment=(target or {}).get("segment"),
                           tilt_deg=round(target["tilt_deg"], 2) if target else None,
                           spout_m=_round(target["spout"]) if target else None,
                           failed_row_residuals=failed.get("residuals") if failed else None,
                           joint_limits_satisfied=failed.get("joint_limits_satisfied") if failed else None)
            if target is not None and target["segment"] in ("tilt", "descend"):
                # Every earlier target compiled (units follow the path order): the tilt reached before the failure,
                # across the descend/tilt boundary.
                previous = [targets[i]["tilt_deg"] for i in range(failed_index)
                            if targets[i]["segment"] in ("tilt", "descend")]
                if previous:
                    failure["reachable_up_to_tilt_deg"] = round(max(previous), 2)
            tilts = _reachable_tilts(result)
            if tilts:
                failure["reachable_tilts"] = tilts
            return chunks, failure
    return chunks, None


def _segment_summary(plan, chunks):
    targets, summary = plan["targets"], []
    bounds = {}
    for chunk in chunks:
        for name, value in chunk["planned_spout_error_bound_m"].items():
            bounds[name] = max(bounds.get(name, 0.), value)
    for name in pp.SEGMENTS:
        rows = [target for target in targets if target["segment"] == name]
        if not rows:
            continue
        summary.append(dict(segment=name, waypoints=len(rows), end_spout_m=_round(rows[-1]["spout"]),
                            end_tilt_deg=round(rows[-1]["tilt_deg"], 2),
                            planned_spout_error_bound_m=bounds.get(name)))
    return summary


def _pivot_bound(plan, chunks):
    """Planned spout error bound (IK residuals) at the pivot point, the approach's last target; None if not compiled."""
    value = _residuals(chunks).get(plan["pivot_index"])
    return None if value is None else round(value[0] + value[1] * plan["geometry"]["spout_lever_m"], 4)


def preview_report(args, plan, chunks, failure):
    keepout = dict(radius_m=args["keepout_radius_m"], top_z_m=round(float(args["mouth"][2]) + args["clearance_m"], 4),
                   points=plan["keepout"], checked_points=plan["tracked"], substeps=pp.KEEPOUT_SUBSTEPS,
                   ik_residual_allowance=True)
    violations = sorted(name for name, value in plan["keepout"].items() if value["min_margin_m"] < 0)
    lever = plan["geometry"]["spout_lever_m"]
    approach = _tolerances(args, lever, "approach")
    report = dict(status="planned", geometry=plan["geometry"], keepout=keepout,
                  segments=_segment_summary(plan, chunks),
                  chunks=[dict(group=chunk["group"], segments=_order(plan["targets"][i]["segment"] for i in chunk["rows"]),
                               waypoint_rows=len(chunk["rows"]), native_rows=chunk["native_rows"],
                               settle_allowance_rows=chunk["settle_allowance_rows"]) for chunk in chunks],
                  approach_check=dict(pivot_spout_error_bound_m=_pivot_bound(plan, chunks),
                                      spout_tolerance_m=args["spout_tolerance_m"],
                                      approach_position_tolerance_m=round(approach[0], 5),
                                      approach_orientation_tolerance_rad=round(approach[1], 5)),
                  physics_advanced=False,
                  warnings=[WARNINGS["rigid_grasp_assumed"], WARNINGS["fill_level_not_measured"],
                            WARNINGS["collision_not_checked"]]
                  + ([WARNINGS["max_tilt_commanded_not_measured"]] if args["pour_chunks"] == "single" else []))
    if failure is not None:
        report.update(status="rejected", refusal=failure, estimated_dispatches=None)
        return report
    if violations:
        report.update(status="rejected", estimated_dispatches=None,
                      refusal=dict(status="rejected", reason="keepout_violation", points=violations))
        return report
    bound = report["approach_check"]["pivot_spout_error_bound_m"]
    if bound is not None and bound > args["spout_tolerance_m"]:
        # The execution check after the approach would stop on this plan's own IK residual.
        report.update(status="rejected", estimated_dispatches=None,
                      refusal=dict(status="rejected", reason="planned_pivot_spout_error_exceeds_spout_tolerance_m",
                                   pivot_spout_error_bound_m=bound, spout_tolerance_m=args["spout_tolerance_m"]))
        return report
    settles = sum(1 for chunk in chunks if chunk["settle_allowance_rows"])
    report["estimated_dispatches"] = dict(min=len(chunks), max=len(chunks) + settles)
    return report


def _measure(frame, state, arm, target):
    pose = state["arms"][arm]["ee_pose"]
    spout, tilt, off = frame.measured(pose["position_m"], pose["quaternion_xyzw"])
    return dict(planned_spout_m=_round(target["spout"]), measured_spout_m=_round(spout),
                spout_error=pp.spout_error(spout, target["spout"]), planned_tilt_deg=round(target["tilt_deg"], 2),
                measured_tilt_deg=round(tilt, 2), measured_off_axis_deg=round(off, 2),
                jaw_q_rad=round(float(state["arms"][arm]["gripper"]["q_rad"][0]), 4))


def _chunk_summary(chunk, targets, result):
    receipt = result.get("receipt") or {}
    summary = dict(group=chunk["group"], segments=_order(targets[i]["segment"] for i in chunk["rows"]),
                   action_id=(result.get("request") or {}).get("action_id"), status=receipt.get("status"),
                   reason=receipt.get("reason"), native_rows=receipt.get("completed_native_steps"),
                   dispatches_used=receipt.get("dispatches_used"),
                   result_observation_id=receipt.get("result_observation_id"))
    tracking = (receipt.get("contact_tracking") or {}).get("arms")
    if tracking:
        summary["contact_tracking"] = {side: value.get("label") for side, value in tracking.items()}
    return summary


def _receipt_stop(result, measured):
    receipt = result.get("receipt") or {}
    if receipt.get("status") in ("unknown", "stopped", "rejected") or receipt.get("reason") == "native_episode_ended":
        return receipt.get("reason") or receipt.get("status")
    if measured is None:
        return "result_observation_unavailable"
    return None


def _stop_reason(chunk, last_of_group, args, result, measured, summary):
    reason = _receipt_stop(result, measured)
    if reason is not None or chunk["group"] != "approach":
        return reason  # the pour and exit chunks run on unless a dispatch stops; a stop is followed by recovery
    receipt = result.get("receipt") or {}
    blocked = (summary.get("contact_tracking") or {}).get(args["arm"]) == "blocked_by_contact_target_not_reached"
    if blocked:
        return "approach_blocked"
    if not last_of_group:
        return None if receipt.get("status") == "completed" else "approach_not_completed"
    found = summary["measured"]
    error = found["spout_error"]
    if error["lateral_m"] > args["spout_tolerance_m"] or abs(error["vertical_m"]) > args["spout_tolerance_m"]:
        return "approach_spout_error_exceeds_spout_tolerance_m"
    limit = math.degrees(args["orientation_tolerance_rad"])
    if (abs(found["measured_tilt_deg"] - found["planned_tilt_deg"]) > limit
            or found["measured_off_axis_deg"] > limit):
        return "approach_tilt_error_exceeds_orientation_tolerance_rad"
    return None


def _run_chunks(context, runtime, spec, args, frame, targets, chunks, log, check):
    """Dispatch ``chunks`` in order, each previewed again from the measured state. Returns (executed, last result,
    stop or None) with stop = dict(stop_reason, stopped_before); chunk summaries are appended to ``log``."""
    executed, last = [], None
    for position, chunk in enumerate(chunks):
        following = chunks[position + 1] if position + 1 < len(chunks) else None
        last_of_group = following is None or following["group"] != chunk["group"]
        if not runtime.latest:
            return executed, last, dict(stop_reason="current_observation_unavailable", stopped_before=chunk["group"])
        stages = _stages(args, [targets[i] for i in chunk["rows"]])
        action = _action(context, runtime, _stage_command(runtime, stages, spec)[0], args,
                         chunk["settle_allowance_rows"], chunk["tolerances"])
        preview = runtime.robot.preview_motion(action)
        if isinstance(preview, dict) and "jaw_symmetry_target_command" in preview:
            # robocoliseum.ik_jaw_symmetry='nearest' flipped targets: 180 degrees about the approach axis turns the
            # held object (and its spout) around, and the compile check solved the unflipped path. Never executed.
            log.append(dict(group=chunk["group"], status="rejected", reason="jaw_symmetry_flip_refused_for_held_object"))
            return executed, last, dict(stop_reason="chunk_preview_jaw_symmetry_flip_refused",
                                        stopped_before=chunk["group"])
        if preview.get("status") != "admissible":
            log.append(dict(group=chunk["group"], status="rejected",
                            reason=preview.get("rejection_reason") or "ik_refused",
                            reachable_tilts=_reachable_tilts(preview) or None))
            return executed, last, dict(stop_reason="chunk_preview_rejected", stopped_before=chunk["group"])
        action["target_command"] = deepcopy(action["command"])
        action["command"] = deepcopy(preview["command"])
        last = context.execute(action)
        summary = _chunk_summary(chunk, targets, last)
        state = _state(runtime, runtime.latest) if runtime.latest else None
        if state is not None:
            summary["measured"] = _measure(frame, state, args["arm"], targets[chunk["rows"][-1]])
        log.append(summary)
        executed.append((chunk, summary))
        reason = check(chunk, last_of_group, args, last, state, summary)
        if reason is not None:
            return executed, last, dict(stop_reason=reason, stopped_before=following["group"] if following else None)
    return executed, last, None


def _measured_pose(plan, runtime, arm):
    state = _state(runtime, runtime.latest)
    pose = state["arms"][arm]["ee_pose"]
    return plan["frame"].measured(pose["position_m"], pose["quaternion_xyzw"])


def _low_or_tilted(args, plan, spout, tilt):
    horizontal = float(np.hypot(*(np.asarray(spout) - args["mouth"])[:2]))
    tilted = abs(tilt) > TILTED_DEG
    low = horizontal < args["retreat_clearance_m"] and float(spout[2]) < plan["carry_z"] - LOW_M
    return tilted, low, horizontal


def _recover(context, runtime, spec, args, plan):
    """Recovery after a stop: from the measured flange pose back upright, up and clear (``stop_recovery``).
    Returns (record, last result or None)."""
    spout, tilt, off = _measured_pose(plan, runtime, args["arm"])
    tilted, low, _ = _low_or_tilted(args, plan, spout, tilt)
    record = dict(measured_start=dict(spout_m=_round(spout), tilt_deg=round(tilt, 2), off_axis_deg=round(off, 2)))
    if not (tilted or low):
        return dict(record, status="not_needed"), None
    rows = pp.recovery_waypoints(spout, tilt, args["mouth"], plan["direction"], plan["carry_z"], args)
    if not rows:
        return dict(record, status="not_needed"), None
    targets = _targets(plan["frame"], rows)
    chunks, failure = compile_plan(context, runtime, spec, args, targets, plan["geometry"]["spout_lever_m"],
                                   [("recovery", pp.RECOVERY_SEGMENTS)])
    if failure is not None:
        return dict(record, status="rejected", refusal=failure), None
    tracked, mouth = plan["tracked_points"], args["mouth"]
    radius, clearance = args["keepout_radius_m"], args["clearance_m"]
    keepout = pp.keepout_report(plan["frame"], rows, tracked, mouth, radius, clearance, start=(spout, tilt),
                                residuals=_residuals(chunks))
    at_stop = pp.keepout_report(plan["frame"], [("stop", spout, tilt)], tracked, mouth, radius, clearance)
    entering = sorted(name for name, value in keepout.items()
                      if value["min_margin_m"] < min(0., at_stop[name]["min_margin_m"]) - RECOVERY_KEEPOUT_SLACK_M)
    record["keepout"] = keepout
    if entering:
        return dict(record, status="rejected", refusal=dict(status="rejected", reason="keepout_violation",
                                                            points=entering)), None
    log = []

    def check(chunk, last_of_group, args, result, measured, summary):
        return _receipt_stop(result, measured)
    _, last, stop = _run_chunks(context, runtime, spec, args, plan["frame"], targets, chunks, log, check)
    arrived = all(entry.get("status") == "completed" for entry in log)
    # 'partial': every recovery chunk was dispatched but a target was not reached within tolerance.
    record.update(status="stopped" if stop is not None else "completed" if arrived else "partial",
                  stop_reason=None if stop is None else stop["stop_reason"], chunks=log,
                  segments=_order(target["segment"] for target in targets))
    return record, last


def make_tool(runtime):
    config = getattr(runtime, 'config', runtime)  # create_registry may pass the Config itself
    rc = config.robocoliseum
    spec = _embodiment(rc)

    def invoke(context, arguments, correlation):
        if not isinstance(arguments, dict):
            raise ValueError("robocoliseum_pour_requires_object")
        profile = getattr(rc, "embodiment_profile", "g2_omnipicker") or "g2_omnipicker"
        if profile not in PROFILES or not callable(getattr(runtime.robot, "compile_motion_from", None)):
            raise ValueError("robocoliseum_pour_unavailable_on_profile:" + str(profile))
        args = parse(rc, spec, arguments)
        if (not context.observation or not runtime.latest
                or arguments.get("observation_id") != context.observation["observation_id"]
                or runtime.latest["observation_id"] != context.observation["observation_id"]):
            raise ValueError("preview_requires_current_observation")
        plan = build(rc, spec, args, _state(runtime, runtime.latest))
        chunks, failure = compile_plan(context, runtime, spec, args, plan["targets"], plan["geometry"]["spout_lever_m"],
                                       _units(args))
        check_keepout(args, plan, chunks)
        report = preview_report(args, plan, chunks, failure)
        if args["mode"] == "preview" or report["status"] != "planned":
            return ToolOutput(report if report["status"] == "planned" else dict(report, status="failed"),
                              kind="plan").response()
        counters = getattr(runtime.robot, "dispatch_counters", None)
        before = counters() if callable(counters) else None
        start_state = _state(runtime, runtime.latest)
        sequence = dict(status="completed", stop_reason=None, stopped_before=None, chunks=[],
                        geometry=plan["geometry"], warnings=list(report["warnings"]))
        executed, last, stop = _run_chunks(context, runtime, spec, args, plan["frame"], plan["targets"], chunks,
                                           sequence["chunks"], _stop_reason)
        if stop is not None:
            sequence.update(status="stopped", **stop)
            episode_ended = ((last or {}).get("receipt") or {}).get("reason") == "native_episode_ended"
            if args["stop_recovery"] == "none":
                sequence["recovery"] = dict(status="disabled")
            elif episode_ended or stop["stop_reason"] in NO_RECOVERY_REASONS or not runtime.latest:
                sequence["recovery"] = dict(status="not_attempted", reason=stop["stop_reason"])
            else:
                sequence["recovery"], recovered = _recover(context, runtime, spec, args, plan)
                last = recovered or last
        ends = {max(i for i, t in enumerate(plan["targets"]) if t["segment"] == name): name
                for name in {t["segment"] for t in plan["targets"]}}
        measured_ends = {chunk["rows"][-1]: summary.get("measured") for chunk, summary in executed}
        executed_rows = {i for chunk, _ in executed for i in chunk["rows"]}
        segments = []
        for item in _segment_summary(plan, chunks):
            end = next(row for row, name in ends.items() if name == item["segment"])
            entry = dict(segment=item["segment"], planned_end_spout_m=item["end_spout_m"],
                         planned_end_tilt_deg=item["end_tilt_deg"],
                         planned_spout_error_bound_m=item["planned_spout_error_bound_m"])
            found = measured_ends.get(end)
            if found is not None:
                entry["measured_end"] = dict(spout_error=found["spout_error"],
                                             measured_tilt_deg=found["measured_tilt_deg"])
            else:
                entry["measured_end"] = None
                entry["not_measured_reason"] = ("segment_ends_inside_a_chunk" if end in executed_rows
                                                else "segment_not_executed")
            segments.append(entry)
        sequence["segments"] = segments
        tilts = [c["measured"]["measured_tilt_deg"] for c in sequence["chunks"] if c.get("measured")]
        sequence["max_tilt"] = dict(commanded_deg=args["tilt_deg"],
                                    measured_max_at_chunk_ends_deg=max(tilts) if tilts else None,
                                    measured="chunk_ends_only")
        recovery_chunks = (sequence.get("recovery") or {}).get("chunks") or []
        all_chunks = sequence["chunks"] + recovery_chunks
        jaw_end = next((c["measured"]["jaw_q_rad"] for c in reversed(all_chunks) if c.get("measured")), None)
        sequence["held_object"] = dict(
            pose_measured=False, reason="no object pose in proprioception; rigid grasp assumed",
            jaw_q_rad_start=round(float(start_state["arms"][args["arm"]]["gripper"]["q_rad"][0]), 4),
            jaw_q_rad_end=jaw_end)
        if runtime.latest:
            spout, tilt, off = _measured_pose(plan, runtime, args["arm"])
            tilted, low, horizontal = _low_or_tilted(args, plan, spout, tilt)
            sequence["end_state"] = dict(measured_spout_m=_round(spout), measured_tilt_deg=round(tilt, 2),
                                         measured_off_axis_deg=round(off, 2),
                                         spout_from_mouth_axis_m=round(horizontal, 4), tilted=tilted,
                                         low_over_receiver=low, measured="rigid_grasp_model")
            if sequence["status"] != "completed" and (tilted or low):
                sequence["warnings"].append(WARNINGS["container_left_tilted_or_over_receiver"])
        else:
            sequence["end_state"] = None
        after = counters() if callable(counters) else None
        sequence["dispatches_used"] = sum(c.get("dispatches_used") or 0 for c in all_chunks)
        if before is not None and after is not None:
            sequence["dispatch_counters"] = dict(dispatches=after["dispatches"] - before["dispatches"],
                                                 keepalive_dispatches=after["keepalive_dispatches"]
                                                 - before["keepalive_dispatches"])
        sequence["compile"] = dict(estimated_dispatches=report["estimated_dispatches"])
        if last is None:
            return ToolOutput(dict(sequence, physics_advanced=False), kind="plan").response()
        result = deepcopy(last)
        # The receipt's status is the primitive's: a sequence that stopped is 'stopped' even when its last dispatch
        # completed (that dispatch's own status stays in last_dispatch_status and in the chunk summaries).
        result["receipt"]["last_dispatch_status"] = result["receipt"].get("status")
        if sequence["status"] != "completed":
            result["receipt"]["status"] = "stopped"
        result["receipt"]["pour_sequence"] = sequence
        result["pour_sequence"] = sequence
        return _response(runtime, result, correlation)

    def effect(arguments):
        return "physical" if isinstance(arguments, dict) and arguments.get("mode") == "direct" else "plan"

    return ToolSpec(definition(rc, spec), invoke, frozenset({"actor", "program", "trusted_legacy"}), effect,
                    api_version="1.0", output_schemas={"plan": {"type": "object"}, "action": {
                        "type": "object", "required": ["receipt"],
                        "properties": {"receipt": {"type": "object", "required": ["status"]}}}})
