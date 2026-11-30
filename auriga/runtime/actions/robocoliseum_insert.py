"""``robot_insert``: multi-chunk insert/hang primitive (``robocoliseum.insert_primitive``, default off).

Registered only when the switch is on (``runtime/tools/builtins.py``), so the tool catalogue is unchanged
otherwise. Geometry and phase rules: ``robot/backends/robocoliseum/insert_primitive.py``. Every phase is an
ordinary robot action through ``ToolContext.execute`` (Harness admission, receipts and dispatch accounting are
the same as for robot_action); the tool only decides, from each phase's measured receipt, whether to send the
next phase. Nothing reads scene, object or evaluator state; the waist is never moved.
"""
from copy import deepcopy

from ...core.contracts import new_id
from ...core.tool_output import ToolOutput
from ...robot.backends.robocoliseum import insert_primitive as ip
from ...robot.backends.robocoliseum.contract import ACTION_TYPE, FRAME, MAX_HORIZON, TCP, options
from ..tools.registry import ToolSpec
from .robocoliseum import _response, _stage_command, _state

TILT_FAMILIES = ("tilt_about_flange_x_deg", "tilt_about_flange_y_deg")
PHASES = ("approach", "insert", "release", "retreat")

INSTRUCTIONS = (
    "Insert/hang primitive (robot_insert): give the entry point where engagement starts, the goal point at the end "
    "of the insertion and one constant flange orientation; mode='preview' compiles and IK-checks all phases without "
    "moving, mode='direct' runs them. It runs up to four phases, each one robot action and one chunk (one dispatch, "
    "plus at most one settle chunk for approach and insert): approach to a standoff point before the entry point, "
    "a straight-line insert to the goal, release (gripper commanded fully open and held), and a straight retreat "
    "with the gripper open. After each phase it reads the measured receipt and stops before the next phase when "
    "the approach did not arrive or was blocked, the reference point did not get min_release_depth_m past the "
    "entry point, or the jaw did not open to 90% of fully open; the result reports each phase's receipt summary, "
    "the achieved depth, the measured jaw opening and the dispatches used. It does not move the waist; when IK "
    "refuses a phase it reports reachable tilted orientations, if any, and moves nothing.")


def _references(rc):
    points = {"flange": 0.0, "gripper_center": float(rc.gripper_center_offset_m)}
    if getattr(rc, "pinch_point", False):
        points["pinch_point"] = float(rc.pinch_point_offset_m)
    return points


def definition(rc):
    vector = lambda n, text: dict(type="array", items={"type": "number"}, minItems=n, maxItems=n,  # noqa: E731
                                  description=text)
    d = ip.DEFAULTS
    references = _references(rc)
    properties = dict(
        mode=dict(type="string", enum=["preview", "direct"], default="preview", description=(
            "preview compiles and IK-checks every phase and moves nothing; direct compiles, then executes the phases.")),
        observation_id=dict(type="string", description="Current formal observation reference."),
        arm=dict(type="string", enum=["left", "right"], description="Arm holding the object; the other arm keeps its "
                 "measured pose and last commanded gripper."),
        quaternion_xyzw=vector(4, "Unit xyzw flange orientation in base_link, held for approach and insert."),
        entry_position_m=vector(3, "base_link position in metres of the reference point where engagement starts (e.g. just "
                                   "outside the hole, or where the handle meets the hook)."),
        goal_position_m=vector(3, "base_link position in metres of the reference point at the end of the insertion; the "
                                  "insertion axis runs from entry to goal (0.005-0.3 m long)."),
        reference=dict(type="string", enum=list(references), default="flange", description=(
            "Point named by entry/goal positions: " + "; ".join(
                f"{name} = flange + [0, 0, {offset:g}] m in flange axes" for name, offset in references.items()) + ".")),
        standoff_m=dict(type="number", minimum=0, maximum=0.2, default=d["standoff_m"], description=(
            f"Approach target distance in metres before the entry point along the insertion axis; default {d['standoff_m']:g}. "
            "The approach is skipped when the reference point is already there.")),
        line_step_m=dict(type="number", minimum=0.002, maximum=0.02, default=d["line_step_m"],
                         description=f"Maximum spacing in metres of straight-line waypoints (insert and retreat; retreat uses at least 0.01); default {d['line_step_m']:g}."),
        min_release_depth_m=dict(type="number", minimum=0, maximum=ip.MAX_INSERT_M, description=(
            "Metres: release only when the measured reference point is at least this far past the entry point along the "
            "axis; default: insertion length minus 0.01 m.")),
        release=dict(type="boolean", default=True, description="false stops after the insert phase (gripper unchanged)."),
        release_hold_rows=dict(type="integer", minimum=1, maximum=200, default=d["release_hold_rows"], description=(
            f"Native control rows (one native step each) the open command is held with the arm still; default {d['release_hold_rows']}.")),
        retreat_m=dict(type="number", minimum=0, maximum=0.3, default=d["retreat_m"], description=(
            f"Straight retreat distance in metres after release with the gripper open; default {d['retreat_m']:g}; 0 skips it.")),
        retreat_direction=vector(3, "Optional base_link retreat direction vector (unitless, normalised before use); default: back along the "
                                    "insertion axis."),
        approach_settle_rows=dict(type="integer", minimum=0, maximum=120, default=d["approach_settle_rows"],
                                  description="Native rows allowed for settling after the approach route if its targets have not arrived (one extra chunk and dispatch if used); 0 disables."),
        insert_settle_rows=dict(type="integer", minimum=0, maximum=120, default=d["insert_settle_rows"],
                                description="Native rows allowed for settling after the insert route if its targets have not arrived (one extra chunk and dispatch if used); 0 disables."),
        timeout_s=dict(type="number", exclusiveMinimum=0, maximum=300, default=d["timeout_s"],
                       description=f"Execution wait per phase in seconds; default {d['timeout_s']:g}."),
    )
    return dict(type="function", name="robot_insert", description=(
        "Approach, straight-line insert, release and retreat as separate chunks with measured checks between them "
        "(robocoliseum insert primitive). Each executed phase is one robot action and costs one dispatch (approach "
        "and insert at most one more each for settling)."),
        inputSchema=dict(type="object", additionalProperties=False, properties=properties,
                         required=["observation_id", "arm", "quaternion_xyzw", "entry_position_m", "goal_position_m"]))


def _parse(rc, arguments):
    references = _references(rc)
    allowed = set(definition(rc)["inputSchema"]["properties"])
    if set(arguments) - allowed:
        raise ValueError("invalid_g2_insert_fields:" + ",".join(sorted(set(arguments) - allowed)))
    if arguments.get("arm") not in ("left", "right"):
        raise ValueError("invalid_g2_insert_arm")
    reference = arguments.get("reference", "flange")
    if reference not in references:
        raise ValueError("invalid_g2_insert_reference")
    args = dict(ip.DEFAULTS, mode=arguments.get("mode", "preview"), arm=arguments["arm"], reference=reference,
                offset=[0., 0., references[reference]],
                quaternion=ip.unit_quaternion(arguments.get("quaternion_xyzw")).tolist(),
                release=arguments.get("release", True), retreat_direction=arguments.get("retreat_direction"))
    if args["mode"] not in ("preview", "direct") or type(args["release"]) is not bool:
        raise ValueError("invalid_g2_insert_mode_or_release")
    bounds = dict(standoff_m=(0, .2), line_step_m=(.002, .02), retreat_m=(0, .3), timeout_s=(1e-9, 300))
    for name, (lo, hi) in bounds.items():
        value = arguments.get(name, args[name])
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError("invalid_g2_insert_" + name)
        args[name] = float(value)
    for name, (lo, hi) in dict(release_hold_rows=(1, 200), approach_settle_rows=(0, 120),
                               insert_settle_rows=(0, 120)).items():
        value = arguments.get(name, args[name])
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError("invalid_g2_insert_" + name)
        args[name] = value
    args["geometry"] = ip.geometry(arguments.get("entry_position_m"), arguments.get("goal_position_m"),
                                   args["standoff_m"])
    depth = arguments.get("min_release_depth_m", max(0., args["geometry"]["length_m"] - .01))
    if type(depth) not in (int, float) or not 0 <= depth <= ip.MAX_INSERT_M:
        raise ValueError("invalid_g2_insert_min_release_depth_m")
    args["min_release_depth_m"] = float(depth)
    if args["retreat_direction"] is not None:
        ip.point(args["retreat_direction"], "retreat_direction")
    return args


def _measured(state, arm, offset):
    pose = state["arms"][arm]["ee_pose"]
    quaternion = list(pose["quaternion_xyzw"])
    return ip.reference_from_flange(pose["position_m"], quaternion, offset), quaternion


def _phase_stages(name, args, state, planned=False):
    """Stage list of one phase; release/retreat use the measured state unless ``planned`` (compile)."""
    arm, q, offset, geo = args["arm"], args["quaternion"], args["offset"], args["geometry"]
    if name == "approach":
        reference, quaternion = _measured(state, arm, offset)
        if not ip.approach_needed(reference, quaternion, geo["standoff"], q):
            return None
        return ip.move_stages(arm, [geo["standoff"]], q, offset)
    if name == "insert":
        return ip.move_stages(arm, ip.line(geo["standoff"], geo["goal"], args["line_step_m"]), q, offset)
    if name == "release":
        if not args["release"]:
            return None
        return [dict(arm=arm, kind="gripper", gripper_rad=ip.GRIPPER_OPEN_RAD, hold_steps=args["release_hold_rows"])]
    if not args["release"] or args["retreat_m"] <= 0:
        return None
    start, quaternion = (geo["goal"], q) if planned else _measured(state, arm, offset)
    vector = ip.retreat_vector(geo["axis"], args["retreat_direction"], args["retreat_m"])
    end = [a + b for a, b in zip(start, vector)]
    return ip.move_stages(arm, ip.line(start, end, max(args["line_step_m"], .01)), quaternion, offset,
                          gripper_rad=ip.GRIPPER_OPEN_RAD)


def _settle(name, args):
    return args.get(name + "_settle_rows", 0) if name in ("approach", "insert") else 0


def _action(context, runtime, command, args, settle):
    return dict(schema_version="0.1", **context.identity, world_kind="observed", type=ACTION_TYPE,
                action_id=new_id("action"), based_on_observation_id=runtime.latest["observation_id"],
                mode="absolute", frame_id=FRAME, tcp_config_id=TCP, timeout_s=args["timeout_s"], command=command,
                **options(dict(max_settle_rows=settle)))


def _rejection(name, result):
    rows = result.get("rows") or []
    failed = next((row for row in rows if not row.get("admissible", True)), None)
    report = dict(phase=name, status="rejected", reason=result.get("rejection_reason") or "ik_refused",
                  failed_row=failed.get("index") if failed else None,
                  failed_row_residuals=failed.get("residuals") if failed else None)
    tilts = [dict(arm=item.get("arm"), reachable=[entry for entry in item.get("reachable", [])
                                                  if entry.get("family") in TILT_FAMILIES])
             for item in result.get("alternatives") or [] if isinstance(item, dict)]
    if tilts:
        report["reachable_tilts"] = tilts
    return report


def compile_phases(context, runtime, args):
    """IK-check approach, insert and the planned retreat (from the goal), each seeded by the previous phase's last
    joint targets. Returns (report, ok)."""
    state = _state(runtime, runtime.latest)
    seed, phases, ok = None, [], True
    for name in PHASES:
        stages = _phase_stages(name, args, state, planned=True)
        if stages is None:
            phases.append(dict(phase=name, status="skipped"))
            continue
        if name == "release":
            phases.append(dict(phase=name, status="planned", native_rows=args["release_hold_rows"], max_chunks=1))
            continue
        action = _action(context, runtime, _stage_command(runtime, stages)[0], args, _settle(name, args))
        result = runtime.robot.compile_motion_from(action, seed)
        if result.get("status") != "admissible":
            phases.append(_rejection(name, result))
            ok = False
            break
        rows = result.get("native_rows")
        if rows + _settle(name, args) > MAX_HORIZON:
            phases.append(dict(phase=name, status="rejected", reason="compiled_and_settle_horizon_exceeds_256"))
            ok = False
            break
        seed = (result.get("joint_targets") or [None])[-1]
        phases.append(dict(phase=name, status="planned", native_rows=rows, waypoint_rows=len(stages),
                           settle_allowance_rows=_settle(name, args), max_chunks=2 if _settle(name, args) else 1))
    planned = [phase for phase in phases if phase["status"] == "planned"]
    settles = sum(1 for phase in planned if phase.get("settle_allowance_rows"))
    report = dict(status="planned" if ok else "rejected", phases=phases,
                  estimated_dispatches=dict(min=len(planned), max=len(planned) + settles) if ok else None,
                  insertion=dict(axis=[round(x, 4) for x in args["geometry"]["axis"]],
                                 length_m=round(args["geometry"]["length_m"], 4),
                                 standoff_m=args["standoff_m"], min_release_depth_m=args["min_release_depth_m"],
                                 reference=args["reference"]),
                  physics_advanced=False)
    return report, ok


def _phase_summary(name, result):
    receipt = result.get("receipt") or {}
    summary = dict(phase=name, action_id=(result.get("request") or {}).get("action_id"), status=receipt.get("status"),
                   reason=receipt.get("reason"), native_rows=receipt.get("completed_native_steps"),
                   dispatches_used=receipt.get("dispatches_used"),
                   result_observation_id=receipt.get("result_observation_id"))
    tracking = (receipt.get("contact_tracking") or {}).get("arms")
    if tracking:
        summary["contact_tracking"] = {side: value.get("label") for side, value in tracking.items()}
    return summary


def _stop_reason(name, args, result, state, report):
    receipt = result.get("receipt") or {}
    if receipt.get("status") in ("unknown", "stopped", "rejected") or receipt.get("reason") == "native_episode_ended":
        return receipt.get("reason") or receipt.get("status")
    if state is None:
        return "result_observation_unavailable"
    blocked = ((receipt.get("contact_tracking") or {}).get("arms") or {}).get(args["arm"], {}).get("label") \
        == "blocked_by_contact_target_not_reached"
    if name == "approach" and (receipt.get("status") != "completed" or blocked):
        return "approach_blocked" if blocked else "approach_not_completed"
    if name == "insert":
        reference, _ = _measured(state, args["arm"], args["offset"])
        report["depth"] = ip.depth_report(reference, args["geometry"]["entry"], args["geometry"]["axis"],
                                          args["geometry"]["length_m"])
        report["depth"]["min_release_depth_m"] = args["min_release_depth_m"]
        if report["depth"]["achieved_depth_m"] < args["min_release_depth_m"]:
            return "insert_depth_short"
    if name == "release":
        report["jaw"] = ip.jaw_report(state["arms"][args["arm"]]["gripper"]["q_rad"][0])
        if not report["jaw"]["fully_open"]:
            return "release_not_fully_open"
    return None


def make_tool(runtime):
    rc = getattr(runtime, 'config', runtime).robocoliseum  # create_registry may pass the Config itself

    def invoke(context, arguments, correlation):
        if not isinstance(arguments, dict):
            raise ValueError("robot_insert_requires_object")
        args = _parse(rc, arguments)
        if (not context.observation or not runtime.latest
                or arguments.get("observation_id") != context.observation["observation_id"]
                or runtime.latest["observation_id"] != context.observation["observation_id"]):
            raise ValueError("preview_requires_current_observation")
        report, ok = compile_phases(context, runtime, args)
        if args["mode"] == "preview" or not ok:
            return ToolOutput(report if ok else dict(report, status="failed"), kind="plan").response()
        counters = getattr(runtime.robot, "dispatch_counters", None)
        before = counters() if callable(counters) else None
        sequence = dict(status="completed", stopped_before=None, stop_reason=None, phases=[])
        last = None
        for index, name in enumerate(PHASES):
            state = _state(runtime, runtime.latest) if runtime.latest else None
            stages = _phase_stages(name, args, state) if state is not None else None
            if state is None:
                sequence.update(status="stopped", stopped_before=name, stop_reason="current_observation_unavailable")
                break
            if stages is None:
                sequence["phases"].append(dict(phase=name, status="skipped"))
                continue
            action = _action(context, runtime, _stage_command(runtime, stages)[0], args, _settle(name, args))
            preview = runtime.robot.preview_motion(action)
            if isinstance(preview, dict) and "jaw_symmetry_target_command" in preview:
                preview = dict(preview)
                action["command"] = preview.pop("jaw_symmetry_target_command")
            if preview.get("status") != "admissible":
                sequence["phases"].append(_rejection(name, preview))
                sequence.update(status="stopped", stopped_before=name, stop_reason="phase_preview_rejected")
                break
            action["target_command"] = deepcopy(action["command"])
            action["command"] = deepcopy(preview["command"])
            last = context.execute(action)
            sequence["phases"].append(_phase_summary(name, last))
            measured = _state(runtime, runtime.latest) if runtime.latest else None
            reason = _stop_reason(name, args, last, measured, sequence)
            if reason is not None:
                following = next((later for later in PHASES[index+1:]
                                  if _phase_stages(later, args, measured or state, planned=True) is not None), None)
                sequence.update(status="stopped", stopped_before=following, stop_reason=reason)
                break
        after = counters() if callable(counters) else None
        sequence["dispatches_used"] = sum(phase.get("dispatches_used") or 0 for phase in sequence["phases"])
        if before is not None and after is not None:
            sequence["dispatch_counters"] = dict(dispatches=after["dispatches"] - before["dispatches"],
                                                 keepalive_dispatches=after["keepalive_dispatches"]
                                                 - before["keepalive_dispatches"])
        sequence["compile"] = dict(estimated_dispatches=report["estimated_dispatches"])
        if last is None:
            return ToolOutput(dict(sequence, physics_advanced=False), kind="plan").response()
        result = deepcopy(last)
        result["receipt"]["insert_sequence"] = sequence
        result["insert_sequence"] = sequence
        return _response(runtime, result, correlation)

    def effect(arguments):
        return "physical" if isinstance(arguments, dict) and arguments.get("mode") == "direct" else "plan"

    return ToolSpec(definition(rc), invoke, frozenset({"actor", "program", "trusted_legacy"}), effect,
                    api_version="1.1", output_schemas={"plan": {"type": "object"}, "action": {
                        "type": "object", "required": ["receipt"],
                        "properties": {"receipt": {"type": "object", "required": ["status"]}}}})
