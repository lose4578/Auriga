"""Gripper stages that close until the measured jaw stops (``robocoliseum.gripper_until_still``).

A ``robot_action`` gripper stage may carry an ``until_still`` object. The stage
is planned as ``max_rows`` identical rows (arm targets unchanged, jaw command
``gripper_rad``). During execution the stage ends after the first confirmed row,
at or after ``min_rows``, in which this arm's measured jaw moved less than
``still_tolerance_rad`` since the previous confirmed row; its remaining rows
are skipped and the next stage starts from the same arm target. The receipt
then reports a typed verdict per stage from measured values only:

* ``holding``: the jaw is still, the command closes it (target more closed than
  the measurement before the stage), and it stopped at least
  ``holding_min_gap_rad`` short of the target (and at most
  ``holding_max_gap_rad`` when set);
* ``empty``: still, closing, and short of the target by less than
  ``holding_min_gap_rad``;
* ``unknown``: still moving at ``max_rows``, an opening command, a gap above
  ``holding_max_gap_rad``, or an interrupted stage.

The verdict is a jaw-position measurement, never contact truth or task success.
Metric aperture is not calibrated on G2 (``aperture_m`` stays null); gaps are
native gripper radians (-0.785 open, 0 closed). Optional, model-chosen effects:
``stop_unless_holding`` stops before later rows when the verdict is not
``holding``; ``hold_checks_if_holding`` holds the stage target until that many
official 30-row task checks have run after a ``holding`` verdict (see
:mod:`.check_wait`).

This module is not in the actor-readable source snapshot. With the switch off
the stage schema, the stage lowering and the backend loop are unchanged.
"""
from copy import deepcopy
import time

from .check_wait import MAX_CHECKS, TASK_CHECK_INTERVAL_ROWS, plan as check_plan, report as check_report, slim as check_slim
from .contract import GRIPPER_MIN_RAD, MAX_HORIZON, row_command
from .protocol import ActionCancelled, BridgeError, EpisodeEnded, ExecutionUnknown

# Defaults follow the PyRUA-Lean G2 grip() measurements (robocoliseum_tools.py:74-84):
# an empty full close settles in about 16 rows; fingers stopped > 0.05 rad apart hold something.
DEFAULTS = dict(max_rows=20, min_rows=2, still_tolerance_rad=.005, holding_min_gap_rad=.05,
                holding_max_gap_rad=None, stop_unless_holding=False, hold_checks_if_holding=0)
VERDICTS = ("holding", "empty", "unknown")


def enabled(rc):
    return bool(getattr(rc, "gripper_until_still", False))


def until_still_schema():
    return dict(type="object", additionalProperties=False, description=(
        "Only for kind=gripper, instead of hold_steps: repeat this jaw target until the measured jaw of this arm stops "
        "moving, then report a typed holding verdict (receipt gripper_until_still: holding / empty / unknown, with the "
        "measured jaw radians and the gap short of the target). Arm targets stay unchanged; unused rows are skipped and "
        "the next stage starts immediately. {} uses every default. The verdict is a jaw-position measurement, not "
        "contact truth: thin or deformable objects can compress below holding_min_gap_rad."), properties=dict(
        max_rows=dict(type="integer", minimum=2, maximum=MAX_HORIZON, default=DEFAULTS["max_rows"], description=(
            "Maximum native control rows for this stage, default 20 (an empty full G2 close was measured to settle "
            "after about 16 rows). All of them count toward the 256-row plan horizon; only executed rows consume "
            "the task budget.")),
        min_rows=dict(type="integer", minimum=1, maximum=MAX_HORIZON, default=DEFAULTS["min_rows"], description=(
            "Rows always executed before stillness may end the stage, default 2; at most max_rows.")),
        still_tolerance_rad=dict(type="number", exclusiveMinimum=0, maximum=-GRIPPER_MIN_RAD,
            default=DEFAULTS["still_tolerance_rad"], description=(
            "Stillness threshold in gripper radians, default 0.005: the stage ends after a confirmed row in which the "
            "measured jaw changed by less than this since the previous confirmed row (the first row compares with the "
            "measurement before the stage).")),
        holding_min_gap_rad=dict(type="number", minimum=0, maximum=-GRIPPER_MIN_RAD,
            default=DEFAULTS["holding_min_gap_rad"], description=(
            "Minimum gap in gripper radians between the commanded target and the still measured jaw (measured more "
            "open than commanded) for the verdict holding, default 0.05; a smaller gap is empty. Lower it for thin "
            "walls, stems or cloth that let the jaw nearly close.")),
        holding_max_gap_rad=dict(type=["number", "null"], minimum=0, maximum=-GRIPPER_MIN_RAD,
            default=None, description=(
            "Optional maximum gap in gripper radians for holding; a still jaw stopped farther from the target is "
            "unknown (for example blocked by a surface). null (default) sets no upper bound.")),
        stop_unless_holding=dict(type="boolean", default=False, description=(
            "When true, a verdict other than holding stops the action before any later row (status partial, reason "
            "gripper_not_holding). Default false: later stages run regardless and you read the verdict.")),
        hold_checks_if_holding=dict(type="integer", minimum=0, maximum=MAX_CHECKS, default=0, description=(
            "After a holding verdict, hold this stage's targets until this many further official task checks have "
            "run (checks run every 30 confirmed rows; one check costs 1-30 rows), 0-8, default 0 (no hold). "
            "Reserves 30 rows per check in the 256-row horizon."))))


def extend_stage_schema(rc, stage):
    """Return the robot_action stage schema, extended only when the switch is on."""
    if not enabled(rc):
        return stage
    stage = deepcopy(stage)
    stage["properties"]["until_still"] = until_still_schema()
    return stage


def _settings(raw):
    if not isinstance(raw, dict) or raw.keys() - DEFAULTS.keys():
        raise ValueError("invalid_g2_until_still")
    value = {**DEFAULTS, **raw}
    for name in ("max_rows", "min_rows", "hold_checks_if_holding"):
        if type(value[name]) is not int:
            raise ValueError("invalid_g2_until_still_" + name)
    if not 2 <= value["max_rows"] <= MAX_HORIZON or not 1 <= value["min_rows"] <= value["max_rows"]:
        raise ValueError("invalid_g2_until_still_rows")
    if not 0 <= value["hold_checks_if_holding"] <= MAX_CHECKS:
        raise ValueError("invalid_g2_until_still_hold_checks_if_holding")
    if type(value["stop_unless_holding"]) is not bool:
        raise ValueError("invalid_g2_until_still_stop_unless_holding")
    for name, lower in (("still_tolerance_rad", None), ("holding_min_gap_rad", 0), ("holding_max_gap_rad", 0)):
        number = value[name]
        if name == "holding_max_gap_rad" and number is None:
            continue
        if (type(number) not in (int, float) or number > -GRIPPER_MIN_RAD
                or (number <= 0 if lower is None else number < lower)):
            raise ValueError("invalid_g2_until_still_" + name)
        value[name] = float(number)
    if value["holding_max_gap_rad"] is not None and value["holding_max_gap_rad"] < value["holding_min_gap_rad"]:
        raise ValueError("invalid_g2_until_still_gap_band")
    return value


def lower_stages(rc, stages):
    """Return (plain stages for _stage_command, segment specs in public rows)."""
    if not enabled(rc) or not isinstance(stages, list) or not any(
            isinstance(stage, dict) and "until_still" in stage for stage in stages):
        return stages, []
    lowered, segments, row = [], [], 0
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict) or "until_still" not in stage:
            lowered.append(stage)
            row += stage.get("hold_steps", 1) if isinstance(stage, dict) else 1
            continue
        if stage.get("kind") != "gripper" or "hold_steps" in stage:
            raise ValueError("g2_until_still_requires_gripper_stage_without_hold_steps")
        settings = _settings(stage["until_still"])
        plain = {key: value for key, value in stage.items() if key != "until_still"}
        plain["hold_steps"] = settings["max_rows"]
        lowered.append(plain)
        segments.append(dict(stage_index=index, arm=stage.get("arm"), commanded_rad=stage.get("gripper_rad"),
                             public_rows=[row, row + settings["max_rows"]], **settings))
        row += settings["max_rows"]
    return lowered, segments


def bind_segments(segments, preview, action):
    """Map public rows to compiled native rows; return the updated preview (unchanged without segments)."""
    if not segments or preview.get("status") not in {"admissible", "planned"}:
        return preview
    counts = [item.get("native_rows", 1) for item in preview.get("rows", [])]
    waypoints = (preview.get("line_path") or {}).get("waypoints_per_row")
    if waypoints:
        # robocoliseum.cartesian_line_path: preview rows are waypoint rows, and
        # waypoints_per_row[i] of them belong to requested row i.
        grouped, first = [], 0
        for number in waypoints:
            grouped.append(sum(counts[first:first + number]))
            first += number
        counts = grouped
    bound = []
    for segment in segments:
        start, end = segment["public_rows"]
        native_start = sum(counts[:start])
        bound.append({**{key: value for key, value in segment.items() if key != "public_rows"},
                      "native_rows": [native_start, native_start + sum(counts[start:end])]})
    reserve = sum(TASK_CHECK_INTERVAL_ROWS * item["hold_checks_if_holding"] for item in bound)
    total = preview["native_rows"] + action.get("max_settle_rows", 0) + reserve
    preview = dict(preview, gripper_until_still=deepcopy(bound), check_hold_reserve_rows=reserve,
                   max_native_rows=preview.get("max_native_rows", preview["native_rows"]) + reserve)
    if total > MAX_HORIZON:
        return dict(preview, status="rejected", command=None,
                    rejection_reason="compiled_settle_and_check_hold_horizon_exceeds_256")
    action["gripper_until_still"] = bound
    return preview


def _verdict(segment, before, measured, still, interrupted=False):
    commanded = segment["commanded_rad"]
    gap = None if measured is None else commanded - measured
    closing = before is not None and commanded > before
    if interrupted:
        verdict, reason = "unknown", "stage_interrupted"
    elif measured is None:
        verdict, reason = "unknown", "jaw_measurement_unavailable"
    elif not still:
        verdict, reason = "unknown", "jaw_still_moving_at_max_rows"
    elif not closing:
        verdict, reason = "unknown", "not_a_closing_command"
    elif segment["holding_max_gap_rad"] is not None and gap > segment["holding_max_gap_rad"]:
        verdict, reason = "unknown", "gap_above_holding_max_gap_rad"
    elif gap >= segment["holding_min_gap_rad"]:
        verdict, reason = "holding", "still_short_of_target_by_at_least_holding_min_gap_rad"
    else:
        verdict, reason = "empty", "still_within_holding_min_gap_rad_of_target"
    return verdict, reason, gap


class _Segment:
    def __init__(self, spec, side_index, before):
        self.spec, self.side_index = spec, side_index
        self.before = self.previous = before
        self.rows, self.change, self.still = 0, None, False

    def update(self, measured):
        self.rows += 1
        self.change = abs(measured - self.previous)
        self.previous = measured
        self.still = self.rows >= self.spec["min_rows"] and self.change < self.spec["still_tolerance_rad"]
        return self.still or self.rows >= self.spec["max_rows"]

    def result(self, measured, interrupted=False):
        verdict, reason, gap = _verdict(self.spec, self.before, measured, self.still, interrupted)
        spec = self.spec
        return dict(stage_index=spec["stage_index"], arm=spec["arm"], commanded_rad=spec["commanded_rad"],
            measured_before_rad=self.before, measured_rad=measured, gap_rad=gap, aperture_m=None,
            last_row_change_rad=self.change, rows_used=self.rows, max_rows=spec["max_rows"], still=self.still,
            verdict=verdict, verdict_reason=reason, effective=dict(
                min_rows=spec["min_rows"], still_tolerance_rad=spec["still_tolerance_rad"],
                holding_min_gap_rad=spec["holding_min_gap_rad"], holding_max_gap_rad=spec["holding_max_gap_rad"],
                stop_unless_holding=spec["stop_unless_holding"],
                hold_checks_if_holding=spec["hold_checks_if_holding"]),
            check_hold=None)


def execute_stages(backend, action, command, target_command, knobs, before, progress_callback, cancel_flag):
    """Backend execution loop with early-ending gripper segments (caller holds operation_lock).

    Row dispatch, deadline, acknowledgement, progress and final residual rules
    are those of ``RobotBackend.execute``; only the row order differs (skipped
    segment remainders, optional check-hold rows before the next stage).
    """
    from .observation import robot_state
    if not enabled(getattr(backend.config, "robocoliseum", None)):
        raise ValueError("g2_gripper_until_still_not_enabled")
    bridge = backend.bridge
    count = len(command["left_arm"]["values"])
    settle = knobs["max_settle_rows"]
    segments = {item["native_rows"][0]: item for item in action["gripper_until_still"]}
    reserve = sum(TASK_CHECK_INTERVAL_ROWS * item["hold_checks_if_holding"] for item in segments.values())
    if count + settle + reserve > MAX_HORIZON:
        return dict(status="rejected", reason="compiled_settle_and_check_hold_horizon_exceeds_256",
                    physics_advanced=False, executed_steps=0, executed_control_steps=0,
                    completed_native_steps=0, effective_tolerances=knobs)
    if any(item["arm"] not in ("left", "right") or not 0 <= item["native_rows"][0] < item["native_rows"][1] <= count
           for item in segments.values()):
        raise ValueError("invalid_g2_gripper_until_still_segments")
    deadline = time.monotonic()+action["timeout_s"]
    receipt = dict(status="completed", reason=None, executed_steps=0, completed_native_steps=0,
        executed_control_steps=0, executed_native_steps=0, physics_steps=None,
        physics_advanced=False, execution_uncertain=False, command_queue_drained=True,
        action_id=action["action_id"], effective_tolerances=knobs,
        step_semantics=dict(executed_steps="CoRobot action rows confirmed by the next sequential request",
            executed_control_steps="confirmed CoRobot action rows, not Isaac physics ticks",
            physics_steps="not supplied by the CoRobot protocol"),
        before_state=robot_state(before, backend._last_grippers), actual_trace=[], dispatched_trace=[],
        planned_trace=dict(command=deepcopy(command), target_command=deepcopy(target_command)),
        settling=dict(scope="final_request_target_only", allowed_native_rows=settle,
            executed_native_rows=0, gripper_tolerance_rad=knobs['gripper_tolerance_rad'],
            joint_tolerance_rad=knobs['joint_tolerance_rad'], maximum_total_native_rows=count+settle),
        stop_confirmed=None, gripper_until_still=[])
    latest = before
    active = None        # _Segment currently executing
    hold = None          # dict(index, plan, rows) while holding for an official check
    index, settled = 0, 0
    if progress_callback:
        progress_callback(dict(phase="started", executed_steps=0))

    def finish_segment(interrupted=False):
        nonlocal active
        measured = latest["states"]["gripper_states"][active.side_index] if latest is not None else None
        result = active.result(measured, interrupted)
        receipt["gripper_until_still"].append(result)
        segment, active = active, None
        return segment, result

    while True:
        if hold is not None:
            if bridge.confirmed_rows >= hold["plan"]["target_native_step"]:
                hold["result"]["check_hold"] = check_report(hold["plan"], bridge.confirmed_rows, hold["rows"])
                index, hold = hold["resume"], None
                continue
            row_index, phase = hold["index"], "check_hold"
        elif index < count:
            row_index, phase = index, "requested_route"
            if active is None and index in segments:
                spec = segments[index]
                active = _Segment(spec, 0 if spec["arm"] == "left" else 1,
                                  latest["states"]["gripper_states"][0 if spec["arm"] == "left" else 1])
        else:
            if settled >= settle or backend._targets_arrived(command, latest, knobs):
                break
            row_index, phase = count - 1, "settling"
        remaining = deadline-time.monotonic()
        if (remaining <= 0 and backend.confirm_loop_head_stop and bridge.request_open_idle()
                and backend.capabilities.get("requires_pause_physics_during_inference")):
            receipt.update(status="stopped", reason="execution_deadline", stop_confirmed=True,
                           stop_confirmation=dict(confirmed=True, scope="native_request_open_no_row_in_flight"))
            break
        if remaining <= 0 or cancel_flag is not None and cancel_flag.is_set():
            receipt.update(status="stopped", reason="execution_deadline" if remaining <= 0 else "cancelled",
                           stop_confirmed=None,
                           stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
            break
        row = row_command(command, row_index)
        try:
            if backend.ack_grace_s:
                latest = bridge.step(row, timeout_s=remaining, cancel_flag=cancel_flag, ack_grace_s=backend.ack_grace_s)
            else:
                latest = bridge.step(row, timeout_s=remaining, cancel_flag=cancel_flag)
        except EpisodeEnded:
            receipt.update(status="partial", reason="native_episode_ended")
            break
        except ActionCancelled as error:
            receipt.update(status="stopped", reason=str(error), stop_confirmed=None,
                           stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
            break
        except (ExecutionUnknown, BridgeError) as error:
            if isinstance(error, ExecutionUnknown):
                backend._last_row = row
            receipt.update(status="unknown", reason=str(error), physics_advanced=None,
                           execution_uncertain=True, command_queue_drained=False, stop_confirmed=None,
                           executed_steps=None, executed_control_steps=None, executed_native_steps=None)
            latest = None
            break
        late = bool(backend.ack_grace_s) and time.monotonic() >= deadline
        backend._last_grippers = [row["left_effector"][0][0], row["right_effector"][0][0]]
        backend._last_row = row
        receipt["completed_native_steps"] += 1
        if phase == "settling":
            settled += 1
            receipt['settling']['executed_native_rows'] += 1
        elif phase == "check_hold":
            hold["rows"] += 1
        receipt["executed_steps"] = receipt["executed_control_steps"] = receipt["executed_native_steps"] = receipt["completed_native_steps"]
        receipt["physics_advanced"] = True
        # Settling rows are numbered count, count+1, ... as in RobotBackend.execute (row=index there).
        trace_row = count + settled - 1 if phase == "settling" else row_index
        receipt["dispatched_trace"].append(dict(row=trace_row, command=row, acknowledged=True, phase=phase))
        receipt["actual_trace"].append(dict(control_row=bridge.confirmed_rows, state=robot_state(latest, backend._last_grippers)))
        errors = backend._joint_residuals(row, latest)
        receipt["joint_residuals"] = errors
        # Advance the row order before judging the row, so route completion is known.
        stop_reason = None
        if phase == "requested_route":
            index += 1
            if active is not None and (active.update(latest["states"]["gripper_states"][active.side_index])
                                       or index >= active.spec["native_rows"][1]):
                segment, result = finish_segment()
                resume = segment.spec["native_rows"][1]
                if result["verdict"] != "holding" and segment.spec["stop_unless_holding"]:
                    stop_reason = "gripper_not_holding"
                elif result["verdict"] == "holding" and segment.spec["hold_checks_if_holding"]:
                    hold = dict(index=row_index, rows=0, resume=resume, result=result,
                                plan=check_plan(bridge.confirmed_rows, segment.spec["hold_checks_if_holding"],
                                               slim=check_slim(backend.config)))
                index = resume if hold is None else index
        route_done = index >= count and hold is None
        if progress_callback:
            try:
                progress_callback(dict(phase="progress", executed_steps=receipt["completed_native_steps"],
                    observation=backend._observation(latest), episode_terminal=deepcopy(bridge.terminal) or
                    dict(native_action_count=bridge.confirmed_rows, native_step_limit=None, ended=False)))
            except Exception as error:
                all_targets = route_done and backend._targets_arrived(command, latest, knobs)
                receipt.update(status="completed" if all_targets else "partial", reason="progress_delivery_failed",
                    delivery_error=dict(error_type=type(error).__name__, action_replay_permitted=False))
                break
        if latest["episode_done"]:
            receipt.update(status="completed" if route_done else "partial", reason="native_episode_ended")
            break
        if stop_reason:
            receipt.update(status="partial", reason=stop_reason)
            break
        if (phase != "check_hold" and any(value > knobs["joint_tolerance_rad"] for value in errors.values())
                and not (settle and route_done)):
            receipt.update(status="partial", reason="joint_tracking_error")
            break
        if late and not (route_done and (settled >= settle or backend._targets_arrived(command, latest, knobs))):
            receipt.update(status="partial", reason="execution_deadline")
            break
    if active is not None:
        finish_segment(interrupted=True)
    if hold is not None:
        hold["result"]["check_hold"] = check_report(hold["plan"], bridge.confirmed_rows, hold["rows"])
    receipt["episode_terminal"] = deepcopy(bridge.terminal)
    if receipt["status"] != "unknown":
        try:
            receipt["terminal_observation"] = backend._observation(latest)
        except Exception as error:
            receipt["terminal_capture_error"] = dict(error_type=type(error).__name__,
                reason="terminal_observation_decode_failed", action_replay_permitted=False)
        if receipt["status"] == "completed":
            receipt["endpoint_residuals"] = backend._endpoint_residuals(target_command, latest)
            if any(value > knobs['joint_tolerance_rad'] for value in
                   backend._joint_residuals(row_command(command, count-1), latest).values()):
                receipt.update(status='partial', reason='joint_tracking_error')
            if target_command["left_arm"]["kind"] == "EEF_ABS" and any(
                value.get("position_error_m") is None or value.get("orientation_error_rad") is None
                or value["position_error_m"] > knobs["position_tolerance_m"]
                or value["orientation_error_rad"] > knobs["orientation_tolerance_rad"]
                for value in (receipt["endpoint_residuals"][side] for side in ("left", "right"))):
                receipt.update(status="partial", reason="eef_tracking_error")
            if not backend._grippers_arrived(target_command, latest, knobs['gripper_tolerance_rad']):
                receipt.update(status="partial", reason="gripper_tracking_error")
    return receipt
