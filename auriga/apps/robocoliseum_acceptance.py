"""G2 acceptance without a control model, launched only by the project queue.

Every probe and every terminal hold uses Harness.execute. The native simulator
and evaluator remain owned by the queue's case runner. Sensor consistency is
reported separately from independent calibration accuracy, which the policy
cannot certify by comparing a producer to itself.
The official evaluator may call its own model. Zero control-model calls never
establish zero evaluator calls or justify a score without evaluation evidence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import time
from pathlib import Path

from auriga.core.config import Config
from auriga.core.contracts import new_id, utc_now
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum.backend import RobotBackend
from auriga.robot.backends.robocoliseum.contract import ACTION_TYPE, FRAME, TCP
from auriga.runtime.harness import Harness

MODES = {"joint_eef", "gripper", "body", "camera", "image_quality", "popcorn", "pause", "shutdown"}


def _model_accounting():
    return dict(model_calls=0, model_call_scope="controller_only", control_model_calls=0,
                evaluator_model_calls=None)


def _write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def _state(harness):
    _, data = harness.store.resolve_artifact(harness.latest["robot_state_ref"])
    return json.loads(data)


def _command(state, *, count=1, kind="JOINT_ABS"):
    result = {}
    for side in ("left", "right"):
        arm = state["arms"][side]
        target = arm["q_rad"] if kind == "JOINT_ABS" else arm["ee_pose"]["position_m"]+arm["ee_pose"]["quaternion_xyzw"]
        jaw = arm["gripper"]
        grip = -.785*jaw["command_normalized"] if "command_normalized" in jaw else jaw["q_rad"][0]
        result[side+"_arm"] = dict(kind=kind, base_link=FRAME, values=[deepcopy(target) for _ in range(count)])
        result[side+"_effector"] = [[grip] for _ in range(count)]
    return result


def _perform(harness, command, *, label, timeout_s=300., **motion_options):
    action = dict(schema_version="0.1", **harness.identity, world_kind="observed", type=ACTION_TYPE,
                  action_id=new_id("action"), based_on_observation_id=harness.latest["observation_id"],
                  mode="absolute", frame_id=FRAME, tcp_config_id=TCP, timeout_s=timeout_s,
                  command=command, **motion_options)
    preview = harness.robot.preview_motion(action)
    if preview["status"] != "admissible":
        return dict(label=label, status="failed", reason="preview_rejected", preview=preview)
    action["target_command"] = deepcopy(command)
    action["command"] = deepcopy(preview["command"])
    result = harness.execute(action, correlation={"source": "fixed_native_acceptance"})
    receipt = result["receipt"]
    return dict(label=label, status="passed" if receipt["status"] == "completed" else "failed",
                action_id=result["request"]["action_id"], receipt=receipt)


def _private_records(path):
    if path is None or not Path(path).is_file():
        return []
    records = []
    for line in Path(path).read_text().splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _sensor_check(harness, diagnostics_path=None):
    observation = harness.latest
    cameras = observation["cameras"]
    available = [camera["camera_id"] for camera in cameras if camera.get("depth_available", "depth_ref" in camera)]
    result = dict(status="passed" if len(cameras) == 3 else "failed", camera_count=len(cameras),
                depth_available_cameras=available,
                unavailable={camera["camera_id"]: camera.get("depth_unavailable_reason") for camera in cameras
                             if camera["camera_id"] not in available},
                capture_id=observation.get("capture_id"),
                independent_projection=dict(status="unverified", maximum_error_px=None,
                    reason="independent_renderer_or_calibration_target_evidence_required"))
    if diagnostics_path is None:
        return result
    # This private, model-free acceptance process may read observer diagnostics;
    # none of these readback records enter the experimental actor's context.
    from .robocoliseum.native_diagnostics import projection_check
    raw = harness.robot.bridge.observation()
    records = _private_records(diagnostics_path)
    results = {}
    native_names = {"head": "head", "hand_left": "left_hand", "hand_right": "right_hand"}
    for camera in cameras:
        name = camera["camera_id"]
        formal = raw["images"][name].get("calibration", {})
        snapshot = formal.get("snapshot_id")
        matches = [record for record in records if snapshot is not None
            and (record.get("cameras") or {}).get(native_names[name], {}).get("native_snapshot_id") == snapshot]
        if not matches:
            results[name] = dict(status="unverified", reason="matching_native_renderer_snapshot_missing")
            continue
        reference = matches[-1]
        native_camera = reference["cameras"][native_names[name]]
        _, calibration_data = harness.store.resolve_artifact(camera["calibration_ref"])
        _, pose_data = harness.store.resolve_artifact(camera["pose_sample_ref"])
        delivered = json.loads(calibration_data)["cameras"].get(name, {})
        pose = json.loads(pose_data)["cameras"].get(name, {})
        if delivered.get("available") is not True or "T_world_camera" not in pose:
            results[name] = dict(status="unverified", reason="formal_geometry_unavailable", native_snapshot_id=snapshot)
            continue
        K = delivered["K"]
        published = dict(available=True, model=formal.get("model"), width=camera["width"], height=camera["height"],
            fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2], optical_to_frame=pose["T_world_camera"],
            distortion=deepcopy((delivered.get("distortion") or {}).get("coefficients")))
        check = projection_check(native_camera.get("renderer", {}), published,
                                 reference.get("base_world_fabric"), clock_aligned=native_camera.get("clock_aligned") is True)
        results[name] = dict(check, native_snapshot_id=snapshot,
                             tested_projection="Auriga_stored_actor_calibration_and_pose")
    checked = [value for value in results.values() if value.get("status") == "checked"]
    status = "failed" if any(value.get("passed") is False for value in results.values()) else (
        "passed" if len(checked) == 3 else "unverified")
    result["independent_projection"] = dict(status=status, cameras=results,
        maximum_error_px=max((value["max_error_px"] for value in checked), default=None))
    if status == "failed":
        result["status"] = "failed"
    return result


def _physical_endstops(harness, diagnostics_path):
    raw = harness.robot.bridge.observation()
    snapshots = {blob.get("calibration", {}).get("snapshot_id") for key, blob in raw["images"].items()
                 if key in ("head", "hand_left", "hand_right")}
    for record in reversed(_private_records(diagnostics_path)):
        if not any(camera.get("native_snapshot_id") in snapshots and camera.get("native_snapshot_id") is not None
                   for camera in (record.get("cameras") or {}).values()):
            continue
        joints = (record.get("gripper") or {}).get("joints", {})
        result = {}
        for side, name in (("left", "idx41_gripper_l_outer_joint1"), ("right", "idx81_gripper_r_outer_joint1")):
            limits = joints.get(name, {})
            lo, hi = limits.get("lower_rad"), limits.get("upper_rad")
            if type(lo) not in (int, float) or type(hi) not in (int, float) or not math.isfinite(lo+hi):
                break
            low, high = max(0., lo), min(.785, hi)
            if high <= low:
                break
            result[side] = dict(closed_rad=-low, open_rad=-high, native_joint=name,
                                native_lower_rad=lo, native_upper_rad=hi)
        if len(result) == 2:
            return dict(arms=result, evidence=str(diagnostics_path),
                        basis="physical_drive_limits_intersected_with_documented_signed_command_range")
    return None


def _quaternion_xyzw_matrix(quaternion):
    import numpy as np
    x, y, z, w = (float(value) for value in quaternion)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _tcp_offset_check(harness, diagnostics_path, *, tolerance_m=5e-4, rotation_tolerance_deg=.5):
    """Measure gripper_{l,r}_center_link in arm_*_end_link from private Fabric readback.

    Every record with a TCP readback is one native observation (any arm pose), so
    the offset is checked over all poses this probe visited. ``configured_m`` is
    ``robocoliseum.gripper_center_offset_m`` (flange +z). The formal FK end pose
    of the observation the policy last received is compared with the simulator
    end link in base_link (``flange_vs_formal``) to show which flange the offset
    is measured from; that comparison is reported, not gated.
    """
    import numpy as np
    configured = float(getattr(getattr(harness.robot.config, "robocoliseum", None), "gripper_center_offset_m", .14845))
    records = [record for record in _private_records(diagnostics_path)
               if (record.get("tcp") or {}).get("status") == "available"]
    if not records:
        return dict(status="unverified", reason="tcp_link_readback_missing", configured_m=configured)
    sides = {}
    for side in ("left", "right"):
        vectors = np.asarray([record["tcp"]["offsets"][side]["position_m"] for record in records], dtype=float)
        rotations = [record["tcp"]["offsets"][side]["rotation_deg"] for record in records]
        error = np.abs(vectors - [0., 0., configured]).max(axis=0)
        sides[side] = dict(mean_position_m=vectors.mean(axis=0).tolist(), min_position_m=vectors.min(axis=0).tolist(),
                           max_position_m=vectors.max(axis=0).tolist(), max_rotation_deg=max(rotations),
                           max_abs_error_vs_configured_m=error.tolist(),
                           passed=bool(error.max() <= tolerance_m and max(rotations) <= rotation_tolerance_deg))
    flange = dict(status="unverified", reason="matching_native_snapshot_missing")
    try:
        raw = harness.robot.bridge.observation()
        snapshots = {blob.get("calibration", {}).get("snapshot_id") for blob in raw["images"].values()} - {None}
        matched = [record for record in records if any(camera.get("native_snapshot_id") in snapshots
                                                       for camera in (record.get("cameras") or {}).values())]
        if matched:
            links = matched[-1]["tcp"]["links_world"]
            scale = matched[-1]["tcp"]["meters_per_unit"]
            base = np.linalg.inv(np.asarray(links["base_link"], dtype=float))
            flange = dict(status="checked", native_snapshot_ids=sorted(snapshots))
            for side, link in (("left", "arm_l_end_link"), ("right", "arm_r_end_link")):
                simulated = base @ np.asarray(links[link], dtype=float)
                formal = raw["states"]["end_pose"]["base_link"][side+"_arm"]
                relative = _quaternion_xyzw_matrix(formal["orientation"]).T @ simulated[:3, :3]
                cosine = max(-1., min(1., (float(np.trace(relative)) - 1) / 2))
                flange[side] = dict(position_error_m=float(np.linalg.norm(simulated[:3, 3]*scale - np.asarray(formal["position"], dtype=float))),
                                    rotation_error_deg=math.degrees(math.acos(cosine)))
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        flange = dict(status="unverified", reason="flange_comparison_failed", error_type=type(exc).__name__)
    return dict(status="passed" if all(value["passed"] for value in sides.values()) else "failed",
                configured_m=configured, tolerance_m=tolerance_m, rotation_tolerance_deg=rotation_tolerance_deg,
                observations=len(records), sides=sides, flange_vs_formal=flange,
                basis="fabric_world_pose_gripper_center_link_in_arm_end_link")


def run_validation(harness, spec, *, diagnostics_path=None):
    """Run explicit probes; no task-specific success logic or model is involved."""
    if not isinstance(spec, dict) or spec.get("mode", "joint_eef") not in MODES:
        raise ValueError("invalid_native_validation_mode")
    mode = spec.get("mode", "joint_eef")
    initial = _state(harness)
    report = dict(mode=mode, role="native_interface_validation_without_control_model", **_model_accounting(),
                  task_success=None, started_at=utc_now(), checks={"sensors": _sensor_check(harness, diagnostics_path)}, actions=[])
    original = _command(initial)
    if mode in {"joint_eef", "camera", "image_quality", "popcorn"}:
        delta = spec.get("joint_delta_rad", .03)
        if type(delta) not in (float, int) or not 0 < delta <= .05:
            raise ValueError("joint_delta_rad_must_be_in_0_to_005")
        target = deepcopy(original)
        for side, offset in (("left", 0), ("right", 7)):
            before = initial["arms"][side]["q_rad"][6]
            lo, hi = harness.robot.kinematics.arm_limits[offset+6]
            target[side+"_arm"]["values"][0][6] = before+delta if before+delta <= hi else before-delta
            if not lo <= target[side+"_arm"]["values"][0][6] <= hi:
                raise ValueError("native_joint_probe_has_no_valid_target")
        report["actions"].append(_perform(harness, target, label="joint_outward", joint_tolerance_rad=.02))
        if harness.accepting and not harness.episode_done.is_set():
            report["actions"].append(_perform(harness, original, label="joint_return", joint_tolerance_rad=.02))
        if mode == "joint_eef" and harness.accepting and not harness.episode_done.is_set():
            before_eef = _command(_state(harness), kind="EEF_ABS")
            target_eef = deepcopy(before_eef)
            dz = spec.get("eef_lift_m", .01)
            if type(dz) not in (float, int) or not 0 < dz <= .02:
                raise ValueError("eef_lift_m_must_be_in_0_to_002")
            for side in ("left", "right"):
                target_eef[side+"_arm"]["values"][0][2] += dz
            report["actions"].append(_perform(harness, target_eef, label="eef_lift",
                position_tolerance_m=.01, orientation_tolerance_rad=math.radians(5)))
            if harness.accepting and not harness.episode_done.is_set():
                report["actions"].append(_perform(harness, before_eef, label="eef_return",
                    position_tolerance_m=.01, orientation_tolerance_rad=math.radians(5)))
    elif mode == "gripper":
        references = spec.get("gripper_endstops") or _physical_endstops(harness, diagnostics_path)
        if references is not None:
            if (not isinstance(references, dict) or not isinstance(references.get("evidence"), str)
                    or not references["evidence"].strip()):
                raise ValueError("gripper_endstops_require_frozen_native_evidence")
            arms = references.get("arms", {side: references for side in ("left", "right")})
            targets = [{side: arms.get(side, {}).get(key) for side in ("left", "right")} for key in ("closed_rad", "open_rad")]
            if any(type(value) not in (int, float) or not -.785 <= value <= 0 for row in targets for value in row.values()):
                raise ValueError("invalid_measured_gripper_endstops")
        else:
            targets = [{"left": 0., "right": 0.}, {"left": -.785, "right": -.785}]
        measurements = []
        settle_rows = spec.get('gripper_max_settle_rows', 90)
        if type(settle_rows) is not int or not 0 <= settle_rows <= 226:
            raise ValueError('gripper_max_settle_rows_must_be_between_0_and_226')
        for index, goal in enumerate(targets):
            target = _command(_state(harness), count=30)
            target["left_effector"] = [[goal["left"]]]*30
            target["right_effector"] = [[goal["right"]]]*30
            report["actions"].append(_perform(harness, target, label="gripper_close" if index == 0 else "gripper_open",
                gripper_tolerance_rad=.05, max_settle_rows=settle_rows))
            measurements.append({side: _state(harness)["arms"][side]["gripper"]["q_rad"][0] for side in ("left", "right")})
            if not harness.accepting or harness.episode_done.is_set():
                break
        grip_check = dict(status="unverified", measurements=measurements,
                          reason="physical_endstop_reference_not_supplied")
        if references is not None and len(measurements) == 2:
            errors = {side: [abs(measurements[index][side]-targets[index][side]) for index in range(2)] for side in ("left", "right")}
            travel = {side: abs(measurements[1][side]-measurements[0][side]) for side in ("left", "right")}
            spans = {side: abs(targets[1][side]-targets[0][side]) for side in ("left", "right")}
            grip_check.update(status="passed" if all(spans[side] > .05 and max(errors[side]) <= .05 and travel[side] >= spans[side]-.1 for side in errors) else "failed",
                              reason=None, errors_rad=errors, travel_rad=travel, reference=references)
        report["checks"]["gripper"] = grip_check
        if harness.accepting and not harness.episode_done.is_set():
            restore = _command(_state(harness), count=30)
            for side in ("left", "right"):
                restore[side+"_effector"] = [original[side+"_effector"][0]]*30
            report["actions"].append(_perform(harness, restore, label="gripper_restore",
                gripper_tolerance_rad=.05, max_settle_rows=settle_rows))
    elif mode == "body":
        if "waist" not in initial:
            report["checks"]["body"] = dict(status="unverified", reason="waist_proprioception_unavailable")
        else:
            target = deepcopy(original)
            waist = list(initial["waist"]["q_rad"])
            lo, hi = harness.robot.kinematics.body_limits[4]
            delta = spec.get('waist_delta_rad', .04)
            if type(delta) not in (float,int) or not .02 < delta <= .05:
                raise ValueError('waist_delta_rad_must_exceed_arrival_tolerance_and_not_exceed_005')
            changed = waist[4]+delta if waist[4]+delta <= hi else waist[4]-delta
            if not lo <= changed <= hi:
                raise ValueError("native_waist_probe_has_no_valid_target")
            target["waist"] = dict(kind="JOINT_ABS", values=[waist[:4]+[changed]])
            settle_rows = spec.get('body_max_settle_rows',90)
            if type(settle_rows) is not int or not 0 <= settle_rows <= 255:
                raise ValueError('body_max_settle_rows_must_be_between_0_and_255')
            report["actions"].append(_perform(harness, target, label="waist_outward",max_settle_rows=settle_rows))
            measured = _state(harness).get("waist", {}).get("q_rad")
            error = max(abs(a-b) for a,b in zip(measured,target['waist']['values'][0])) if measured else None
            travel = abs(measured[4]-waist[4]) if measured else None
            report["checks"]["body"] = dict(status="passed" if error is not None and error <= .02
                and travel is not None and travel >= abs(changed-waist[4])-.02 else "failed",
                joint_error_rad=error,measured_travel_rad=travel,requested_delta_rad=changed-waist[4],
                control_limits_rad=harness.robot.kinematics.body_limits)
            if harness.accepting and not harness.episode_done.is_set():
                target["waist"]["values"] = [waist]
                report["actions"].append(_perform(harness, target, label="waist_return",max_settle_rows=settle_rows))
                returned = _state(harness).get('waist',{}).get('q_rad')
                return_error = max(abs(a-b) for a,b in zip(returned,waist)) if returned else None
                report['checks']['body']['return_error_rad'] = return_error
                if return_error is None or return_error > .02:
                    report['checks']['body']['status'] = 'failed'
    if mode == "pause":
        pause_probe_s = spec.get('pause_probe_s', 1.0)
        if type(pause_probe_s) not in (int, float) or not .1 <= pause_probe_s <= 5:
            raise ValueError('pause_probe_s_must_be_between_01_and_5_seconds')
        # Deliberately leave the inference request pending. A near-instant
        # callback cannot distinguish a paused timeline from a slow physics tick.
        time.sleep(pause_probe_s)
        report["checks"]["physics_pause"] = dict(status="unverified", physics_step_delta=None,
            policy_idle_probe_s=pause_probe_s,
            reason="CoRobot_does_not_supply_native_physics_clock_requires_independent_native_trace")
    if diagnostics_path is not None:
        report["checks"]["gripper_center_offset"] = _tcp_offset_check(harness, diagnostics_path)
    report["checks"]["motion"] = dict(status="passed" if all(a["status"] == "passed" for a in report["actions"]) else "failed",
                                       probes=len(report["actions"]))
    report["probe_finished_at"] = utc_now()
    return report


def drain_to_native_terminal(harness):
    """Hold through the same gateway until the official task ends; no model call."""
    rows = 0
    while not harness.episode_done.is_set():
        if not harness.accepting or harness.latest is None:
            raise RuntimeError("native_acceptance_cannot_drain_unknown_action")
        action = harness.robot.compile_action("wait", dict(native_steps=30,
            observation_id=harness.latest["observation_id"]), harness.identity, harness.capabilities)
        result = harness.execute(action, correlation={"source": "fixed_native_acceptance_finish"})
        receipt = result["receipt"]
        if receipt.get("completed_native_steps") is not None:
            rows += receipt["completed_native_steps"]
        if receipt["status"] not in {"completed", "partial"}:
            raise RuntimeError("native_acceptance_finish_"+receipt["status"])
    return dict(status="native_terminal_received", hold_rows=rows, terminal=harness.episode_terminal)


def hold_to_native_terminal(harness, *, idle_timeout_s=1800.):
    """Finish through the backend's finalization hold, the path the gateway takes when
    a benchmark policy stops before the native terminal (no Harness action, no model).

    ``robocoliseum.terminal_hold_need_depth`` decides the hold rows' ``need_depth``;
    the result reports it with ``hold_depth_replies`` (hold replies that still
    carried depth). ``idle_timeout_s`` (s) is the gateway's inactivity bound.
    """
    if not harness.robot.can_hold_until_native_terminal():
        raise RuntimeError("native_acceptance_terminal_hold_unavailable")
    result = harness.robot.hold_until_native_terminal(lambda: False, idle_timeout_s)
    if result.get("native_terminal"):
        harness.episode_done.wait(5)  # the bridge latches terminal before the harness callback runs
    if result.get("status") != "completed":
        raise RuntimeError("native_acceptance_terminal_hold_" + str(result.get("status")))
    return dict(result, terminal=harness.episode_terminal, finish="terminal_hold")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    case = json.loads(args.case_file.read_text())
    spec = case.get("native_validation")
    if not isinstance(spec, dict):
        raise ValueError("native_validation_spec_required")
    config = Config.from_dict(json.loads(args.config.read_text()))
    config = config.with_overrides({"backend": {"environment": "robocoliseum", "robot_model_id": "G2_omnipicker"},
                                   "robocoliseum": {"port": case["policy"]["port"]}})
    finish = spec.get("finish", "wait")
    if finish not in ("wait", "terminal_hold"):
        raise ValueError("native_validation_finish_must_be_wait_or_terminal_hold")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    identity = dict(run_id=root.name, episode_id=new_id("ep"), env_instance_id=new_id("env"), env_generation=1)
    store = Store(root, identity)
    backend = RobotBackend(config=config, run_dir=root/"private/robot")
    harness = Harness(store, backend, config=config, task_plan_required=False)
    backend.on_episode_end = harness._native_progress
    report = dict(**_model_accounting(), status="starting", task_success=None)
    _write(root/"manifest.json", dict(schema_version="0.1", **identity, task=case["task"],
        runtime_protocol="robocoliseum-native-acceptance-v1", native_validation=spec, model=None, **_model_accounting()))
    try:
        store.event("run.started", dict(role="native_validation_without_control_model", **_model_accounting()))
        harness.start()
        diagnostics_path = Path(case["run_dir"])/"private/native-diagnostics.jsonl"
        report = run_validation(harness, spec, diagnostics_path=diagnostics_path)
        _write(root/"acceptance.json", report)
        report["completion"] = (hold_to_native_terminal(harness) if finish == "terminal_hold"
                                else drain_to_native_terminal(harness))
        pause_checks = [record for record in _private_records(diagnostics_path) if record.get("kind") == "inference_pause"]
        known = [record for record in pause_checks if record.get("status") == "checked"]
        report["checks"]["physics_pause"] = dict(status="failed" if any(row["passed"] is False for row in known) else
            "passed" if known and len(known) == len(pause_checks) else "unverified", checked_intervals=len(known),
            total_intervals=len(pause_checks), max_time_delta_s=max((row["simulation_time_delta_s"] for row in known), default=None))
        report["status"] = "failed" if any(c["status"] == "failed" for c in report["checks"].values()) else "checks_completed"
    except Exception as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
    finally:
        report["cleanup"] = backend.close()
        report["finished_at"] = utc_now()
        _write(root/"acceptance.json", report)
        store.event("run.finished", dict(status=report["status"], **_model_accounting()))
        store.close()
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
