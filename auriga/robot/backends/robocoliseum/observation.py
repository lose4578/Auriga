"""Formal CoRobot sensor bytes to the existing Auriga observation contract."""
from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from .contract import CAMERAS, FRAME, TCP
from .kinematics import ARM_JOINTS, BODY_JOINTS, HEAD_JOINTS


def robot_state(payload, last_grippers=None, spec=None):
    """``spec`` (Season II EmbodimentSpec) supplies arm size, joint names and waist units."""
    if spec is not None:
        return _spec_robot_state(payload, last_grippers, spec)
    states = payload["states"]
    result = dict(arms={}, frame_id=FRAME, tcp_config_id=TCP, sim_step=None,
                  step_domain=None, data_origin="geniesim_corobot", source_kind="measurement",
                  capture_id=payload["capture_id"])
    for i, side in enumerate(("left", "right")):
        pose = states["end_pose"][FRAME][side+"_arm"]
        jaw = dict(q_rad=[states["gripper_states"][i]], position_source_kind="measurement")
        if last_grippers is not None:
            jaw.update(command_normalized=-last_grippers[i]/.785, command_source_kind="last_command")
        result["arms"][side] = dict(q_rad=states["arm_joint_states"][7*i:7*(i+1)],
            joint_names=ARM_JOINTS[side], source_kind="measurement",
            ee_pose=dict(position_m=pose["position"], quaternion_xyzw=pose["orientation"],
                         frame_id=FRAME, tcp_config_id=TCP, source_kind="forward_kinematics"), gripper=jaw)
    for name, field, names in (("waist", "waist_joint_states", BODY_JOINTS), ("head", "head_joint_states", HEAD_JOINTS)):
        if field in states:
            result[name] = dict(q_rad=states[field], source_kind="measurement", joint_names=names)
    if "chassis_states" in states:
        result["chassis"] = dict(pose_xyyaw=states["chassis_states"], source_kind="command_reference",
            reference_frame="native_chunk_start", measured_odometry_available=False)
    return result


def _spec_robot_state(payload, last_grippers, spec):
    states = payload["states"]
    dof = spec.arm_dof
    result = dict(arms={}, frame_id=FRAME, tcp_config_id=TCP, sim_step=None,
                  step_domain=None, data_origin="geniesim_corobot", source_kind="measurement",
                  capture_id=payload["capture_id"])
    for i, side in enumerate(("left", "right")):
        pose = states["end_pose"][FRAME][side+"_arm"]
        jaw = dict(q_rad=[states["gripper_states"][i]], position_source_kind="measurement")
        if last_grippers is not None:
            jaw.update(command_normalized=-last_grippers[i]/.785, command_source_kind="last_command")
        result["arms"][side] = dict(q_rad=states["arm_joint_states"][dof*i:dof*(i+1)],
            joint_names=list(spec.arm_joints[side]), source_kind="measurement",
            ee_pose=dict(position_m=pose["position"], quaternion_xyzw=pose["orientation"],
                         frame_id=FRAME, tcp_config_id=TCP, source_kind="forward_kinematics"), gripper=jaw)
    for name, field, names, units in (("waist", "waist_joint_states", spec.waist_joints, spec.waist_units),
                                      ("head", "head_joint_states", spec.head_joints, ("rad",)*len(spec.head_joints))):
        if field in states:
            result[name] = dict(q_rad=states[field], source_kind="measurement", joint_names=list(names))
            if any(unit != "rad" for unit in units):
                # q_rad keeps its key; prismatic entries are metres.
                result[name]["units"] = list(units)
    if "chassis_states" in states:
        result["chassis"] = dict(pose_xyyaw=states["chassis_states"], source_kind="command_reference",
            reference_frame="native_chunk_start", measured_odometry_available=False)
    return result


def _deterministic_npz(archive):
    """True when every member of an ``np.savez_compressed`` archive carries the fixed
    zip default time (1980-01-01 00:00:00), i.e. the archive bytes depend only on the
    arrays; only such archives are reused (``depth_cache``)."""
    with zipfile.ZipFile(BytesIO(archive)) as source:
        return all(member.date_time == (1980, 1, 1, 0, 0, 0) for member in source.infolist())


def convert(payload, directory, *, profile, model, last_grippers=None, sequence=0, depth_cache=None, spec=None):
    """``depth_cache`` (storage.reuse_depth_conversion, default None): a dict
    camera -> (native depth bytes, scale, archive bytes) of the previous
    conversion; identical native bytes and scale reuse the archive bytes instead
    of recompressing. ``np.savez_compressed`` writes every member with the fixed
    zip default time, so the reused bytes equal those of a fresh conversion;
    an archive with any other member time is never cached."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    calibrated = profile != "rgb_proprio_v1"
    wants_depth = profile == "rgbd_proprio_calibrated_v1"
    calibration_record = dict(reference_frame_id=FRAME, cameras={})
    sample_record = dict(reference_frame_id=FRAME, sim_step=None, step_domain=None,
                         capture_id=payload["capture_id"], cameras={})
    result = dict(observation_profile=profile, data_origin="geniesim_corobot", world_kind="observed",
                  sim_step=None, step_domain=None, sim_time_s=None, cameras=[],
                  instruction=payload["prompt"],
                  robot_state=robot_state(payload, last_grippers) if spec is None else robot_state(payload, last_grippers, spec),
                  capture_id=payload["capture_id"])
    for name in (CAMERAS if spec is None else spec.cameras):
        blob = payload["images"][name]
        data = blob.get("image_data")
        if not isinstance(data, bytes):
            raise ValueError("g2_rgb_bytes_required")
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if image.format != "JPEG" or (width, height) != (blob.get("width"), blob.get("height")):
                raise ValueError("g2_rgb_encoding_or_dimensions_mismatch")
            image.load()
        if not 0 < width <= 4096 or not 0 < height <= 4096:
            raise ValueError("g2_rgb_dimensions_out_of_range")
        rgb_path = directory / (name + ".jpg")
        rgb_path.write_bytes(data)
        frame = f"g2-{name}-{sequence}"
        camera = dict(camera_id=name, frame_id=frame, rgb_path=str(rgb_path), width=width, height=height,
                      capture_id=payload["capture_id"],
                      capture_alignment="formal_request_bundle_physics_timestamp_unavailable",
                      image_encoding=dict(format="jpeg", quality=None, sha256=hashlib.sha256(data).hexdigest()))
        cal = blob.get("calibration") or {}
        available = calibrated and cal.get("available") is True
        reason = str(cal.get("reason") or "formal_calibration_unavailable")
        rgb_snapshot, calibration_snapshot = blob.get("snapshot_id"), cal.get("snapshot_id")
        if available and (rgb_snapshot is None or rgb_snapshot != calibration_snapshot or cal.get("rgb_depth_aligned") is False):
            available, reason = False, "formal_rgb_calibration_snapshot_mismatch"
        if available:
            try:
                fx, fy, cx, cy = (float(cal[k]) for k in ("fx", "fy", "cx", "cy"))
                pose = np.asarray(cal["optical_to_frame"], dtype=float)
                distortion = cal.get("distortion", [])
                if (not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0 or pose.shape != (4, 4)
                        or cal.get("frame", FRAME) != FRAME or cal.get("units", "m") != "m"
                        or cal.get("model", "pinhole") not in ("pinhole", "opencv_pinhole")
                        or not isinstance(distortion, list) or len(distortion) not in (0, 4, 5, 8, 12, 14)
                        or not np.isfinite(distortion).all()
                        or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])
                        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
                        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)):
                    raise ValueError("invalid_calibration")
            except (KeyError, TypeError, ValueError):
                available, reason = False, "formal_calibration_invalid"
        if calibrated:
            camera["calibration_available"] = bool(available)
            if available:
                calibration_record["cameras"][name] = dict(available=True, K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                    image_size=[width, height], distortion=dict(model="opencv", coefficients=list(distortion)), optical_axes="right_down_forward")
                sample_record["cameras"][name] = dict(frame_id=frame, T_world_camera=pose.tolist(),
                    source_kind="formal_sensor_calibration", capture_id=payload["capture_id"])
                camera["capture_alignment"] = "matching_formal_rgb_depth_calibration_snapshot"
            else:
                calibration_record["cameras"][name] = dict(available=False, unavailable_reason=reason)
                camera["calibration_unavailable_reason"] = reason
        if wants_depth:
            depth = payload["images"].get(name + "_depth")
            error = reason if not available else None
            if error is None:
                if not isinstance(depth, dict) or depth.get("encoding") != "RAW_UINT16":
                    error = "formal_metric_depth_unavailable"
                elif depth.get("snapshot_id") != rgb_snapshot:
                    error = "formal_rgb_depth_snapshot_mismatch"
                elif (depth.get("width"), depth.get("height")) != (width, height):
                    error = "formal_rgb_depth_dimensions_mismatch"
            if error is None:
                raw = depth.get("image_data")
                scale = cal.get("depth_scale_m")
                if (not isinstance(raw, bytes) or len(raw) != width*height*2
                        or type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0):
                    error = "formal_depth_bytes_or_scale_invalid"
            if error is not None:
                camera.update(depth_available=False, depth_unavailable_reason=error)
            elif depth_cache is not None:
                depth_path = directory / (name + ".npz")
                cached = depth_cache.get(name)
                if cached is not None and cached[1] == scale and cached[0] == raw:
                    depth_path.write_bytes(cached[2])
                else:
                    values = np.frombuffer(raw, dtype="<u2").reshape(height, width).astype(np.float32)*scale
                    buffer = BytesIO()
                    np.savez_compressed(buffer, depth=values, valid=np.isfinite(values) & (values > 0))
                    depth_path.write_bytes(buffer.getvalue())
                    if _deterministic_npz(buffer.getvalue()):
                        depth_cache[name] = (raw, scale, buffer.getvalue())
                    else:
                        depth_cache.pop(name, None)
                camera.update(depth_available=True, depth_path=str(depth_path), depth_shape=[height, width],
                              depth_kind="z", depth_unit="m", depth_clip_m=[0., float(65535*scale)])
            else:
                values = np.frombuffer(raw, dtype="<u2").reshape(height, width).astype(np.float32)*scale
                valid = np.isfinite(values) & (values > 0)
                depth_path = directory / (name + ".npz")
                np.savez_compressed(depth_path, depth=values, valid=valid)
                camera.update(depth_available=True, depth_path=str(depth_path), depth_shape=[height, width],
                              depth_kind="z", depth_unit="m", depth_clip_m=[0., float(65535*scale)])
        result["cameras"].append(camera)
    if calibrated:
        result.update(camera_calibration=calibration_record, camera_pose_sample=sample_record, robot_model=deepcopy(model))
    return result
