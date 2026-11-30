"""Private passive sensor checks; imported only for explicit native validation.

Read renderer matrices and articulation limits on the existing observation-owner
thread. Never step, attach a new render product, inspect task objects, or augment
the policy payload. Missing independent evidence is unavailable, never a pass.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading

_WRITE_LOCK = threading.Lock()


def _append_record(target, record):
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _WRITE_LOCK, target.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False)+"\n")


def _serial(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)) and len(value) <= 64:
        return [_serial(item) for item in value]
    if hasattr(value, "__len__") and hasattr(value, "__getitem__") and len(value) <= 64:
        return [_serial(value[index]) for index in range(len(value))]
    raise ValueError("unsupported_or_oversized_diagnostic_value")


def _opencv_projection(point, lens, width, height):
    """Project an optical-axis ray with independently read active lens settings.

Isaac Sim 5.1's OmniLensDistortionOpenCvPinholeAPI specifies the OpenCV
rational radial, tangential and thin-prism model (12 coefficients). This
reference calculation intentionally doesn't use the published calibration K.
"""
    import numpy as np
    coefficients = np.asarray(lens["coefficients"], dtype=float)
    size = np.asarray(lens["image_size"], dtype=float)
    if coefficients.shape != (12,) or size.shape != (2,) or np.any(size <= 0):
        raise ValueError("invalid_active_opencv_lens_parameters")
    if not np.isfinite(coefficients).all() or not np.isfinite(size).all():
        raise ValueError("invalid_active_opencv_lens_parameters")
    x, y = point[0]/point[2], point[1]/point[2]
    r2 = x*x+y*y
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = coefficients
    denominator = 1+k4*r2+k5*r2*r2+k6*r2*r2*r2
    if abs(denominator) < 1e-12:
        raise ValueError("active_opencv_radial_denominator_zero")
    radial = (1+k1*r2+k2*r2*r2+k3*r2*r2*r2)/denominator
    xd = x*radial+2*p1*x*y+p2*(r2+2*x*x)+s1*r2+s2*r2*r2
    yd = y*radial+p1*(r2+2*y*y)+2*p2*x*y+s3*r2+s4*r2*r2
    return np.asarray([(lens["fx"]*xd+lens["cx"])*width/size[0],
                       (lens["fy"]*yd+lens["cy"])*height/size[1]])


def read_active_lens(api, camera_id, *, stage=None):
    """Read the actual render camera's active schema, never the formal payload.

This follows Isaac Camera.get_opencv_pinhole_properties()'s published mapping,
including its image-size and all twelve coefficients. camera_params' legacy
cameraOpenCVFx/Fy can be zero while this active lens API is enabled.
"""
    try:
        if stage is None:
            from isaacsim.core.utils.stage import get_current_stage
            stage = get_current_stage()
        path = api.robot_interface.parameters[camera_id]["path"]
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError("render_camera_prim_unavailable")
        def attribute(name):
            return prim.GetAttribute(name).Get()
        model = attribute("omni:lensdistortion:model")
        if model in (None, "", "pinhole"):
            return {"status": "available", "model": "pinhole", "source": "active_render_camera_schema"}
        api_name = "OmniLensDistortionOpenCvPinholeAPI"
        if model != "opencvPinhole" or api_name not in prim.GetAppliedSchemas():
            raise ValueError("active_opencv_pinhole_api_not_available")
        prefix = "omni:lensdistortion:opencvPinhole:"
        size = list(attribute(prefix+"imageSize"))
        coefficients = [float(attribute(prefix+name)) for name in
                        ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")]
        intrinsics = {name: float(attribute(prefix+name)) for name in ("fx", "fy", "cx", "cy")}
        if (len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)
                or min(intrinsics["fx"], intrinsics["fy"]) <= 0
                or not all(math.isfinite(value) for value in [*intrinsics.values(), *coefficients])):
            raise ValueError("active_opencv_parameters_invalid")
        return {"status": "available", "model": "opencv_pinhole", "source": "active_render_camera_schema",
                "applied_api": api_name, "image_size": size, **intrinsics, "coefficients": coefficients}
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        return {"status": "unavailable", "reason": "independent_active_lens_readback_unavailable",
                "error_type": type(exc).__name__}


def projection_check(renderer: dict, calibration: dict, base_world: list, *, clock_aligned: bool) -> dict:
    """Compare independently projected base-frame points, in source image pixels.

    Renderer matrices are raw USD row-vector matrices. ``base_world`` is a
    separately read Fabric column-vector transform in scene units. The public
    optical-to-base transform uses metres and column vectors. OpenCV renderer
    distortion parameters are not assumed to exist or copied from public K.
    """
    import cv2
    import numpy as np
    unavailable = {"status": "unavailable", "passed": None, "max_error_px": None}
    if not clock_aligned:
        return {**unavailable, "reason": "renderer_reference_clock_not_bound_to_observation"}
    if calibration.get("available") is not True:
        return {**unavailable, "reason": "formal_calibration_unavailable"}
    model = calibration.get("model")
    lens = renderer.get("activeLens") or {}
    if model == "opencv_pinhole":
        if lens.get("status") != "available" or lens.get("model") != model:
            return {**unavailable, "reason": "independent_active_opencv_lens_unavailable", "model": model}
        if calibration.get("distortion") is None:
            return {**unavailable, "reason": "formal_opencv_distortion_unavailable", "model": model}
    elif model != "pinhole" or renderer.get("cameraModel") != "pinhole":
        return {**unavailable, "reason": "independent_renderer_lens_projection_not_supported",
                "model": calibration.get("model")}
    try:
        projection = np.asarray(renderer["cameraProjection"], dtype=float).reshape(4, 4)
        view = np.asarray(renderer["cameraViewTransform"], dtype=float).reshape(4, 4)
        base = np.asarray(base_world, dtype=float).reshape(4, 4)
        public = np.asarray(calibration["optical_to_frame"], dtype=float).reshape(4, 4)
        width, height = map(int, renderer["renderProductResolution"])
        scale = float(renderer["metersPerSceneUnit"])
        if (scale <= 0 or not math.isfinite(scale) or width != calibration["width"]
                or height != calibration["height"] or not np.isfinite([projection, view, base, public]).all()):
            raise ValueError("renderer_projection_dimensions_or_units")
        world_to_base = np.linalg.inv(base)
        base_to_optical = np.linalg.inv(public)
        camera_to_world = np.linalg.inv(view)
        K = np.asarray([[calibration["fx"], 0., calibration["cx"]],
                        [0., calibration["fy"], calibration["cy"]], [0., 0., 1.]])
        distortion = np.asarray(calibration.get("distortion") or [], dtype=float)
        if (not np.isfinite(K).all() or not np.isfinite(distortion).all()
                or distortion.size not in (0, 4, 5, 8, 12, 14)):
            raise ValueError("invalid_formal_projection_parameters")
        if model == "opencv_pinhole":
            size = lens["image_size"]
            lens_fx, lens_fy = lens["fx"]*width/size[0], lens["fy"]*height/size[1]
            lens_cx, lens_cy = lens["cx"]*width/size[0], lens["cy"]*height/size[1]
            rays = [((u*width-lens_cx)/lens_fx, -(v*height-lens_cy)/lens_fy)
                    for u in (.1, .5, .9) for v in (.1, .5, .9)]
        else:
            rays = [(0, 0), (-.2, -.15), (-.2, .15), (.2, -.15), (.2, .15)]
        comparisons = []
        for z in (.5, 1.0, 2.0):
            for x, y in rays:
                point_camera = np.asarray([x * z, y * z, -z, 1.0])
                if model == "opencv_pinhole":
                    pixel_renderer = _opencv_projection([x*z, -y*z, z], lens, width, height)
                else:
                    clip = point_camera @ projection
                    if abs(clip[3]) < 1e-12:
                        raise ValueError("renderer_projection_w_zero")
                    pixel_renderer = np.asarray([(1 + clip[0] / clip[3]) * width / 2,
                                                 (1 - clip[1] / clip[3]) * height / 2])
                world = point_camera @ camera_to_world
                point_base = world_to_base @ world
                point_base[:3] *= scale
                point_optical = base_to_optical @ point_base
                if point_optical[2] <= 0:
                    raise ValueError("formal_projection_behind_camera")
                pixel_public = cv2.projectPoints(point_optical[:3].reshape(1, 3), np.zeros(3), np.zeros(3), K,
                                                distortion if distortion.size else None)[0].reshape(2)
                if not np.isfinite(pixel_renderer).all() or not np.isfinite(pixel_public).all():
                    raise ValueError("nonfinite_independent_projection")
                error = float(np.linalg.norm(pixel_renderer - pixel_public))
                comparisons.append({"renderer_px": pixel_renderer.tolist(), "formal_px": pixel_public.tolist(),
                                    "error_px": error})
        maximum = max(row["error_px"] for row in comparisons)
        return {"status": "checked", "passed": maximum <= 2.0, "max_error_px": maximum,
                "threshold_px": 2.0, "points": comparisons,
                "basis": ("active_renderer_opencv_lens_and_view_vs_formal_intrinsics_distortion_and_transform"
                          if model == "opencv_pinhole" else "raw_renderer_homogeneous_projection_vs_formal_intrinsics_and_transform")}
    except (KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as exc:
        return {**unavailable, "reason": "independent_projection_failed", "error_type": type(exc).__name__}


def _fabric_base_transform(api):
    return _fabric_link_transform(api, "base_link")


def _fabric_link_transform(api, link):
    """World transform (4x4, column vectors, stage units) of ``<robot>/<link>`` from Fabric."""
    import numpy as np
    from isaacsim.core.utils.xforms import get_world_pose
    position, quaternion = get_world_pose(api.robot_prim_path + "/" + link, fabric=True)
    w, x, y, z = map(float, quaternion)
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    if norm <= 0:
        raise ValueError("invalid_fabric_quaternion")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = np.asarray(position, dtype=float)
    return matrix.tolist()


TCP_LINKS = ("base_link", "arm_l_end_link", "arm_r_end_link", "gripper_l_center_link", "gripper_r_center_link")


def _stage_meters_per_unit():
    from pxr import UsdGeom
    from isaacsim.core.utils.stage import get_current_stage
    return float(UsdGeom.GetStageMetersPerUnit(get_current_stage()))


def read_tcp_links(api, *, link_reader=_fabric_link_transform, unit_reader=_stage_meters_per_unit) -> dict:
    """Simulator world poses of the flange (``arm_*_end_link``) and gripper-centre links.

    Read-only Fabric readback on the observation-owner thread; it never steps or
    edits the stage. ``offsets`` gives each gripper centre in its end-link frame
    in metres (``position_m``) plus the relative rotation angle (``rotation_deg``),
    which a pure flange +z offset leaves at 0.
    """
    import numpy as np
    try:
        scale = float(unit_reader())
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("invalid_stage_meters_per_unit")
        links = {name: link_reader(api, name) for name in TCP_LINKS}
        offsets = {}
        for side, end, centre in (("left", "arm_l_end_link", "gripper_l_center_link"),
                                  ("right", "arm_r_end_link", "gripper_r_center_link")):
            relative = np.linalg.inv(np.asarray(links[end], dtype=float)) @ np.asarray(links[centre], dtype=float)
            if not np.isfinite(relative).all():
                raise ValueError("nonfinite_link_transform")
            cosine = max(-1., min(1., (float(np.trace(relative[:3, :3])) - 1) / 2))
            offsets[side] = {"position_m": (relative[:3, 3] * scale).tolist(),
                             "rotation_deg": math.degrees(math.acos(cosine))}
        return {"status": "available", "source": "fabric_world_pose", "meters_per_unit": scale,
                "links_world": links, "offsets": offsets}
    except Exception as exc:
        return {"status": "unavailable", "reason": "tcp_link_readback_unavailable", "error_type": type(exc).__name__}


def read_gripper_limits(api) -> dict:
    """Physical articulation readback, not URDF/command limits or a guessed aperture."""
    try:
        owner = getattr(api, "_get_articulation", None)
        articulation = owner() if callable(owner) else api.robot_interface._articulation
        names = list(articulation.dof_names)
        properties = articulation.dof_properties
        positions = _serial(articulation.get_joint_positions())
        joints = {}
        for index, name in enumerate(names):
            if "gripper" not in name:
                continue
            lower, upper = float(properties["lower"][index]), float(properties["upper"][index])
            if not all(math.isfinite(value) for value in (lower, upper)) or lower > upper:
                raise ValueError("invalid_physical_joint_limits")
            joints[name] = {"lower_rad": lower, "upper_rad": upper, "position_rad": positions[index]}
        if not joints:
            raise ValueError("no_physical_gripper_joints")
        return {"status": "available", "source": "native_articulation.dof_properties", "joints": joints,
                "aperture_m": None, "aperture_reason": "joint_limits_are_not_jaw_pad_calibration"}
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        return {"status": "unavailable", "reason": "physical_gripper_limits_unavailable", "error_type": type(exc).__name__}


def record_bundle(api, bundle: dict, image_dirs: dict, target: Path, *, base_reader=_fabric_base_transform,
                  tcp_reader=read_tcp_links) -> None:
    interface = api.robot_interface
    record = {"version": 1, "recorded_at": datetime.now(timezone.utc).isoformat(),
              "simulation_time": bundle.get("simulation_time"), "cameras": {},
              "gripper": read_gripper_limits(api), "tcp": tcp_reader(api), "policy_payload_modified": False}
    try:
        base_world = base_reader(api)
        record["base_world_fabric"] = base_world
    except Exception as exc:
        base_world = None
        record["base_world_error"] = type(exc).__name__
    for public, camera_id in image_dirs.items():
        calibration = (bundle.get("calibration") or {}).get(public, {})
        sample = (bundle.get("camera_samples") or {}).get(public)
        camera = {"snapshot_id": calibration.get("snapshot_id"), "native_snapshot_id": calibration.get("snapshot_id"), "native_sample": sample,
                  "formal_calibration": calibration}
        try:
            raw = interface.camera_param_annotators[camera_id].get_data()
            allowed = ("cameraModel", "cameraProjection", "cameraViewTransform", "renderProductResolution",
                       "cameraAperture", "cameraApertureOffset", "cameraFocalLength", "cameraNearFar",
                       "metersPerSceneUnit", "cameraOpenCVFx", "cameraOpenCVFy", "isPinholeOpenCV")
            camera["renderer"] = {key: _serial(raw[key]) for key in allowed if key in raw}
            camera["renderer"]["activeLens"] = read_active_lens(api, camera_id)
            reference = interface.reference_time_annotators[camera_id].get_data()
            aligned = (isinstance(sample, dict) and sample.get("reference_time_denominator", 0) > 0
                and sample.get("reference_time_numerator") == reference.get("referenceTimeNumerator")
                and sample.get("reference_time_denominator") == reference.get("referenceTimeDenominator"))
            camera["clock_aligned"] = aligned
            image = (bundle.get("images") or {}).get(public)
            if image is not None:
                camera["image_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            camera["projection_check"] = (projection_check(camera["renderer"], calibration, base_world,
                                           clock_aligned=aligned) if base_world is not None else
                                          {"status": "unavailable", "passed": None, "reason": "independent_base_pose_unavailable"})
        except Exception as exc:
            camera["projection_check"] = {"status": "unavailable", "passed": None,
                                          "reason": "renderer_readback_failed", "error_type": type(exc).__name__}
        record["cameras"][public] = camera
    _append_record(target, record)


def install_api_diagnostics(module, target: Path) -> None:
    original = module.APICore._get_obs_bundle

    def observed(api, image_dirs, depth_dirs, link_names, want_joint_state):
        bundle = original(api, image_dirs, depth_dirs, link_names, want_joint_state)
        if image_dirs and want_joint_state:
            try:
                record_bundle(api, bundle, image_dirs, target)
            except Exception as exc:
                try:
                    _append_record(target, {"status": "unavailable", "reason": "diagnostic_capture_failed",
                                            "error_type": type(exc).__name__})
                except Exception:
                    pass
        return bundle

    module.APICore._get_obs_bundle = observed
    install_pause_diagnostics(module, target)


def install_pause_diagnostics(module, target):
    """Observe existing pause/resume calls; never schedule or step the world."""
    cls = module.APICore
    if not hasattr(cls, "pause_physics") or not hasattr(cls, "resume_physics"):
        return
    original_pause, original_resume = cls.pause_physics, cls.resume_physics

    def sample(api):
        try:
            value = float(api.ui_builder.my_world.current_time)
            paused = api.physics_paused
            return dict(time_s=value if math.isfinite(value) else None,
                        paused=paused if type(paused) is bool else None,
                        recorded_at=datetime.now(timezone.utc).isoformat())
        except Exception:
            return dict(time_s=None, paused=None, recorded_at=datetime.now(timezone.utc).isoformat())

    def pause(api, *args, **kwargs):
        requested = sample(api)
        result = original_pause(api, *args, **kwargs)
        if getattr(api, "_auriga_validation_pause_start", None) is None:
            confirmed = sample(api)
            acknowledgement = None
            if (isinstance(result, dict) and result.get("clock") == "paused"
                    and result.get("confirmation") == "main_loop_timeline_commit"
                    and type(result.get("simulation_time_s")) in (int, float)
                    and math.isfinite(result["simulation_time_s"])):
                acknowledgement = dict(result)
                # Anchor the check to the owner acknowledgement itself. Taking a
                # later sample must never hide drift that occurred after ack.
                confirmed["sample_after_ack_time_s"] = confirmed["time_s"]
                confirmed["time_s"] = result["simulation_time_s"]
            api._auriga_validation_pause_start = confirmed
            api._auriga_validation_pause_request = requested
            api._auriga_validation_pause_ack = acknowledgement
        return result

    def resume(api, *args, **kwargs):
        before = getattr(api, "_auriga_validation_pause_start", None)
        requested = getattr(api, "_auriga_validation_pause_request", None)
        acknowledgement = getattr(api, "_auriga_validation_pause_ack", None)
        after = sample(api)
        result = original_resume(api, *args, **kwargs)
        api._auriga_validation_pause_start = None
        if before is not None:
            available = (before["paused"] is True and after["paused"] is True
                         and before["time_s"] is not None and after["time_s"] is not None)
            delta = after["time_s"]-before["time_s"] if available else None
            try:
                _append_record(target, dict(kind="inference_pause", before=before, after=after,
                    status="checked" if available else "unavailable", passed=delta == 0 if available else None,
                    simulation_time_delta_s=delta, policy_payload_modified=False,
                    pause_requested=requested, pause_acknowledgement=acknowledgement,
                    pause_transition_time_s=(before["time_s"]-requested["time_s"] if requested is not None
                        and before["time_s"] is not None and requested["time_s"] is not None else None),
                    pause_boundary="owner_confirmed" if acknowledgement else "legacy_return_without_owner_ack"))
            except Exception:
                # An audit disk failure must never change native execution.
                pass
        return result

    cls.pause_physics, cls.resume_physics = pause, resume
