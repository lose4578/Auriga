"""Auriga robot port; physical rows enter exclusively through Harness.execute."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time

from ....core.contracts import new_id, utc_now
from ..robodojo.robot_process import GPU_OOM
from .contract import (ACTION_TYPE, CAMERAS, CHASSIS_UNAVAILABLE_REASON, DEFAULT_OPTIONS, FRAME, MAX_HORIZON, ROBOT, TCP,
                       options, require_supported_controls, row_command, validate_action, validate_command)
from .kinematics import VendorKinematics, preview, residual, validate_joint_route
from . import embodiment, motion_extensions, motion_report
from .observation import convert, robot_state
from .protocol import ActionCancelled, Bridge, BridgeError, EpisodeEnded, ExecutionUnknown, Server
from .step_economy import settle_parts


class RobotBackend:
    """Owns the policy endpoint, never the simulator or its hidden scene state.

The application supervisor starts/stops the official native runner separately.
``listen`` exposes the endpoint before ``start`` waits for the initial frame.
An injected bridge/kinematics pair supports CPU contract regression tests.
"""

    validate_action = staticmethod(validate_action)
    # Facts read without starting the backend (robot/backends/factory.py backend_class): the native task prompt names
    # RoboColiseum; the default operation notes are not withheld (features.default_task_notes decides); the RoboDojo
    # public task-rule catalogue and instruction overrides do not apply to its tasks; the actor gets the published
    # Harness source (/harness); a GPU out-of-memory failure is retryable infrastructure.
    benchmark_name = "RoboColiseum"
    arx_operation_notes = True
    public_task_rules = False
    actor_harness_source = True
    # Published in the actor's Harness source snapshot next to actor_source.SOURCE_FILES
    # (factory.actor_harness_source_files): the G2 robot_action module the published tools import and its imports.
    actor_harness_source_files = ("runtime/actions/robocoliseum.py", "robot/backends/robocoliseum/contract.py",
                                  "robot/backends/robocoliseum/kinematics.py", "perception/depth/segmented_surface.py")
    native_failures = (GPU_OOM,)
    # The manifest's and episode summary's data_origin and runtime_protocol (factory.run_provenance); the
    # capabilities' data_origin and runtime_protocol name the GenieSim CoRobot observation origin and wire protocol.
    run_provenance = ("robocoliseum_runtime", "robocoliseum-native-v1")
    # Authority of an ended native terminal that names none (factory.native_terminal_authority): the Season II
    # archives scored the official episode end as robodojo_environment, and new episodes keep that classification.
    native_terminal_authority = "robodojo_environment"
    # The Codex model relay (factory.model_relay_options): one POST per counted attempt with private transport
    # diagnostics, and the pinned status classifier's retry verdict for provider configuration errors.
    relay_transport_evidence = True
    relay_pinned_status_retry = True
    # The model-request ledger (budget, counting, recovery policy) is recorded before the first request
    # (factory.model_budget_frozen_before_requests): a zero-call resume cannot change the budget.
    model_budget_frozen_before_requests = True
    # Each robot reports its own calibrated reference frame (RoboDojo env_origin, G2 base_link), so the geometry and
    # depth texts describe the observation's frame (factory.per_robot_frames).
    per_robot_frames = True
    # After an unconfirmed dispatch or stop the last confirmed native counter is only a lower bound
    # (runtime/harness.py execute: native_budget_known becomes False).
    native_count_after_unconfirmed = "unknown"
    # Season II EmbodimentSpec (robocoliseum.embodiment_profile); class defaults keep partially built
    # backends (object.__new__ in tests) on the G2 paths.
    spec = None
    _spec_kw = {}
    # robocoliseum.chassis_control / chassis_engage_hold (Season II wbc robot); off: no wheels ever leave.
    _chassis = None
    _chassis_kw = {}
    _engage_pending = False
    # robocoliseum.wbc_contact_warning: the residual threshold in rad, None when off (no receipt field).
    _wbc_warning_rad = None
    # Wuji libuipc (embodiments/wuji.py): finalization holds cover the rest of the episode in one chunk.
    hold_to_end_rows = None

    def __init__(self, *, config=None, run_dir="runs/robot", task=None, seed=None,
                 layout_id=None, gpu_id=None, observation_profile=None, bridge=None,
                 kinematics=None, host=None, port=None, ik_sdk=None, **unused):
        from ....core.config import Config
        self.config = config if config is not None else Config.load()
        rc = getattr(self.config, "robocoliseum", None)
        self.run_dir = Path(run_dir).resolve()
        self.task = task if task is not None else self.config.run.task
        self.seed = seed if seed is not None else self.config.run.seed
        self.layout_id = layout_id if layout_id is not None else self.config.run.layout_id
        self.gpu_id = gpu_id if gpu_id is not None else self.config.run.gpu
        self.host = host if host is not None else getattr(rc, "host", "127.0.0.1")
        self.port = port if port is not None else getattr(rc, "port", 8999)
        self.startup_timeout_s = getattr(rc, "startup_timeout_s", 600.)
        self.action_timeout_s = getattr(rc, "action_timeout_s", 300.)
        self.terminal_hold_max_rows = getattr(rc, "terminal_hold_max_rows", 20000)
        self.ack_grace_s = getattr(rc, "ack_grace_s", 0.)
        self.confirm_loop_head_stop = getattr(rc, "confirm_loop_head_stop", False)
        self.observation_profile = observation_profile or self.config.features.observation_profile
        self.bridge = bridge if bridge is not None else Bridge()
        self.bridge.keepalive_hold_s = getattr(rc, "keepalive_hold_s", 0.)
        self.bridge.keepalive_hold_gripper = getattr(rc, "keepalive_hold_gripper", "measured")
        self.bridge.hosted_keepalive_control = bool(getattr(rc, "hosted_keepalive_control", False))
        self.chunk_dispatch = getattr(rc, "chunk_dispatch", False)
        self.hold_chunk_rows = getattr(rc, "hold_chunk_rows", 60) if self.chunk_dispatch else 1
        # robocoliseum.step_economy (step_economy.py): settle allowance in parts under chunk dispatch; 0 is off.
        self._settle_parts = (int(getattr(rc, "step_economy_settle_parts", 2))
                              if getattr(rc, "step_economy", "off") != "off" else 0)
        self.bridge.hold_episode_done = self.chunk_dispatch and getattr(rc, "finalize_episode_done", False)
        if not getattr(rc, "terminal_hold_need_depth", True):
            self.bridge.hold_need_depth = False  # W2: finalization-only hold replies
        self.embodiment_profile = embodiment.profile(rc)
        # Season II EmbodimentSpec; None for g2_omnipicker and g2_crsb_90d (unchanged code paths).
        self.spec = embodiment.active_spec(rc)
        self._spec_kw = {} if self.spec is None else {"spec": self.spec}
        if self.spec is not None:
            self.bridge.spec = self.spec
            self.validate_action = lambda action: validate_action(action, spec=self.spec)
        if getattr(rc, "chassis_control", False):
            # Season II wbc base control (embodiments/wbc.py): wheels admitted, odometry and base epoch kept.
            from .embodiments.wbc import Chassis
            self._chassis = Chassis(rc)
            self._chassis_kw = {"chassis": True}
            self.validate_action = lambda action: validate_action(action, spec=self.spec, chassis=True)
        self._engage_pending = bool(getattr(rc, "chassis_engage_hold", False))
        if getattr(rc, "wbc_contact_warning", False):
            self._wbc_warning_rad = float(rc.wbc_contact_residual_rad)
        if self.embodiment_profile != embodiment.DEFAULT_PROFILE:
            # robocoliseum.embodiment_profile: accepted ee_type and wire gripper mapping.
            self.bridge.ee_type = embodiment.ee_type(rc)
            self.bridge.gripper_wire = embodiment.gripper_wire(rc)
        if getattr(self.spec, "native_runtime", "isaac") != "isaac":
            # robocoliseum.native_runtime (Wuji dexmanip natives): episode end, end_pose and finalization rules.
            from .embodiments.wuji import configure_native_runtime
            configure_native_runtime(self, rc)
        storage = getattr(self.config, "storage", None)
        self._depth_cache = {} if getattr(storage, "reuse_depth_conversion", False) else None
        self.on_episode_end = None
        self.bridge.on_episode_end = self._episode_ended
        self._injected_bridge = bridge is not None
        self.kinematics = kinematics
        self.ik_sdk = ik_sdk if ik_sdk is not None else getattr(rc, "ik_sdk", "")
        self.ik_solver_config = getattr(rc, "ik_solver_config", "")
        self.control_binding = getattr(rc, "control_binding", None)
        self.native_robot_config = getattr(rc, "native_robot_config", "G2_omnipicker.json")
        self.ik_urdf = getattr(rc, "ik_urdf", None)
        self._motion = motion_extensions.Settings(rc)
        self._start_arm_joints = None  # Formal joints of the first observation (IK seed only).
        self._secondary_kinematics = self._secondary_owner = None  # Extra-solve solver instance.
        # Season II round 1 receipt/kinematics switches (motion_report.py); all off by default.
        self._report = motion_report.Settings(rc)
        self._chain_fk = self._chain_fk_model = None
        self._tcp_heights = {}      # motion_risk_report: per arm [first, lowest] gripper-centre z
        self._solved_targets = []   # motion_risk_report: EEF solutions and the waist they were solved under
        self._grippers_before = None
        self._jaw_history = {}      # grasp_outcome_version v3: per arm, the current close's start row and stop flag
        # robocoliseum.grasp_settle_audit: action_id -> grasp_settle of the preview that compiled it (bounded).
        self._settle_audit = {} if getattr(rc, "grasp_settle_audit", False) else None
        self.server = None
        self.process = None  # The native process belongs to the application supervisor.
        self.capabilities = None
        self.operation_lock = threading.RLock()
        self._capture = None
        self._sequence = 0
        self._last_grippers = None
        self._last_row = None
        self._closed = False
        self._model = None

    @property
    def last_activity_at(self):
        return self.bridge.last_activity_at

    @property
    def failure(self):
        return self.bridge.failure

    def public_task_segments(self):
        """Genie 3.6 public subtask step texts of this episode (robocoliseum.forward_segments), or None."""
        segments = self.bridge.public_segments
        return list(segments) if segments else None

    def dispatch_counters(self):
        """Replies that carried actions (Genie 3.6 policy dispatches) and the idle keepalive holds among them.

        Read only by the default-off robocoliseum.stage_clock / dispatch_accounting / insert_primitive paths.
        A keepalive hold is one row and one dispatch, so ``keepalive_rows`` counts keepalive dispatches."""
        return dict(dispatches=self.bridge.dispatches, keepalive_dispatches=self.bridge.keepalive_rows)

    def _episode_ended(self, terminal):
        if self.on_episode_end is not None:
            self.on_episode_end(terminal)

    def listen(self):
        if self._closed:
            raise RuntimeError("g2_backend_closed")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.server is None and not self._injected_bridge:
            self.server = Server(self.bridge, self.host, self.port)
            self.port = self.server.start()
            endpoint = dict(host=self.host, port=self.port, protocol="corobot-msgpack-v1")
            (self.run_dir / "endpoint.json").write_text(json.dumps(endpoint)+"\n")
        return dict(host=self.host, port=self.port)

    def start(self):
        if self.capabilities is not None:
            return deepcopy(self.capabilities)
        self.listen()
        if self.kinematics is None and self.spec is not None:
            self.kinematics = self._spec_kinematics()
        if self.kinematics is None:
            sdk = self.ik_sdk
            if not sdk:
                sdk = str(Path(self.config.backend.root) / "source/geniesim_benchmark/src/geniesim_benchmark/utils/IK-SDK")
            config_root = Path(self.config.backend.root) / "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg"
            config_file = config_root / self.native_robot_config
            if Path(self.native_robot_config).name != self.native_robot_config:
                raise ValueError("g2_native_robot_config_requires_basename")
            native_config = json.loads(config_file.read_text())
            native_urdf = (config_root / native_config['robot']['urdf_name'].lstrip('/')).resolve()
            if not native_urdf.is_relative_to(config_root.resolve()):
                raise ValueError("g2_native_urdf_outside_robot_config")
            self.kinematics = VendorKinematics(sdk, solver_config=self.ik_solver_config or None,
                control_binding=self.control_binding, native_robot_config=self.native_robot_config,
                native_urdf=native_urdf, native_robot_usd=native_config['robot']['robot_usd'])
            ik_urdf = self.ik_urdf or (native_urdf if self.embodiment_profile == "g2_crsb_90d" else None)
            if ik_urdf:
                # The vendor solvers are created lazily, so this replaces the IK-SDK arm model
                # (G2_NO_GRIPPER.urdf) before any solve; the solver config stays the same.
                if not Path(ik_urdf).is_file():
                    raise ValueError("g2_ik_urdf_missing")
                self.kinematics.urdf_path = Path(ik_urdf)
        if self._chassis is not None:
            self.kinematics.chassis = self._chassis  # preview / validate_joint_route admit and compile wheels
        self._model = self.kinematics.robot_model()
        observation = self.bridge.observation(self.startup_timeout_s)
        self._start_arm_joints = list(observation["states"].get("arm_joint_states") or []) or None
        if self._report.motion_risk_report:
            motion_report.update_heights(self._report, self._tcp_heights, observation)
        self.capabilities = dict(backend="robocoliseum", robot_model_id=ROBOT, frame_id=FRAME,
            robot_variant=Path(self.native_robot_config).stem,
            tcp_config_id=TCP, observation_profile=self.observation_profile,
            data_origin="geniesim_corobot", runtime_protocol="robocoliseum-corobot-request-v1",
            physics_clock="native_owner", requires_pause_physics_during_inference=True,
            path_kinds=["hold"], dual_arm=True, reset=False, max_timeout_s=self.action_timeout_s,
            bounded_wait=dict(available=True, max_native_steps=MAX_HORIZON),
            unified_action=dict(available=True), robot_information=dict(available=True),
            observer_video=False, observer_video_owner="native_case_runner",
            robocoliseum_action=dict(available=True, max_horizon=MAX_HORIZON,
                command_kinds=["JOINT_ABS", "EEF_ABS"],
                execution_semantics="one row per reply; next sequential request acknowledges consumption, measured residuals establish arrival"),
            robocoliseum_action_preview=dict(available=True, collision_check=False),
            action_budget=dict(native_step_limit=None, owner="official_task_evaluator"),
            task_check_interval_native_steps=None,  # set below unless robocoliseum.submission_compliance
            gripper=dict(command_unit="rad", command_open=-.785, command_closed=0.,
                         measurement_unit="rad", aperture_m=None),
            body_control=dict(waist=bool(observation["states"].get("waist_joint_states")),
                              head=bool(observation["states"].get("head_joint_states")),
                              chassis=False, chassis_unavailable_reason=CHASSIS_UNAVAILABLE_REASON,
                              chassis_state_source="command_reference", chassis_odometry_available=False),
            default_motion_options=deepcopy(DEFAULT_OPTIONS))
        if getattr(getattr(getattr(self, "config", None), "robocoliseum", None), "submission_compliance", False):
            # robocoliseum.submission_compliance: the checker cadence is evaluator-internal; whether the hosted
            # simulator pauses physics while waiting for an answer is unknown (dispatch_budget.PHYSICS_NOTE), so the
            # capability is null and no stop confirmation relies on it.
            del self.capabilities["task_check_interval_native_steps"]
            self.capabilities["requires_pause_physics_during_inference"] = None
        else:
            from .check_wait import TASK_CHECK_INTERVAL_ROWS
            self.capabilities["task_check_interval_native_steps"] = TASK_CHECK_INTERVAL_ROWS
        self.capabilities["ik_objective"] = getattr(self.kinematics, "objective", "injected_kinematic_model")
        if self.bridge.gripper_wire is not None:
            self.capabilities["gripper"]["native_wire"] = dict(
                ee_type=self.bridge.ee_type, **self.bridge.gripper_wire.describe())
        if self.spec is not None:
            self._spec_capabilities(observation)
        if self._chassis is not None:
            body = self.capabilities["body_control"]
            body.pop("chassis_unavailable_reason", None)
            body.update(chassis=True, chassis_state_source="chunk_anchor_zero", chassis_odometry_available=False,
                        chassis_command="POSE_DELTA last row from chunk start",
                        chassis_limits=self._chassis.limits(), base_odometry=self._chassis.odometry())
        return deepcopy(self.capabilities)

    def _spec_kinematics(self):
        """VendorKinematics for an EmbodimentSpec; IK files from embodiments.control_files."""
        from dataclasses import replace
        from .embodiments import PACKAGE, control_files, native_robot_files
        native_root = self.config.backend.root
        native_config, native_urdf = native_robot_files(native_root, self.native_robot_config)
        rc = getattr(self.config, "robocoliseum", None)
        # The constructor's ik_sdk (default robocoliseum.ik_sdk), else the Genie IK-SDK, as on the G2 path.
        sdk = self.ik_sdk or str(Path(native_root) / PACKAGE / "utils/IK-SDK")
        files = control_files(replace(rc, ik_sdk=sdk), native_root)
        if not files["ik_urdf"].is_file():
            raise ValueError("g2_ik_urdf_missing")
        explicit = bool(self.ik_solver_config) or self.spec.ik_solver_config is not None
        return VendorKinematics(sdk, solver_config=str(files["ik_solver_config"]) if explicit else None,
            control_binding=self.control_binding, native_robot_config=self.native_robot_config,
            native_urdf=native_urdf, native_robot_usd=native_config['robot']['robot_usd'],
            spec=self.spec, ik_urdf=str(files["ik_urdf"]))

    def _spec_capabilities(self, observation):
        """Capability fields an EmbodimentSpec changes (robot id, body control, effector wire)."""
        spec = self.spec
        self.capabilities["robot_model_id"] = spec.robot_id
        self.capabilities["robocoliseum_action"]["embodiment_profile"] = spec.profile
        self.capabilities["robocoliseum_action"]["arm_dof"] = spec.arm_dof
        states = observation["states"]
        body = self.capabilities["body_control"]
        body["waist"] = bool(spec.waist_joints) and bool(states.get("waist_joint_states"))
        body["head"] = bool(spec.head_joints) and bool(states.get("head_joint_states"))
        if not spec.chassis:
            body["chassis_unavailable_reason"] = "no_mobile_base"
        if spec.waist_joints:
            body["waist_units"] = list(spec.waist_units)
        wire = spec.effector.wire
        self.capabilities["gripper"]["native_wire"] = dict(
            ee_type=spec.ee_type, effector_kind=spec.effector.kind, values_per_side=spec.effector.wire_width,
            **(wire.describe() if wire is not None else dict(mapping="passthrough")))

    def _observation(self, payload):
        self._sequence += 1
        capture = tempfile.TemporaryDirectory(prefix="formal-frame-", dir=self.run_dir)
        try:
            if self._depth_cache is None:
                result = convert(payload, capture.name, profile=self.observation_profile,
                                 model=self._model, last_grippers=self._last_grippers, sequence=self._sequence,
                                 **self._spec_kw)
            else:
                result = convert(payload, capture.name, profile=self.observation_profile,
                                 model=self._model, last_grippers=self._last_grippers, sequence=self._sequence,
                                 depth_cache=self._depth_cache, **self._spec_kw)
        except BaseException:
            capture.cleanup()
            raise
        old, self._capture = self._capture, capture
        if old is not None:
            old.cleanup()
        if self._report.motion_risk_report:
            motion_report.update_heights(self._report, self._tcp_heights, payload)
        if self._report.pinch_point:
            motion_report.observation_pinch_point(self._report, result["robot_state"])
        return result

    def observe(self):
        with self.operation_lock:
            if self.capabilities is None:
                self.start()
            return self._observation(self.bridge.observation(self.startup_timeout_s))

    def preview_motion(self, action):
        """Return the exact joint route without enqueueing any native action."""
        with self.operation_lock:
            if self.capabilities is None:
                self.start()
            command = action.get("command", action)
            return self._preview(command, self.bridge.observation(), action)

    def compile_motion_from(self, action, arm_joint_states=None):
        """robocoliseum.insert_primitive compile check: the IK plan (no report annotations) of ``action`` as if the
        arms stood at ``arm_joint_states`` (14 joints; None = measured). Only the IK seed changes: the
        base_link/arm_base_link transform depends on the waist, which stays as measured. Moves nothing."""
        with self.operation_lock:
            if self.capabilities is None:
                self.start()
            observation = self.bridge.observation()
            if arm_joint_states is not None:
                observation = deepcopy(observation)
                observation["states"]["arm_joint_states"] = [float(x) for x in arm_joint_states]
            return self._plan(action.get("command", action), observation, action)

    def _secondary(self):
        if self._secondary_kinematics is None or self._secondary_owner is not self.kinematics:
            self._secondary_kinematics = motion_extensions.secondary_kinematics(self.kinematics)
            self._secondary_owner = self.kinematics
        return self._secondary_kinematics

    def _fk(self):
        if self._chain_fk is None or self._chain_fk_model is not self._model:
            self._chain_fk, self._chain_fk_model = motion_report.ChainFK(self._model), self._model
        return self._chain_fk

    def _plan(self, command, observation, action):
        if not motion_extensions.active(self._motion, action):
            return preview(command, observation, self.kinematics, action)
        return motion_extensions.plan(command, observation, self.kinematics, action, self._motion,
                                      self._start_arm_joints, self._secondary())

    def _preview(self, command, observation, action):
        report, jaw = self._report, None
        eef = (report.jaw_symmetry != "off" and isinstance(command, dict)
               and isinstance(command.get("left_arm"), dict) and command["left_arm"].get("kind") == "EEF_ABS")
        if eef and not report.jaw_after_preview:
            # robocoliseum.ik_jaw_symmetry: 'nearest' may return the command with flipped targets.
            command, jaw = motion_report.jaw_symmetry(report, command, observation, self._secondary(), options(action))
        result = self._plan(command, observation, action)
        if eef and report.jaw_after_preview:
            # robocoliseum.ik_jaw_symmetry_after_preview: the request's full preview (multi-seed rescue,
            # alternatives) decides its admissibility; a flipped command must pass its own full preview.
            admitted = result.get("status") == "admissible"
            flipped, jaw = motion_report.jaw_symmetry(report, command, observation, self._secondary(), options(action),
                                                      requested_admissible=True if admitted else None)
            if jaw is not None and jaw["flipped_rows"]:
                flipped_result = self._plan(flipped, observation, action)
                if flipped_result.get("status") == "admissible":
                    command, result = flipped, flipped_result
                else:
                    jaw = motion_report.keep_requested(jaw)
        if not report.preview_active:
            return result
        result = motion_report.annotate_preview(
            report, result, observation, self._fk(), last_grippers=self._last_grippers,
            settle_allowance=options(action)["max_settle_rows"],
            line=(action.get("motion_extension") or {}).get("path") == "line",
            heights=self._tcp_heights, solved=self._solved_targets, jaw=jaw)
        if report.motion_risk_report:
            motion_report.remember_solutions(self._solved_targets, result, observation, command)
        if self._settle_audit is not None and report.grasp_settle_rows and isinstance(action, dict):
            self._remember_settle(action.get("action_id"), result)
        if jaw is not None and jaw["flipped_rows"]:
            # The executed EEF targets: runtime/actions/robocoliseum.py binds them as the reviewed target_command.
            result["jaw_symmetry_target_command"] = deepcopy(command)
        return result

    @staticmethod
    def _command_key(command):
        return "command:" + json.dumps(command, sort_keys=True, default=repr)

    def _remember_settle(self, action_id, result):
        """Keep the preview's settle report by action_id and by its compiled route (a reviewed route can be
        executed under another action_id)."""
        settle = result.get("grasp_settle")
        record = dict(status=result.get("status"), native_rows=result.get("native_rows"),
                      grasp_settle=deepcopy(settle) if isinstance(settle, dict) else None)
        keys = [action_id] if isinstance(action_id, str) else []
        if result.get("status") == "admissible" and isinstance(result.get("command"), dict):
            keys.append(self._command_key(result["command"]))
        for key in keys:
            self._settle_audit.pop(key, None)
            self._settle_audit[key] = record
        while len(self._settle_audit) > 512:
            self._settle_audit.pop(next(iter(self._settle_audit)))

    def _bind_settle(self, action_id, command):
        """At execution: the record of the preview that compiled this exact route, filed under action_id."""
        if self._settle_audit is None or not self._report.grasp_settle_rows or not isinstance(action_id, str):
            return
        record = self._settle_audit.pop(self._command_key(command), None)
        if record is not None:
            self._settle_audit.pop(action_id, None)
            self._settle_audit[action_id] = record

    def grasp_settle_record(self, action_id):
        """robocoliseum.grasp_settle_audit: the private settle record of an executed action, or None when off.

        ``source`` is 'compiled_preview' when a preview of this action (at review or at execution) applied
        grasp_settle_rows, else 'not_compiled_by_a_preview' (a raw joint route: no settle rows were added)."""
        if self._settle_audit is None or not self._report.grasp_settle_rows:
            return None
        record = self._settle_audit.pop(action_id, None) if isinstance(action_id, str) else None
        if record is None or record.get("grasp_settle") is None:
            return dict(action_id=action_id, rows=self._report.grasp_settle_rows, added_rows=0,
                        source="not_compiled_by_a_preview")
        settle = record["grasp_settle"]
        return dict(action_id=action_id, rows=settle.get("rows"), added_rows=settle.get("added_rows", 0),
                    inserted=settle.get("inserted", []), source="compiled_preview",
                    preview_native_rows=record.get("native_rows"),
                    **({"unavailable_reason": settle["unavailable_reason"]} if "unavailable_reason" in settle else {}))

    def compile_action(self, kind, args, identity, capabilities):
        if kind != "wait":
            raise ValueError("g2_use_robot_action_for_motion")
        count, check_plan = args.get("native_steps"), None
        if "checks" in args:  # Only the robocoliseum.wait_until_check schema declares checks.
            from .check_wait import compile_rows
            count, check_plan = compile_rows(args, self.bridge.confirmed_rows, self.config)
        if type(count) is not int or not 1 <= count <= MAX_HORIZON:
            raise ValueError("invalid_g2_wait_steps")
        payload = self.bridge.observation()
        state = payload["states"]
        grippers = self._last_grippers if self._last_grippers is not None else state["gripper_states"]
        dof = self.spec.arm_dof if self.spec is not None else 7
        command = dict(left_arm=dict(kind="JOINT_ABS", values=[state["arm_joint_states"][:dof] for _ in range(count)]),
                       right_arm=dict(kind="JOINT_ABS", values=[state["arm_joint_states"][dof:] for _ in range(count)]),
                       left_effector=[[grippers[0]] for _ in range(count)], right_effector=[[grippers[1]] for _ in range(count)])
        action = dict(schema_version="0.1", **identity, world_kind="observed", type=ACTION_TYPE,
                    action_id=args.get("action_id", new_id("action")), based_on_observation_id=args["observation_id"],
                    mode="absolute", frame_id=FRAME, tcp_config_id=TCP, command=command,
                    hold_native_steps=count, timeout_s=args.get("timeout_s", self.action_timeout_s))
        if check_plan is not None:
            action["check_wait"] = check_plan
        return action

    def execute(self, action, progress_callback=None, cancel_flag=None):
        try:
            command = validate_action(action, **self._spec_kw, **self._chassis_kw)
            target_command = require_supported_controls(validate_command(action.get("target_command", command), **self._spec_kw),
                                                        **self._chassis_kw)
        except ValueError as error:
            if str(error) != CHASSIS_UNAVAILABLE_REASON:
                raise
            return dict(status="rejected", reason=CHASSIS_UNAVAILABLE_REASON, physics_advanced=False,
                        executed_steps=0, executed_control_steps=0, completed_native_steps=0,
                        executed_native_steps=0, execution_uncertain=False)
        knobs = options(action)
        with self.operation_lock:
            if self.capabilities is None:
                self.start()
            before = self.bridge.observation()
            if self._report.receipt_active:
                self._grippers_before = (list(self._last_grippers) if self._last_grippers is not None
                                         else list(before["states"]["gripper_states"]))
            # Cached previews already contain JOINT_ABS targets. Validate their
            # limits again, but do not repeat IK or change their reviewed route.
            if command["left_arm"]["kind"] == "EEF_ABS":
                plan = self._preview(command, before, action)
                if plan["status"] != "admissible":
                    return dict(status="rejected", reason="kinematic_preview_rejected", physics_advanced=False,
                                executed_steps=0, executed_control_steps=0, completed_native_steps=0,
                                planned_trace=plan, effective_tolerances=knobs)
                command = plan["command"]
                if "jaw_symmetry_target_command" in plan:
                    target_command = validate_command(plan["jaw_symmetry_target_command"], **self._spec_kw)
            else:
                try:
                    validate_joint_route(command, before, self.kinematics)
                except ValueError as error:
                    return dict(status="rejected", reason=str(error), physics_advanced=False,
                                executed_steps=0, executed_control_steps=0, completed_native_steps=0,
                                effective_tolerances=knobs)
            if self._settle_audit is not None:
                self._bind_settle(action.get("action_id"), command)
            count = len(command["left_arm"]["values"])
            if count + knobs['max_settle_rows'] > MAX_HORIZON:
                return dict(status="rejected", reason="compiled_and_settle_horizon_exceeds_256",
                            physics_advanced=False, executed_steps=0, executed_control_steps=0,
                            completed_native_steps=0, effective_tolerances=knobs)
            if knobs['max_settle_rows'] and 'wheels' in command:
                return dict(status="rejected", reason="g2_settling_with_relative_base_command_unavailable",
                            physics_advanced=False, executed_steps=0, executed_control_steps=0,
                            completed_native_steps=0, effective_tolerances=knobs)
            if "check_wait" in action and action["check_wait"].get("start_native_step") != self.bridge.confirmed_rows:
                # The check boundary was computed from a counter that has since moved.
                return dict(status="rejected", reason="g2_check_wait_counter_changed", physics_advanced=False,
                            executed_steps=0, executed_control_steps=0, completed_native_steps=0,
                            effective_tolerances=knobs)
            if self.chunk_dispatch and "gripper_until_still" in action:
                return dict(status="rejected", reason="g2_gripper_until_still_unavailable_with_chunk_dispatch",
                            physics_advanced=False, executed_steps=0, executed_control_steps=0,
                            completed_native_steps=0, effective_tolerances=knobs)
            if "gripper_until_still" in action:  # Only the robocoliseum.gripper_until_still schema creates it.
                from .gripper_still import execute_stages
                receipt = execute_stages(self, action, command, target_command, knobs, before,
                                         progress_callback, cancel_flag)
                if action.get("motion_extension") and "dispatched_trace" in receipt:
                    receipt.update(motion_extensions.execution_report(action, before, receipt))
                if self._report.receipt_active and receipt.get("status") not in ("rejected", "unknown"):
                    motion_report.annotate_receipt(self._report, receipt, command, before, self.bridge.observation(),
                                                   self._grippers_before, self._fk(), heights=self._tcp_heights,
                                                   solved=self._solved_targets, jaw_history=self._jaw_history)
                return receipt
            deadline = time.monotonic()+action["timeout_s"]
            receipt = dict(status="completed", reason=None, executed_steps=0, completed_native_steps=0,
                executed_control_steps=0, executed_native_steps=0, physics_steps=None,
                physics_advanced=False, execution_uncertain=False, command_queue_drained=True,
                action_id=action["action_id"], effective_tolerances=knobs,
                step_semantics=dict(executed_steps="CoRobot action rows confirmed by the next sequential request",
                    executed_control_steps="confirmed CoRobot action rows, not Isaac physics ticks",
                    physics_steps="not supplied by the CoRobot protocol"),
                before_state=robot_state(before, self._last_grippers, **self._spec_kw), actual_trace=[], dispatched_trace=[],
                planned_trace=dict(command=deepcopy(command), target_command=deepcopy(target_command)),
                settling=dict(scope="final_request_target_only", allowed_native_rows=knobs['max_settle_rows'],
                    executed_native_rows=0, gripper_tolerance_rad=knobs['gripper_tolerance_rad'],
                    joint_tolerance_rad=knobs['joint_tolerance_rad'], maximum_total_native_rows=count+knobs['max_settle_rows']),
                stop_confirmed=None)
            latest = before
            if progress_callback:
                progress_callback(dict(phase="started", executed_steps=0))
            if self.chunk_dispatch:
                return self._execute_chunks(action, command, target_command, knobs, before, receipt,
                                            deadline, progress_callback, cancel_flag)
            for index in range(count + knobs['max_settle_rows']):
                settling = index >= count
                if settling and self._targets_arrived(command, latest, knobs):
                    break
                remaining = deadline-time.monotonic()
                if (remaining <= 0 and self.confirm_loop_head_stop and self.bridge.request_open_idle()
                        and self.capabilities.get("requires_pause_physics_during_inference")):
                    # No row is pending or on the wire and the native loop waits
                    # on its open request with physics paused: nothing else moves.
                    receipt.update(status="stopped", reason="execution_deadline", stop_confirmed=True,
                                   stop_confirmation=dict(confirmed=True, scope="native_request_open_no_row_in_flight"))
                    break
                if remaining <= 0 or cancel_flag is not None and cancel_flag.is_set():
                    receipt.update(status="stopped", reason="execution_deadline" if remaining <= 0 else "cancelled",
                                   stop_confirmed=None,
                                   stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
                    break
                row = row_command(command, min(index, count-1))
                if self._engage_pending:
                    row = self._engage(row, receipt)
                try:
                    if self.ack_grace_s:
                        latest = self.bridge.step(row, timeout_s=remaining, cancel_flag=cancel_flag,
                                                  ack_grace_s=self.ack_grace_s)
                    else:
                        latest = self.bridge.step(row, timeout_s=remaining, cancel_flag=cancel_flag)
                except EpisodeEnded:
                    receipt.update(status="partial", reason="native_episode_ended")
                    break
                except ActionCancelled as error:
                    receipt.update(status="stopped", reason=str(error), stop_confirmed=None,
                                   stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
                    break
                except (ExecutionUnknown, BridgeError) as error:
                    if isinstance(error, ExecutionUnknown):
                        self._last_row = row  # Claimed by the transport: the native target in effect.
                    receipt.update(status="unknown", reason=str(error), physics_advanced=None,
                                   execution_uncertain=True, command_queue_drained=False, stop_confirmed=None,
                                   executed_steps=None, executed_control_steps=None, executed_native_steps=None)
                    break
                # Only an acknowledgement inside ack_grace_s can return after the deadline.
                late = bool(self.ack_grace_s) and time.monotonic() >= deadline
                self._last_grippers = [row["left_effector"][0][0], row["right_effector"][0][0]]
                self._last_row = row
                receipt["completed_native_steps"] += 1
                if settling:
                    receipt['settling']['executed_native_rows'] += 1
                receipt["executed_steps"] = receipt["executed_control_steps"] = receipt["executed_native_steps"] = receipt["completed_native_steps"]
                receipt["physics_advanced"] = True
                receipt["dispatched_trace"].append(dict(row=index, command=row, acknowledged=True,
                    phase="settling" if settling else "requested_route"))
                receipt["actual_trace"].append(dict(control_row=self.bridge.confirmed_rows, state=robot_state(latest, self._last_grippers, **self._spec_kw)))
                errors = self._joint_residuals(row, latest)
                receipt["joint_residuals"] = errors
                if progress_callback:
                    try:
                        progress_callback(dict(phase="progress", executed_steps=receipt["completed_native_steps"],
                            observation=self._observation(latest), episode_terminal=deepcopy(self.bridge.terminal) or
                            dict(native_action_count=self.bridge.confirmed_rows, native_step_limit=None, ended=False)))
                    except Exception as error:
                        all_targets = index+1 >= count and self._targets_arrived(command, latest, knobs)
                        receipt.update(status="completed" if all_targets else "partial", reason="progress_delivery_failed",
                            delivery_error=dict(error_type=type(error).__name__, action_replay_permitted=False))
                        break
                if latest["episode_done"]:
                    receipt.update(status="completed" if index+1 >= count else "partial", reason="native_episode_ended")
                    break
                if (any(value > knobs["joint_tolerance_rad"] for value in errors.values())
                        and "hold_native_steps" not in action
                        and not (knobs['max_settle_rows'] and index+1 >= count)):
                    receipt.update(status="partial", reason="joint_tracking_error")
                    break
                if late and not (index+1 >= count and (index+1 >= count+knobs['max_settle_rows']
                                                       or self._targets_arrived(command, latest, knobs))):
                    # Confirmed after the deadline: stop here with an exact row count.
                    receipt.update(status="partial", reason="execution_deadline")
                    break
            return self._finish_receipt(action, command, target_command, knobs, before, receipt, latest, count)

    def _execute_chunks(self, action, command, target_command, knobs, before, receipt, deadline,
                        progress_callback, cancel_flag):
        """chunk_dispatch: the whole route is one reply (one Genie dispatch); when the
        targets have not arrived, the settle rows follow as one more hold chunk. Tracking
        and progress are checked only at chunk boundaries."""
        count = len(command["left_arm"]["values"])
        dispatches_before = self.bridge.dispatches
        # robocoliseum.step_economy: without gripper_tolerance_rad the arrival test does not see the grippers, so an
        # action that commands a new gripper target keeps its whole settle allowance once settling started (as with
        # economy off): an unsent part could be the rows a closing gripper still needs.
        previous_grippers = (self._last_grippers if self._last_grippers is not None
                             else before["states"]["gripper_states"])
        unseen_gripper = bool(self._settle_parts and knobs["gripper_tolerance_rad"] is None
                              and [command[side + "_effector"][-1][0] for side in ("left", "right")]
                              != list(previous_grippers))
        receipt.update(stop_granularity="chunk", dispatched_chunks=[])
        chunks = [("requested_route", command, 0)]
        latest = before
        for phase, chunk, first in chunks:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or cancel_flag is not None and cancel_flag.is_set():
                receipt.update(status="stopped", reason="execution_deadline" if remaining <= 0 else "cancelled",
                               stop_confirmed=None,
                               stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
                break
            rows = len(chunk["left_arm"]["values"])
            moves_base = self._chassis is not None and "wheels" in chunk
            if self._engage_pending:
                chunk = self._engage(chunk, receipt)
            try:
                latest = self.bridge.step(chunk, timeout_s=remaining, cancel_flag=cancel_flag,
                                          **(dict(ack_grace_s=self.ack_grace_s) if self.ack_grace_s else {}))
            except EpisodeEnded:
                receipt.update(status="partial", reason="native_episode_ended")
                break
            except ActionCancelled as error:
                receipt.update(status="stopped", reason=str(error), stop_confirmed=None,
                               stop_confirmation=dict(confirmed=False, scope="native_pause_or_process_exit_not_acknowledged"))
                break
            except (ExecutionUnknown, BridgeError) as error:
                if isinstance(error, ExecutionUnknown):
                    self._last_row = row_command(chunk, rows-1)
                    if moves_base:
                        self._chassis.mark_uncertain()
                receipt.update(status="unknown", reason=str(error), physics_advanced=None,
                               execution_uncertain=True, command_queue_drained=False, stop_confirmed=None,
                               executed_steps=None, executed_control_steps=None, executed_native_steps=None)
                break
            last = row_command(chunk, rows-1)
            self._last_grippers = [last["left_effector"][0][0], last["right_effector"][0][0]]
            self._last_row = last
            receipt["completed_native_steps"] += rows
            if phase == "settling":
                receipt["settling"]["executed_native_rows"] += rows
            receipt["executed_steps"] = receipt["executed_control_steps"] = receipt["executed_native_steps"] = receipt["completed_native_steps"]
            receipt["physics_advanced"] = True
            receipt["dispatched_chunks"].append(dict(first_row=first, rows=rows, phase=phase, acknowledged=True))
            if moves_base:
                receipt["base_move"] = self._chassis.record(chunk["wheels"]["values"][-1], rows)
            receipt["actual_trace"].append(dict(control_row=self.bridge.confirmed_rows, state=robot_state(latest, self._last_grippers, **self._spec_kw)))
            receipt["joint_residuals"] = self._joint_residuals(last, latest)
            if progress_callback:
                try:
                    progress_callback(dict(phase="progress", executed_steps=receipt["completed_native_steps"],
                        observation=self._observation(latest), episode_terminal=deepcopy(self.bridge.terminal) or
                        dict(native_action_count=self.bridge.confirmed_rows, native_step_limit=None, ended=False)))
                except Exception as error:
                    receipt.update(status="completed" if self._targets_arrived(command, latest, knobs) else "partial",
                                   reason="progress_delivery_failed",
                                   delivery_error=dict(error_type=type(error).__name__, action_replay_permitted=False))
                    break
            if latest["episode_done"]:
                # Genie drops the rest of a chunk when the checker ends the episode mid-chunk.
                receipt.update(status="partial", reason="native_episode_ended",
                               native_rows_are_upper_bound=True)
                break
            if self._settle_parts and knobs["max_settle_rows"] and phase in ("requested_route", "settling"):
                # robocoliseum.step_economy: the settle allowance in parts; the rest is not sent once arrived.
                economy = receipt["settling"].setdefault("economy", dict(
                    parts=settle_parts(knobs["max_settle_rows"], self._settle_parts), sent_parts=0,
                    sent_rows=0, unsent_rows=0, stopped_because=None))
                if phase == "settling":
                    economy["sent_parts"] += 1
                    economy["sent_rows"] += rows
                arrived = self._targets_arrived(command, latest, knobs)
                if arrived and phase == "settling" and unseen_gripper:
                    economy["early_stop"] = "off:gripper_target_without_tolerance"
                    arrived = False
                pending = economy["parts"][economy["sent_parts"]:]
                if arrived or not pending:
                    economy["unsent_rows"] = sum(pending)
                    economy["stopped_because"] = "targets_arrived" if arrived else "allowance_sent"
                else:
                    settle = row_command(command, count-1)
                    part = pending[0]
                    chunks.append(("settling", {key: ({**value, "values": value["values"]*part}
                                                       if isinstance(value, dict) else value*part)
                                                for key, value in settle.items()}, first + rows))
            elif (phase == "requested_route" and knobs["max_settle_rows"]
                    and not self._targets_arrived(command, latest, knobs)):
                settle = row_command(command, count-1)
                chunks.append(("settling", {key: ({**value, "values": value["values"]*knobs["max_settle_rows"]}
                                                   if isinstance(value, dict) else value*knobs["max_settle_rows"])
                                            for key, value in settle.items()}, count))
        receipt["dispatches_used"] = self.bridge.dispatches-dispatches_before
        return self._finish_receipt(action, command, target_command, knobs, before, receipt, latest, count)

    def _engage(self, chunk, receipt):
        """robocoliseum.chassis_engage_hold: the first actor reply carries wheels [0, 0, 0] (Genie installs its
        persistent base pose servo at the current pose); a chunk that already moves the base engages it too."""
        self._engage_pending = False
        receipt["chassis_hold_engaged"] = True
        if "wheels" in chunk:
            return chunk
        rows = len(chunk["left_arm"]["values"])
        return {**chunk, "wheels": dict(kind="POSE_DELTA", values=[[0., 0., 0.] for _ in range(rows)])}

    def compile_base_move(self, args, identity):
        """robocoliseum.chassis_control: the robot action of one robot_base_move call (embodiments/wbc.py)."""
        if self._chassis is None:
            raise ValueError("g2_chassis_control_off")
        from .embodiments.wbc import base_move_action
        with self.operation_lock:
            if self.capabilities is None:
                self.start()
            return base_move_action(self._chassis, self.bridge.observation(), self._last_grippers, args, identity,
                                    self.action_timeout_s)

    def base_odometry(self):
        """Commanded base odometry (robocoliseum.chassis_control), or None when off."""
        return self._chassis.odometry() if self._chassis is not None else None

    def _finish_receipt(self, action, command, target_command, knobs, before, receipt, latest, count):
        receipt["episode_terminal"] = deepcopy(self.bridge.terminal)
        if "check_wait" in action:
            from .check_wait import report
            receipt["check_wait"] = report(action["check_wait"], self.bridge.confirmed_rows,
                                           receipt["completed_native_steps"])
        if receipt["status"] != "unknown":
            try:
                receipt["terminal_observation"] = self._observation(latest)
            except Exception as error:
                receipt["terminal_capture_error"] = dict(error_type=type(error).__name__,
                    reason="terminal_observation_decode_failed", action_replay_permitted=False)
            if receipt["status"] == "completed":
                receipt["endpoint_residuals"] = self._endpoint_residuals(target_command, latest)
                if (any(value > knobs['joint_tolerance_rad'] for value in
                        self._joint_residuals(row_command(command,count-1),latest).values())
                        and 'hold_native_steps' not in action):
                    receipt.update(status='partial',reason='joint_tracking_error')
                if target_command["left_arm"]["kind"] == "EEF_ABS" and any(
                    value.get("position_error_m") is None or value.get("orientation_error_rad") is None
                    or value["position_error_m"] > knobs["position_tolerance_m"]
                    or value["orientation_error_rad"] > knobs["orientation_tolerance_rad"]
                    for value in (receipt["endpoint_residuals"][side] for side in ("left", "right"))):
                    receipt.update(status="partial", reason="eef_tracking_error")
                if not self._grippers_arrived(target_command, latest, knobs['gripper_tolerance_rad']):
                    receipt.update(status="partial", reason="gripper_tracking_error")
        if action.get("motion_extension"):
            receipt.update(motion_extensions.execution_report(action, before, receipt))
        if self._report.receipt_active:
            motion_report.annotate_receipt(self._report, receipt, command, before, latest, self._grippers_before,
                                           self._fk(), heights=self._tcp_heights, solved=self._solved_targets,
                                           jaw_history=self._jaw_history)
        if self._wbc_warning_rad is not None:
            from .embodiments.wbc import contact_warning
            warning = contact_warning(self._wbc_warning_rad, command, latest, receipt, self._chassis)
            if warning is not None:
                receipt["wbc_contact_warning"] = warning
        return receipt

    def can_hold_until_native_terminal(self):
        return not self._closed and self.bridge.hold_available()

    def _hold_row(self):
        """One robot_wait-style row frozen at hold start: the last dispatched arm and
        gripper targets (measured arm and last commanded/measured grippers before
        any motion); waist and head are omitted so they keep their native targets."""
        state = self.bridge.hold_observation()["states"]
        last = self._last_row
        if last is not None and all(last[side+"_arm"]["kind"] == "JOINT_ABS" for side in ("left", "right")):
            arms = [list(last["left_arm"]["values"][0]), list(last["right_arm"]["values"][0])]
            grippers = [last["left_effector"][0][0], last["right_effector"][0][0]]
        else:
            dof = self.spec.arm_dof if self.spec is not None else 7
            arms = [state["arm_joint_states"][:dof], state["arm_joint_states"][dof:]]
            grippers = self._last_grippers if self._last_grippers is not None else state["gripper_states"]
        n = self.hold_chunk_rows  # 1 unless chunk_dispatch
        if self.hold_to_end_rows is not None:
            n = max(1, self.hold_to_end_rows - self.bridge.confirmed_rows)
        return dict(left_arm=dict(kind="JOINT_ABS", values=[arms[0]]*n), right_arm=dict(kind="JOINT_ABS", values=[arms[1]]*n),
                    left_effector=[[grippers[0]]]*n, right_effector=[[grippers[1]]]*n)

    def hold_until_native_terminal(self, should_stop, idle_timeout_s, max_rows=None, lock_timeout_s=5.):
        """Finalization only: after the policy stopped issuing actions, answer every
        native request with one hold row until the official terminal request.

        It is skipped while an action still owns ``operation_lock`` (waits at most
        ``lock_timeout_s`` s). Evaluator-blind bounds: ``should_stop()`` true on
        shutdown, ``idle_timeout_s`` s without native traffic, and ``max_rows`` hold
        rows (default ``robocoliseum.terminal_hold_max_rows``).
        """
        started = utc_now()
        def result(status, **extra):
            return dict(status=status, **extra, hold_rows=self.bridge.hold_rows,
                        hold_need_depth=self.bridge.hold_need_depth, hold_depth_replies=self.bridge.hold_depth_replies,
                        late_acknowledged_rows=self.bridge.late_acknowledged_rows,
                        started_wall=started, ended_wall=utc_now(), native_terminal=self.bridge.terminal is not None)
        if not self.operation_lock.acquire(timeout=lock_timeout_s):
            return result("skipped", reason="active_motion")
        try:
            limit = self.terminal_hold_max_rows if max_rows is None else max_rows
            if self._closed or not self.bridge.begin_hold(self._hold_row(), -(-limit//self.hold_chunk_rows)):
                return result("transport_failed")
            return result(self.bridge.wait_hold(should_stop, idle_timeout_s), max_rows=limit)
        finally:
            self.operation_lock.release()

    @staticmethod
    def _grippers_arrived(command, payload, tolerance):
        return tolerance is None or all(abs(payload['states']['gripper_states'][index]
            - command[side+'_effector'][-1][0]) <= tolerance
            for index, side in enumerate(('left', 'right')))

    @classmethod
    def _targets_arrived(cls, command, payload, knobs):
        row = row_command(command,len(command['left_arm']['values'])-1)
        return (all(value <= knobs['joint_tolerance_rad'] for value in cls._joint_residuals(row,payload).values())
                and cls._grippers_arrived(command,payload,knobs['gripper_tolerance_rad']))

    @staticmethod
    def _joint_residuals(row, payload):
        q = payload["states"]["arm_joint_states"]
        dof = len(row["left_arm"]["values"][0])  # joint rows: the robot's arm size (G2: 7)
        result = {side: max(abs(a-b) for a, b in zip(q[offset:offset+dof], row[side+"_arm"]["values"][0]))
                  for side, offset in (("left", 0), ("right", dof))}
        for name, field in (("waist", "waist_joint_states"), ("head", "head_joint_states")):
            if name in row:
                result[name] = max(abs(a-b) for a,b in zip(payload['states'][field], row[name]['values'][0]))
        return result

    @staticmethod
    def _endpoint_residuals(command, payload):
        result = {}
        state = payload["states"]
        for i, side in enumerate(("left", "right")):
            block = command[side+"_arm"]
            target = block["values"][-1]
            if block["kind"] == "JOINT_ABS":
                dof = len(target)  # the robot's arm size (G2: 7)
                result[side] = dict(max_joint_error_rad=max(abs(a-b) for a, b in zip(target, state["arm_joint_states"][i*dof:(i+1)*dof])))
            else:
                pose = state["end_pose"].get(block["base_link"], {}).get(side+"_arm")
                result[side] = residual(pose["position"]+pose["orientation"], target) if pose else dict(position_error_m=None, orientation_error_rad=None)
            result[side]["gripper_error_rad"] = state["gripper_states"][i]-command[side+"_effector"][-1][0]
        for name, field in (("waist", "waist_joint_states"), ("head", "head_joint_states")):
            if name in command:
                result[name] = dict(max_joint_error_rad=max(abs(a-b)
                    for a,b in zip(state[field],command[name]['values'][-1])))
        return result

    def reset(self, **unused):
        raise RuntimeError("g2_reset_requires_a_new_native_case_and_run_directory")

    def evaluate(self, final_check=True):
        # Official scores are read by the independent application runner. The
        # policy-side endpoint never fabricates a score from episode_done.
        return dict(success=None, score=None, status="unscored", reason="official_evaluation_owned_by_case_runner")

    def save_video(self):
        """Compatibility observer port; the case runner archives native media.

No capture, export, simulator query or file access occurs here. In particular,
gateway finalization must not fail after task scoring simply because this
policy-side backend does not own the native recorder. An empty list is an
unavailable export, not a claim that the native run has no recording.
"""
        return dict(status="unavailable", reason="native_runner_owned", videos=[],
                    recording_owner="native_case_runner", export_requested=False)

    def robot_information(self, section="default"):
        if self.kinematics is None or self.capabilities is None:
            self.start()
        from . import base_contract
        on_request = base_contract.urdf_on_request_enabled(self.config)
        robot = self.spec.robot_id if self.spec is not None else ROBOT
        if section not in {'default', 'kinematics', 'control', 'all'} | ({'urdf'} if on_request else set()):
            return dict(robot_id=robot, section=section, available=False,
                        reason='g2_kinematic_reference_does_not_supply_this_section')
        result = dict(robot_id=robot, robot_model_id=robot, section=section, available=True,
                      frame_id=FRAME, tcp_config_id=TCP, gripper_command_unit="rad",
                      gripper_open=-.785, gripper_closed=0., collision_check="not_available",
                      geometry_scope='Native robot joint reference; physical control limits come from the mounted robot USD. Gripper/scoop contact geometry is not calibrated.')
        result['robot_variant'] = Path(self.native_robot_config).stem
        note = embodiment.model_note(getattr(self.config, "robocoliseum", None))
        if note is not None:
            result['gripper_note'] = note
        if self.spec is not None:
            result['embodiment'] = dict(profile=self.spec.profile, display_name=self.spec.display_name,
                arm_dof=self.spec.arm_dof, arm_joint_names={side: list(names) for side, names in self.spec.arm_joints.items()},
                waist_joint_names=list(self.spec.waist_joints), waist_units=list(self.spec.waist_units),
                head_joint_names=list(self.spec.head_joints), mobile_base=self.spec.chassis,
                gripper_center_offset_local_m=list(self.spec.tool_offset_m), approach_axis_local=list(self.spec.approach_axis))
        if self._report.pinch_point or self._report.jaw_axis_report:
            result.update(motion_report.information(self._report))
        result['body_control'] = deepcopy(self.capabilities['body_control'])
        if self._chassis is not None:
            result['body_control']['base_odometry'] = self._chassis.odometry()
        rc = getattr(self.config, "robocoliseum", None)
        if getattr(rc, "s2_robot_notes_scope", "g2op") == "all" and self.native_robot_config == "G2_crsB_90d_wbc.json":
            from .embodiments.wbc import robot_note
            result['base_note'] = robot_note(rc)
        if isinstance(self.kinematics, VendorKinematics):
            result['native_control'] = deepcopy(self.kinematics.control_binding)
        result["ik_objective"] = getattr(self.kinematics, "objective", "injected_kinematic_model")
        if section in {'kinematics', 'all'} or not isinstance(self.kinematics, VendorKinematics):
            result['robot_model'] = deepcopy(self._model)
        if section in {'default', 'all'} and isinstance(self.kinematics, VendorKinematics):
            result["urdf"] = self.kinematics.native_urdf_path.read_text()
        if base_contract.information_enabled(self.config):  # robocoliseum.tcp_contract / urdf_on_request
            urdf = (self.kinematics.native_urdf_path.read_text()
                    if isinstance(self.kinematics, VendorKinematics) else None)
            result = base_contract.robot_information(self.config, section, result, urdf)
        return result

    def close(self):
        self._closed = True
        result = self.server.close() if self.server is not None else (self.bridge.close() or dict(server_exit_confirmed=True, reader_exit_confirmed=True))
        if self._capture is not None:
            self._capture.cleanup()
            self._capture = None
        return {**result, "native_process_exit_confirmed": None,
                "native_cleanup_owner": "case_runner", "stop_confirmed": None,
                "unacknowledged_action": bool(self.bridge.failure)}
