"""Official actor inputs and development evidence must never share a publication path."""
from copy import deepcopy
import asyncio
import sqlite3
from unittest.mock import patch
import json
from pathlib import Path
import tempfile
import unittest

from auriga.apps.gateway.workbench import Workbench
from auriga.runtime.harness import Harness
from auriga.core.config import Config
from auriga.core.observation_policy import (ACTOR_PROFILE, LEGACY_ACTOR_PROFILE, ACTOR_POLICY,
    DEVELOPMENT_TOOLS, actor_information_disclosure, actor_robot_state, actor_policy, require_actor_observation,
    reject_privileged, run_actor_policy)
from auriga.core.storage.store import Store
from auriga.runtime.tools.definitions import TOOLS
from test_harness import FixtureRobot


class ObservationPolicyTest(unittest.TestCase):
    def test_fail_closed_publication_history_and_derived_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "run", dict(run_id="policy", episode_id="ep", env_instance_id="env", env_generation=1))
            self.addCleanup(store.close)
            robot = FixtureRobot(directory)
            harness = Harness(store, robot, observation_profile=LEGACY_ACTOR_PROFILE, motion_review=False)
            initial = harness.start()
            before = len(store.records("observation"))
            for changes in ({"observation_profile": "rgb_proprio_calibrated_v1"}, {"camera_calibration": {}},
                            {"camera_pose_sample": {}}, {"robot_model": {}}, {"extra": {"native_usd_pose_diagnostic": {}}},
                            {"extra": [{"planning_diagnostics": [{"status": "native_failure"}]}]}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    harness.publish_observation({**robot.observe(), **changes})
            raw = robot.observe()
            raw["robot_state"]["arms"]["left"]["camera_poses"] = {}
            with self.assertRaises(ValueError):
                harness.publish_observation(raw)
            self.assertEqual(len(store.records("observation")), before)
            self.assertTrue(DEVELOPMENT_TOOLS.issubset(item["name"] for item in TOOLS))
            for name in DEVELOPMENT_TOOLS:
                with self.subTest(tool=name), self.assertRaisesRegex(ValueError, "tool_unavailable"):
                    harness.dispatch(name, {}, {})
            # A historical calibrated record must not be re-published, even if it exists on disk.
            historical = {**initial, "observation_id": "old-calibrated", "observation_profile": "rgb_proprio_calibrated_v1"}
            store.save("observation", "old-calibrated", historical)
            with self.assertRaisesRegex(ValueError, "actor_requires"):
                harness.dispatch("history_view_observation", {"observation_id": "old-calibrated"}, {})
            # Developer evidence can still be saved and explicitly read by the observer.
            ref = store.put_artifact(b'{"K":"development-only"}', "calibration", "application/json", "observer")
            self.assertIn(b"development-only", store.resolve_artifact(ref, allowed_scopes=("observer",))[1])
            with self.assertRaisesRegex(ValueError, "access_scope_denied"):
                store.resolve_artifact(ref)

    def test_native_proprioception_projection_and_clean_session_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = FixtureRobot(directory)
            state = robot.observe()["robot_state"]
            arm = state["arms"]["left"]
            arm.update(joint_names=["joint1"], qdot_rad_s=[17.0], gripper=dict(
                joint_names=["finger"], position_m=[0.123456], position_source_kind="measurement",
                command_normalized=.25, command_source_kind="command", goal_normalized=.25,
                goal_source_kind="command", contact_feedback=None, contact_feedback_reason="unavailable"))
            original = deepcopy(state)
            projected = actor_robot_state(state, LEGACY_ACTOR_PROFILE)["arms"]["left"]
            self.assertEqual(projected["q_rad"], arm["q_rad"])
            self.assertEqual(projected["ee_pose"], arm["ee_pose"])
            self.assertNotIn("qdot_rad_s", projected)
            self.assertNotIn("joint_names", projected)
            self.assertNotIn("position_m", projected["gripper"])
            self.assertEqual(projected["gripper"]["command_normalized"], .25)
            self.assertEqual(state, original)
            arm["unexpected_scene_measurement"] = 1
            with self.assertRaisesRegex(ValueError, "non_actor"):
                actor_robot_state(state)
            path = Path(directory) / "forbidden-run"
            with self.assertRaisesRegex(ValueError, "actor_requires"):
                Workbench(path, observation_profile="unknown_profile")
            self.assertFalse(path.exists())
            path.mkdir()
            (path / "manifest.json").write_text(json.dumps({"observation_profile": ACTOR_PROFILE}))
            with self.assertRaisesRegex(ValueError, "clean_actor_history"):
                Workbench(path, resume=True)

    def test_calibration_is_permitted_without_object_or_contact_truth(self):
        public = dict(observation_profile=ACTOR_PROFILE,
                      camera_calibration={"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                      camera_pose_sample={"cameras": {"wrist": {"T_world_camera": []}}},
                      robot_model={"joints": []})
        require_actor_observation(public, ACTOR_PROFILE)
        self.assertEqual(actor_policy(), ACTOR_POLICY)
        with self.assertRaisesRegex(ValueError, "matching_observation_profile"):
            require_actor_observation(public, LEGACY_ACTOR_PROFILE)
        for field in ("object_poses", "depth", "contact_forces", "evaluator_state", "native_usd_pose_diagnostic"):
            for profile in (ACTOR_PROFILE, LEGACY_ACTOR_PROFILE):
                with self.subTest(field=field, profile=profile), self.assertRaises(ValueError):
                    reject_privileged({"nested": [{field: {}}]}, profile)
        with self.assertRaises(ValueError):
            require_actor_observation({**public, "observation_profile": LEGACY_ACTOR_PROFILE})

    def test_calibrated_proprioception_keeps_fk_inputs_but_not_contacts(self):
        with tempfile.TemporaryDirectory() as directory:
            state = FixtureRobot(directory).observe()["robot_state"]
            state["arms"]["left"].update(joint_names=["joint1"], qdot_rad_s=[0.2],
                gripper=dict(joint_names=["finger"], position_m=[0.02],
                             position_source_kind="measurement", contact_feedback=None))
            projected = actor_robot_state(state, ACTOR_PROFILE)["arms"]["left"]
            self.assertEqual(projected["joint_names"], ["joint1"])
            self.assertEqual(projected["gripper"]["position_m"], [0.02])
            self.assertNotIn("contact_feedback", projected["gripper"])
            state["arms"]["left"]["gripper"]["contact_feedback"] = {"object": "hidden"}
            with self.assertRaisesRegex(ValueError, "contact_truth"):
                actor_robot_state(state, ACTOR_PROFILE)

    def test_mobile_manipulator_state_keeps_base_torso_and_jaw_opening(self):
        # A single-arm mobile manipulator (RoboCasa PandaOmron) maps its arm to the right slot.
        state = {"arms": {"right": {"source_kind": "measurement",
                  "ee_pose": {"position_m": [1, 2, 3], "quaternion_xyzw": [0, 0, 0, 1], "frame_id": "f",
                              "tcp_config_id": "t", "source_kind": "measurement"},
                  "gripper": {"opening_m": 0.04, "opening_source_kind": "measurement", "contact_feedback": None,
                              "contact_feedback_reason": "no contact sensor exposed"}}},
                 "mobile_base": {"position_m": [0.5, -1.0, 0.0], "quaternion_xyzw": [0, 0, 0.6, 0.8], "frame_id": "f",
                                 "source_kind": "measurement"},
                 "torso": {"height_m": 0.12, "joint_names": ["mobilebase0_joint_torso_height"],
                           "source_kind": "measurement"},
                 "frame_id": "f", "tcp_config_id": "t", "sim_step": 7, "step_domain": "robocasa_control_step"}
        original = deepcopy(state)
        legacy = actor_robot_state(state, LEGACY_ACTOR_PROFILE)
        self.assertEqual(legacy["mobile_base"], state["mobile_base"])
        self.assertEqual(legacy["torso"], {"height_m": 0.12, "source_kind": "measurement"})
        self.assertEqual(legacy["arms"]["right"]["gripper"], {"opening_m": 0.04, "opening_source_kind": "measurement"})
        self.assertEqual(actor_robot_state(state, ACTOR_PROFILE)["torso"]["joint_names"], ["mobilebase0_joint_torso_height"])
        self.assertEqual(state, original)
        without = {key: value for key, value in state.items() if key not in ("mobile_base", "torso")}
        self.assertNotIn("mobile_base", actor_robot_state(without, LEGACY_ACTOR_PROFILE))  # fixed-base robots omit it
        for change, error in (
                (lambda s: s["mobile_base"].update(object_id="counter"), "non_actor_robot_state_field"),
                (lambda s: s["mobile_base"].update(quaternion_xyzw=[0, 0, 1]), "invalid_quaternion_xyzw"),
                (lambda s: s["mobile_base"].update(position_m=[0, 0, float("nan")]), "invalid_position_m"),
                (lambda s: s["mobile_base"].update(scene_graph={}), "privileged_data_not_permitted"),
                (lambda s: s["torso"].update(height_m=None), "invalid_torso_height_m"),
                (lambda s: s["torso"].update(height_m=True), "invalid_torso_height_m"),
                (lambda s: s["torso"].update(lift_target_m=0.2), "non_actor_robot_state_field"),
                (lambda s: s["arms"]["right"]["gripper"].update(opening_m=-0.001), "invalid_gripper_opening_m"),
                (lambda s: s["arms"]["right"]["gripper"].update(opening_m=float("inf")), "invalid_gripper_opening_m"),
                (lambda s: s["arms"]["right"]["gripper"].update(opening_m="0.04"), "invalid_gripper_opening_m"),
                (lambda s: s["arms"]["right"]["gripper"].update(contact_feedback={"object": "mug"}), "contact_truth"),
                (lambda s: s["arms"].update(base=s["arms"]["right"]), "invalid_actor_robot_arms")):
            broken = deepcopy(state)
            change(broken)
            for profile in (LEGACY_ACTOR_PROFILE, ACTOR_PROFILE):
                with self.subTest(error=error, profile=profile), self.assertRaisesRegex(ValueError, error):
                    actor_robot_state(broken, profile)

    def test_run_policy_names_what_a_backend_s_declared_queries_disclose(self):
        from auriga.robot.backends.factory import backend_class
        declared = backend_class("robocasa").query_disclosure            # the RoboCasa backend's declaration
        parity = dict(environment="robocasa", backend_queries=["back_project_batch", "query_world_map", "preview_stages",
                                                               "success_criteria", "task_progress", "lift_masks"])
        self.assertEqual(run_actor_policy(LEGACY_ACTOR_PROFILE, parity, declared),
                         "robocasa-rgb-proprio-world-map-privileged-task-predicates-v1")      # the v1 label
        self.assertEqual(actor_information_disclosure(parity, declared),
                         dict(privileged_task_queries=["success_criteria", "task_progress"],
                              world_map_queries=["back_project_batch", "query_world_map"]))
        plain = dict(environment="robocasa", backend_queries=["preview_stages"])
        self.assertEqual(run_actor_policy(LEGACY_ACTOR_PROFILE, plain, declared), "robocasa-rgb-proprio-no-task-truth-v1")
        self.assertEqual(run_actor_policy(ACTOR_PROFILE, plain, declared),
                         "robocasa-calibrated-rgb-proprio-no-task-truth-v1")
        # A query the backend does not declare as disclosing discloses nothing more: core names no backend's queries.
        self.assertEqual(run_actor_policy(LEGACY_ACTOR_PROFILE, parity), "robocasa-rgb-proprio-no-task-truth-v1")
        with self.assertRaisesRegex(ValueError, "unknown_query_disclosure:score"):
            actor_information_disclosure(parity, {"task_progress": "score"})
        # Backends without an environment and declared queries (RoboDojo, fixtures) keep the profile's policy.
        for capabilities in (None, {}, {"backend": "robodojo_curobo"}, dict(environment="robodojo")):
            with self.subTest(capabilities=capabilities):
                self.assertIsNone(actor_information_disclosure(capabilities, declared))
                self.assertEqual(run_actor_policy(ACTOR_PROFILE, capabilities, declared), ACTOR_POLICY)
        with self.assertRaisesRegex(ValueError, "actor_requires_supported_observation_profile"):
            run_actor_policy("raw_simulator", parity, declared)

    def test_gateway_filters_controls_and_owns_shared_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = Path(directory) / "memory"
            with patch("auriga.core.config.LOCAL_CONFIG_PATH", Path(directory) / "absent.local.json"):
                config = Config.load(environ={}, overrides={"features": {"grasp_memory_dir": str(memory)}})
                workbench = Workbench(Path(directory) / "calibrated", robot=FixtureRobot(directory), config=config)
                try:
                    self.assertEqual(workbench.observation_profile, ACTOR_PROFILE)
                    names = {tool["name"] for tool in workbench.actor_tools()}
                    self.assertIn("geometry_query", names)
                    self.assertIn("robot_action", names)
                    self.assertIn("operation_memory", names)
                    self.assertFalse({"robot_preview_motion", "grasp_memory", "skill_run", "manipulation_run"} & names)
                    self.assertFalse(any(name.startswith("scene_") for name in names))
                    self.assertNotIn("operation_verify", names)
                    self.assertNotIn("vision_review", names)
                    self.assertEqual(workbench.grasp_memory_store.root, memory)
                    shared = workbench.grasp_memory_store
                finally:
                    asyncio.run(workbench.close())
                with self.assertRaises(sqlite3.ProgrammingError):
                    shared.db.execute("SELECT 1")
                for profile in (ACTOR_PROFILE, LEGACY_ACTOR_PROFILE):
                    control = Workbench(Path(directory) / profile, robot=FixtureRobot(directory), config=config,
                                        observation_profile=profile, motion_review=False)
                    try:
                        names = {tool["name"] for tool in control.actor_tools()}
                        self.assertNotIn("robot_preview_motion", names)
                        self.assertEqual("robot_action" in names, profile == ACTOR_PROFILE)
                        self.assertIn("operation_memory", names)
                        self.assertFalse({"skill_run", "manipulation_run", "grasp_memory"} & names)
                        self.assertFalse(any(name.startswith("scene_") for name in names))
                        self.assertEqual("geometry_query" in names, profile == ACTOR_PROFILE)
                        self.assertEqual(control.grasp_memory_store.root, memory)
                        self.assertIs(control.harness.operation_memory.shared_store, control.grasp_memory_store)
                        shared = control.grasp_memory_store
                    finally:
                        asyncio.run(control.close())
                    with self.assertRaises(sqlite3.ProgrammingError):
                        shared.db.execute("SELECT 1")

    def test_calibrated_harness_publishes_exact_camera_and_model_closure(self):
        from auriga.robot.model.geometry import GeometryTools
        from auriga.perception.scene.store import SceneStore
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = dict(run_id="calibrated", episode_id="ep", env_instance_id="env", env_generation=1)
            store, scene_artifacts = Store(root/"run", identity), Store(root/"scene-artifacts", identity)
            self.addCleanup(store.close)
            self.addCleanup(scene_artifacts.close)
            robot = FixtureRobot(directory)
            harness = Harness(store, robot, observation_profile=ACTOR_PROFILE, motion_review=False)
            harness.scene_artifacts = scene_artifacts
            harness.scene = SceneStore(root/"separate-scene", scene_artifacts.resolve_artifact, scene_artifacts.put_artifact)
            raw = robot.observe()
            raw["cameras"][0]["frame_id"] = "frame-calibrated"
            raw["robot_state"].update(sim_step=0, step_domain=raw["step_domain"])
            matrix = [[1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,1.,0.], [0.,0.,0.,1.]]
            camera_pose = deepcopy(matrix)
            camera_pose[0][3] = 0.2
            intrinsic = [[100.,0.,0.5], [0.,100.,0.5], [0.,0.,1.]]
            raw.update(observation_profile=ACTOR_PROFILE,
                camera_calibration=dict(reference_frame_id="env_origin", cameras={"fixture_camera": dict(
                    K=intrinsic, distortion={"model":"opencv", "coefficients":[]}, image_size=[1,1],
                    T_link_camera=matrix)}),
                camera_pose_sample=dict(reference_frame_id="env_origin", sim_step=0, step_domain=raw["step_domain"],
                    cameras={"fixture_camera": dict(T_world_camera=camera_pose, frame_id="frame-calibrated", source_kind="measurement")}),
                robot_model=dict(base_link="base", joints=[], source_kind="public_robot_model"))
            bundle = harness.publish_observation(raw)
            metadata = json.loads(harness.observation_content(bundle, {}, detail="full")[0]["text"])
            self.assertEqual(metadata["camera_calibration"], raw["camera_calibration"])
            self.assertEqual(metadata["camera_pose_sample"], raw["camera_pose_sample"])
            frame = bundle["cameras"][0]
            for ref in (frame["rgb_ref"], frame["calibration_ref"], frame["pose_sample_ref"],
                        bundle["robot_model_ref"], bundle["robot_state_ref"]):
                self.assertEqual(store.resolve_artifact(ref)[1], scene_artifacts.resolve_artifact(ref)[1])
            self.assertEqual(json.loads(store.resolve_artifact(bundle["robot_model_ref"])[1]), raw["robot_model"])
            camera = GeometryTools(harness.scene).camera(identity, bundle["observation_id"], "fixture_camera")
            self.assertEqual(camera["K"].tolist(), intrinsic)
            self.assertEqual(camera["T"].tolist(), camera_pose)
            with self.assertRaisesRegex(ValueError, "missing_geometry"):
                harness.publish_observation({**robot.observe(), "observation_profile": ACTOR_PROFILE})

    def test_native_capability_contact_unavailable_is_not_contact_truth(self):
        for profile in (ACTOR_PROFILE, LEGACY_ACTOR_PROFILE):
            capabilities = dict(observation_profile=profile, gripper_semantics=dict(
                command="normalized last command", contact_feedback="unavailable"))
            require_actor_observation(capabilities, profile)
            for feedback in ({"contacts": []}, "measured", False, 0, []):
                with self.subTest(profile=profile, feedback=feedback), self.assertRaisesRegex(ValueError, "contact_truth"):
                    require_actor_observation({**capabilities, "gripper_semantics": {"contact_feedback": feedback}}, profile)


class EvaluatorFieldPolicyTest(unittest.TestCase):
    """The compliant condition's evaluator-field list, its recursive check and the profile lookup."""

    def test_the_list_names_every_evaluator_output_the_specs_name(self):
        from auriga.core.observation_policy import EVALUATOR_FIELDS
        self.assertEqual(EVALUATOR_FIELDS, {"task_progress", "success", "task_success", "success_criteria",
                                            "terminated", "robocasa_terminated", "first_success_step",
                                            "success_step", "native_success", "success_semantics", "reward"})

    def test_any_key_at_any_depth_is_found_and_values_are_never_fields(self):
        from auriga.core.observation_policy import (EVALUATOR_FIELD_ERROR, evaluator_field_path,
                                                    reject_evaluator_fields)
        clean = {"status": "stopped", "reason": "native_success", "stages": [{"reason": "success"}],
                 "primitive_result": {"rows": [{"label": "task_progress"}]}, "notes": ("success", "reward")}
        self.assertIsNone(evaluator_field_path(clean))
        self.assertIsNone(reject_evaluator_fields(clean))
        cases = (({"success": False}, ("success",)),
                 ({"a": {"b": [{"c": 1}, {"terminated": None}]}}, ("a", "b", 1, "terminated")),
                 ({"rows": [[{"first_success_step": 3}]]}, ("rows", 0, 0, "first_success_step")),
                 ([{"x": 1}, {"reward": 0.5}], (1, "reward")),
                 ({"primitive_result": {"task_progress": {}}}, ("primitive_result", "task_progress")))
        for value, path in cases:
            with self.subTest(path=path):
                self.assertEqual(evaluator_field_path(value), path)
                with self.assertRaisesRegex(ValueError, f"^{EVALUATOR_FIELD_ERROR}$"):
                    reject_evaluator_fields(value)
        # A narrower list checks only its own keys; the shared error names no field.
        self.assertIsNone(evaluator_field_path({"success": True}, frozenset({"reward"})))
        self.assertNotIn("success", EVALUATOR_FIELD_ERROR)

    def test_only_a_declared_compliance_profile_is_a_profile(self):
        from types import SimpleNamespace
        from auriga.core.observation_policy import compliance_profile
        self.assertIsNone(compliance_profile(Config()))
        self.assertIsNone(compliance_profile(object()))
        self.assertIsNone(compliance_profile(SimpleNamespace(robocasa=SimpleNamespace(compliance="none"))))
        self.assertIsNone(compliance_profile(SimpleNamespace(robocasa=SimpleNamespace(compliance="other"))))
        # A stand-in section: the compliant configuration itself must satisfy the profile's full validator.
        compliant = SimpleNamespace(robocasa=SimpleNamespace(compliance="policy_observations_v2"))
        self.assertEqual(compliance_profile(compliant), "policy_observations_v2")
