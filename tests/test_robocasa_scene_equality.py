"""The pure parts of the scene-equality check (auriga/apps/replay/robocasa_scene_equality.py) on the CPU: the step
specification, the scene and physics fingerprints and their normalisation on a fake kitchen, the per-trial comparison
(scene fingerprints, env.rng before the reset and after the steps, the physics after the steps, steps, success; the
numpy global state and the exact simulation bytes reported only, the numpy differences listed), and that the worker
path's command line is the official condition's. The simulator runs are for the GPU host."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from auriga.apps.replay import robocasa_scene_equality as check
from auriga.robot.backends.robocasa.backend import RobotBackend
from test_config import robocasa_file


def states(env=1, numpy=1):
    return {"env_rng": {"bit_generator": "PCG64", "state": {"state": str(env), "inc": "3"}, "has_uint32": 0, "uinteger": 0},
            "numpy_global": {"bit_generator": "MT19937", "state": {"key": [numpy] * 624, "pos": 624}, "has_gauss": 0,
                             "gauss": 0.0},
            "python_random": [3, [1] * 625, None]}


def physics(qpos=0.25, exact="e" * 64):
    return dict(state={"act": [], "qpos": [qpos], "qvel": [0.0], "time": 1.5}, exact_sha256=exact)


def trial(index, fingerprint=None, before=None, after=None, steps=5, success=False, physics_after=None):
    return dict(trial_index=index, steps=steps, success=success, fingerprint=fingerprint or {"lang": "x", "qpos": [0.0]},
                rng_before_reset=before or states(index), rng_after_steps=after or states(index + 10),
                physics_after_steps=physics_after or physics())


class StepSpecificationTests(unittest.TestCase):
    def test_entries_are_counts_or_the_horizon(self):
        self.assertEqual(check.parse_steps("0,5,H,20"), [0, 5, "H", 20])
        self.assertEqual((check.step_limit("H", 900), check.step_limit(20, 900), check.step_limit(2000, 900)),
                         (900, 20, 900))
        for spec in ("", "5,-1", "h", "1.5"):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "invalid_step_specification"):
                check.parse_steps(spec)


class FingerprintTests(unittest.TestCase):
    def test_normalisation_rounds_relativises_and_orders(self):
        value = {"b": -0.00001, "a": np.array([1.234567, 2.0]), "path": "/data/assets/objects/objaverse/apple/model.xml",
                 "other": "/x/y/z/w/v/u.xml", "flag": True, "none": None, "object": object()}
        self.assertEqual(json.dumps(check.normalise(value)),
                         json.dumps({"a": [1.2346, 2.0], "b": 0.0, "flag": True, "none": None, "object": "object",
                                     "other": "z/w/v/u.xml", "path": "objects/objaverse/apple/model.xml"}))

    def test_the_fingerprint_of_a_fake_kitchen(self):
        class Data:
            qpos, qvel = np.array([0.1, 0.123456, -0.00001]), np.zeros(3)

            @staticmethod
            def get_joint_qpos(name):
                return np.array([0.5, 0.25, 0.9, 1.0, 0.0, 0.0, 0.0]) if name == "obj_joint" else None
        env = SimpleNamespace(
            get_ep_meta=lambda: {"lang": "Open the drawer.", "layout_id": 3, "style_id": 7, "fixture_refs": {"drawer": "d1"},
                                 "object_cfgs": [{"name": "obj", "info": {"mjcf_path": "/a/b/objects/x/model.xml"}}],
                                 "cam_configs": {}, "init_robot_base_pos": [1.000001, 2, 0], "init_robot_base_ori": [0, 0, 1.5]},
            objects={"obj": SimpleNamespace(joints=["obj_joint"])}, sim=SimpleNamespace(data=Data()),
            model=SimpleNamespace(get_xml=lambda: '<mujoco><geom name="g" rgba="0.1 0.2 0.3 1"/></mujoco>'))
        fingerprint = check.scene_fingerprint(env)
        self.assertEqual((fingerprint["lang"], fingerprint["layout_id"], fingerprint["object_cfgs"][0]["info"]["mjcf_path"],
                          fingerprint["init_robot_base_pos"], fingerprint["qpos"], fingerprint["object_poses"]["obj"][:3]),
                         ("Open the drawer.", 3, "objects/x/model.xml", [1.0, 2, 0], [0.1, 0.1235, 0.0], [0.5, 0.25, 0.9]))
        recoloured = SimpleNamespace(**{**env.__dict__, "model": SimpleNamespace(
            get_xml=lambda: '<mujoco><geom name="g" rgba="0.9 0.9 0.9 1"/></mujoco>')})
        self.assertEqual(check.scene_fingerprint(recoloured), fingerprint)    # rgba (numpy global draws) is excluded

    def test_the_physics_fingerprint_after_the_steps(self):
        data = SimpleNamespace(time=2.000004, qpos=np.array([0.1, 0.123456]), qvel=np.array([-0.00001, 3.0]),
                               act=np.zeros(0))
        value = check.physics_fingerprint(SimpleNamespace(sim=SimpleNamespace(data=data)))
        self.assertEqual(value["state"], {"act": [], "qpos": [0.1, 0.1235], "qvel": [0.0, 3.0], "time": 2.0})
        moved = SimpleNamespace(**{**data.__dict__, "qvel": np.array([-0.00002, 3.0])})
        other = check.physics_fingerprint(SimpleNamespace(sim=SimpleNamespace(data=moved)))
        # Rounded states agree; the exact bytes tell the two apart (reported, not compared).
        self.assertEqual(other["state"], value["state"])
        self.assertNotEqual(other["exact_sha256"], value["exact_sha256"])


class ComparisonTests(unittest.TestCase):
    def test_equal_trials_and_each_kind_of_difference(self):
        reference = dict(task="CloseFridge", split="pretrain", seed=7, trials=[trial(0), trial(1), trial(2)])
        self.assertTrue(check.compare_trials(reference, dict(trials=[trial(0), trial(1), trial(2)]))["equal"])
        candidate = dict(trials=[trial(0, fingerprint={"lang": "x", "qpos": [0.5]}), trial(1, after=states(99)),
                                 trial(2, before=states(2, numpy=7), after=states(12, numpy=8))])
        result = check.compare_trials(reference, candidate)
        self.assertEqual((result["equal"], result["unequal_trials"]), (False, [0, 1]))
        first, second, third = result["rows"]
        self.assertEqual((first["checks"]["fingerprint"], first["first_difference"]), (False, "$.qpos[0]"))
        self.assertEqual((second["checks"]["env_rng_after_steps"], second["checks"]["fingerprint"]), (False, True))
        # The numpy global state is reported and listed, never decisive.
        self.assertEqual((third["equal"], third["numpy_global_before_reset_equal"], third["numpy_global_after_steps_equal"]),
                         (True, False, False))
        self.assertEqual(result["numpy_global_unequal_trials"], [2])
        for change, check_name in (({"steps": 6}, "steps"), ({"success": True}, "success")):
            row = check.compare_trials(reference, dict(trials=[dict(trial(0), **change), trial(1), trial(2)]))["rows"][0]
            self.assertFalse(row["checks"][check_name])

    def test_the_physics_after_the_steps_decides_and_the_exact_bytes_are_reported(self):
        reference = dict(task="CloseFridge", trials=[trial(0), trial(1)])
        moved = check.compare_trials(reference, dict(trials=[trial(0, physics_after=physics(qpos=0.2501)), trial(1)]))
        row = moved["rows"][0]
        self.assertEqual((moved["equal"], row["checks"]["physics_after_steps"], row["checks"]["fingerprint"],
                          row["physics_first_difference"]), (False, False, True, "$.qpos[0]"))
        bytes_only = check.compare_trials(reference, dict(trials=[trial(0, physics_after=physics(exact="f" * 64)),
                                                                  trial(1)]))
        self.assertEqual((bytes_only["equal"], bytes_only["rows"][0]["physics_exact_equal"]), (True, False))
        self.assertTrue(check.compare_trials(reference, dict(trials=[trial(0), trial(1)]))["rows"][0]["physics_exact_equal"])
        # A trial record without the physics never passes.
        missing = dict(trial(0))
        missing.pop("physics_after_steps")
        self.assertFalse(check.compare_trials(dict(reference, trials=[missing]), dict(trials=[missing]))["equal"])

    def test_missing_or_failed_trials_and_the_independent_trial_0(self):
        reference = dict(task="CloseFridge", trials=[trial(0), trial(1)])
        result = check.compare_trials(reference, dict(trials=[trial(0), dict(trial_index=1, error="trial process exited 1")]))
        self.assertEqual((result["equal"], result["rows"][1]["status"], result["rows"][1]["worker_error"]),
                         (False, "missing_or_failed", "trial process exited 1"))
        independent = dict(fingerprint=trial(0)["fingerprint"])
        result = check.compare_trials(reference, dict(trials=[trial(0), trial(1)]), independent)
        self.assertEqual(result["independent_trial0"], {"equal": True, "first_difference": None, "error": None})
        different = check.compare_trials(reference, dict(trials=[trial(0), trial(1)]),
                                         dict(fingerprint={"lang": "y", "qpos": [0.0]}))["independent_trial0"]
        self.assertEqual((different["equal"], different["first_difference"]), (False, "$.lang"))


class WorkerCommandTests(unittest.TestCase):
    def test_the_worker_path_runs_the_official_conditions_command_line(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        snapshot = str(root / "t0" / "trial_rng_snapshot.json")
        config = robocasa_file("robocasa-official.json", root).with_overrides(
            {"run": {"task": "CloseFridge", "seed": 7, "trial_index": 1, "inherited_artifact": snapshot,
                     "inherited_artifact_sha256": "a" * 64}})
        backend = RobotBackend(config=config, run_dir=root / "worker", gpu_id=3)
        expected = backend.command()[backend.command().index("-m") + 2:]
        argv = check.worker_argv("CloseFridge", "pretrain", 7, str(root / "worker"), trial_index=1, snapshot_in=snapshot,
                                 snapshot_in_sha256="a" * 64, gpu=3)

        def flags(items):
            result, index = {}, 0
            while index < len(items):
                if index + 1 < len(items) and not items[index + 1].startswith("--"):
                    result[items[index]] = items[index + 1]
                    index += 2
                else:
                    result[items[index]] = True
                    index += 1
            return result
        self.assertEqual(flags(argv), flags([str(item) for item in expected]))
        independent = check.worker_argv("CloseFridge", "pretrain", 7, "run", trial_index=0, protocol="independent")
        self.assertFalse([item for item in independent if item.startswith("--trial")])


if __name__ == "__main__":
    unittest.main()
