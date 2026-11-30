"""Private native pause diagnostics never alter pause/resume semantics."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from auriga.apps.robocoliseum.native_diagnostics import install_pause_diagnostics, read_gripper_limits


class PauseAuditTests(unittest.TestCase):
    def exercise(self, *, move_time=False, unknown=False):
        calls = []
        class Core:
            def __init__(self):
                self.ui_builder = SimpleNamespace(my_world=SimpleNamespace(current_time=3.))
                self.physics_paused = False
            def pause_physics(self):
                calls.append("pause")
                self.physics_paused = True
                return "paused-result"
            def resume_physics(self):
                calls.append("resume")
                self.physics_paused = False
                self.ui_builder.my_world.current_time += 1  # Happens after audit sampling.
                return "resumed-result"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"diagnostics.jsonl"
            install_pause_diagnostics(SimpleNamespace(APICore=Core), path)
            api = Core()
            self.assertEqual(api.pause_physics(), "paused-result")
            if move_time:
                api.ui_builder.my_world.current_time += .25
            if unknown:
                api.physics_paused = None
            self.assertEqual(api.resume_physics(), "resumed-result")
            result = json.loads(path.read_text())
        self.assertEqual(calls, ["pause", "resume"])
        self.assertFalse(result["policy_payload_modified"])
        return result

    def test_real_pause_interval_is_checked_before_resumption(self):
        result = self.exercise()
        self.assertEqual(result["simulation_time_delta_s"], 0.)
        self.assertTrue(result["passed"])

    def test_advancing_physics_is_not_declared_paused(self):
        result = self.exercise(move_time=True)
        self.assertEqual(result["simulation_time_delta_s"], .25)
        self.assertFalse(result["passed"])

    def test_missing_pause_state_remains_unknown(self):
        result = self.exercise(unknown=True)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["passed"])

    def test_gripper_readback_uses_actual_api_core_articulation_owner(self):
        import numpy as np
        articulation = SimpleNamespace(dof_names=["idx41_gripper_l_outer_joint1"],
            dof_properties=np.asarray([(0., .45)], dtype=[("lower", float), ("upper", float)]),
            get_joint_positions=lambda: np.asarray([.2]))
        api = SimpleNamespace(_get_articulation=lambda: articulation, robot_interface=SimpleNamespace())
        result = read_gripper_limits(api)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["joints"]["idx41_gripper_l_outer_joint1"]["upper_rad"], .45)


if __name__ == "__main__":
    unittest.main()
