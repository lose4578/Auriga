"""Workbench start path for the W4 switches: task text, budget line and developer instructions."""
import asyncio
from pathlib import Path
import tempfile
import unittest

from auriga.apps.gateway.workbench import Workbench
from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import request


class _Reached(Exception):
    pass


class W4WorkbenchTests(unittest.TestCase):
    def start(self, robocoliseum, task="g2op_manip_sorting_packages"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'run': {'task': task, 'benchmark': True, 'run_dir': str(root / 'run')},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'self_briefing': False, 'object_table': False, 'scene3d': False,
                         'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        payload = request()
        payload['params']['prompt'] = 'Sort packages'
        bridge = Bridge(); bridge.connect(); bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=root / 'robot', bridge=bridge, kinematics=Kinematics())
        self.addCleanup(backend.close)
        workbench = Workbench(root / 'run', robot=backend, config=config)
        self.addCleanup(workbench.store.close)
        captured = {}

        def session_start(tools, instructions, *rest):
            captured['instructions'] = instructions
            raise _Reached()
        workbench.session.start = session_start
        with self.assertRaises(_Reached):
            asyncio.run(workbench.start("", benchmark=True))
        records = [record for record in workbench.store.records("configuration") if "prompt" in record]
        self.assertEqual(len(records), 1)
        return records[0], captured['instructions']

    def test_off_adds_nothing(self):
        record, instructions = self.start({})
        self.assertNotIn("Official evaluator semantics", record["prompt"])
        self.assertNotIn("stage_budget", record["prompt"])
        self.assertNotIn("evaluator_semantics_notes", record)
        self.assertNotIn("Native step budget", instructions)

    def test_on_adds_notes_budget_block_and_instructions_without_breaking_task_notes(self):
        record, instructions = self.start({'evaluator_semantics_notes': True, 'stage_budget': 'official_step_limits',
                                           'stage_step_limits': '[600,300,900,900,900]'})
        prompt = record["prompt"]
        self.assertIn("Official evaluator semantics", prompt)
        self.assertIn("A VLM-judged stage", prompt)  # manip family
        self.assertNotIn("vlm.py", prompt)  # citations are not sent
        self.assertNotIn("onfloor.py", prompt)
        self.assertIn('"stage_step_limits":[600,300,900,900,900]', prompt)
        self.assertTrue(record["evaluator_semantics_notes"]["delivered"])
        self.assertEqual(record["task_notes_config"]["default_enabled"], False)  # task-notes record intact
        self.assertIn("Native step budget", instructions)

    def test_g2_liftup_switch_reaches_the_task_text(self):
        off, _ = self.start({'evaluator_semantics_notes': True, 'w34_profile': 'v4a'}, task="g2op_manip_bimanual_hold_pot")
        on, _ = self.start({'evaluator_semantics_notes': True, 'w34_profile': 'v4a', 'evaluator_notes_g2_liftup': True},
                           task="g2op_manip_bimanual_hold_pot")
        self.assertIn("(default 0.05 m)", off["prompt"])
        self.assertNotIn("(default 0.05 m)", on["prompt"])
        self.assertIn("sets 0.1 m", on["prompt"])
        self.assertEqual(off["prompt"].replace("(default 0.05 m) above", "above"),
                         on["prompt"].replace("; every G2 manip problem that uses LiftUp sets 0.1 m. No gripper",
                                              "; no gripper"))

    def test_uncovered_family_gets_no_notes(self):
        record, _ = self.start({'evaluator_semantics_notes': True}, task="g2op_crsemb_hang_cups_on_cup_tree")
        self.assertNotIn("Official evaluator semantics", record["prompt"])
        self.assertFalse(record["evaluator_semantics_notes"]["delivered"])


if __name__ == "__main__":
    unittest.main()
