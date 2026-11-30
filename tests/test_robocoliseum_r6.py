"""Season II round 6 switch (default off): hang_thread_protocol, the cup-tree threading and 3D release protocol."""
import json
import re
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import task_mechanism_notes
from test_robocoliseum_r2 import HANG, POUR, TRASH, COIN
import test_robocoliseum_r2 as r2
from test_robocoliseum_season2_r1_texts import genie36_roots

PROTOCOL = task_mechanism_notes.HANG_THREAD_PROTOCOL
# The F arm (round 7) text switches on top of the r5 workbench base.
F_TEXTS = dict(hang_grasp_hint=True, task_mechanism_notes_version="v5", evaluator_notes_season2_version="v3")


class ConfigTests(unittest.TestCase):
    def test_default_off_and_settable(self):
        self.assertIs(Config().robocoliseum.hang_thread_protocol, False)
        self.assertIs(Config.from_dict({"robocoliseum": {"hang_thread_protocol": True}}).robocoliseum
                      .hang_thread_protocol, True)


class TextTests(unittest.TestCase):
    def test_only_the_g2_omnipicker_hang_task_gets_it(self):
        self.assertEqual(task_mechanism_notes.hang_thread_protocol_text(HANG), PROTOCOL)
        for task in (TRASH, POUR, COIN, "g2op_manip_x", "g1op_crsemb_hang_cups_on_cup_tree",
                     "g2op_crsemb_hang_cups_on_cup_tree_x", None, 3):
            self.assertEqual(task_mechanism_notes.hang_thread_protocol_text(task), "")

    def test_protocol_content(self):
        for phrase in ("a guide, not a checked rule", "loose rigid body of about 4.8 kg", "12 mm thick",
                       "within about 25 degrees of perpendicular to the branch", "establish the threading in 3D",
                       "single camera view", "depth_query depth_points", "geometry_query project_points",
                       "stops short of its target", "open fully", "about step 510 of the 750-step stage"):
            self.assertIn(phrase, PROTOCOL)
        # Only tools that exist; no instance-specific layout (tree yaw, cup id) and no simulator state.
        self.assertNotRegex(PROTOCOL, r"benchmark_cup|instance|yaw of the tree|\bz ?=|0\.9\d\d")
        self.assertNotIn("never touch", PROTOCOL)

    @unittest.skipUnless(genie36_roots()[1], "needs the Genie 3.6 assets-v36 tree (AURIGA_GENIE36_ASSETS)")
    def test_asset_facts(self):
        _, assets = genie36_roots()
        holder = (assets / "objects/benchmark/cup_holder/benchmark_cup_holder_000/Aligned.usda").read_text()
        self.assertIn("PhysicsRigidBodyAPI", holder)
        self.assertNotRegex(holder, r"kinematicEnabled\s*=\s*1|kinematicEnabled\s*=\s*true")
        mass = float(re.search(r"physics:mass\s*=\s*([0-9.]+)", holder).group(1))
        self.assertAlmostEqual(mass, 4.79, delta=0.05)
        for cup in ("116", "117", "118"):
            self.assertTrue((assets / f"objects/benchmark/cup/benchmark_cup_{cup}/Aligned.usda").is_file(), cup)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_hang_timing_facts(self):
        package, _ = genie36_roots()
        tasks = package / "benchmark/config/llm_task/hang_cups_on_cup_tree_g2_omnipicker"
        for path in sorted(tasks.glob("*/problems.json")):
            (problem,) = json.loads(path.read_text()).values()
            hang = problem["Acts"][0]["ActionList"][1]["ActionSetWaitAny"]
            self.assertIn({"StepOut": 750}, hang, path)
            (spec,) = [item["Hang"] for item in hang if "Hang" in item]
            self.assertEqual(spec.split("|")[2:], ["8", "0.01"], path)
        # 8 consecutive checks every 30 steps: a release after about step 510 cannot complete a run.
        self.assertLessEqual(510 + 8 * 30, 750)


class WorkbenchTests(unittest.TestCase):
    start = r2.WorkbenchTests.start
    BASE = dict(r2.WorkbenchTests.BASE, evaluator_notes_season2_version="v2", task_mechanism_notes_version="v4",
                s2_manipulation_guidance_version="v3", forward_segments=True)

    def test_explicit_off_equals_absent(self):
        for base_switches in (self.BASE, dict(self.BASE, **F_TEXTS)):
            for task in (HANG, TRASH):
                base = self.start(base_switches, task)
                explicit = self.start(dict(base_switches, hang_thread_protocol=False), task)
                self.assertEqual(base[0]["prompt"], explicit[0]["prompt"])
                self.assertEqual(base[1], explicit[1])
                self.assertEqual(json.dumps(base[2], sort_keys=True, default=str),
                                 json.dumps(explicit[2], sort_keys=True, default=str))
                self.assertNotIn("hang_thread_protocol", base[0])

    def test_on_appends_to_the_hang_prompt_only(self):
        off = self.start(dict(self.BASE, **F_TEXTS))
        on = self.start(dict(self.BASE, **F_TEXTS, hang_thread_protocol=True))
        # The protocol follows the grasp hint at the end of the task text; later prompt sections are unchanged.
        hint = task_mechanism_notes.HANG_GRASP_HINT
        self.assertEqual(off[0]["prompt"].count(hint), 1)
        self.assertEqual(on[0]["prompt"], off[0]["prompt"].replace(hint, hint + "\n" + PROTOCOL))
        self.assertEqual(on[1], off[1])
        self.assertEqual(json.dumps(on[2], sort_keys=True, default=str),
                         json.dumps(off[2], sort_keys=True, default=str))
        self.assertEqual(on[0]["hang_thread_protocol"], dict(task=HANG, delivered=True))
        trash_off = self.start(self.BASE, TRASH)[0]
        trash_on = self.start(dict(self.BASE, hang_thread_protocol=True), TRASH)[0]
        self.assertEqual(trash_on["prompt"], trash_off["prompt"])
        self.assertEqual(trash_on["hang_thread_protocol"], dict(task=TRASH, delivered=False))


if __name__ == "__main__":
    unittest.main()
