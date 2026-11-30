"""Season II default-off switches: segments, Season II evaluator notes, mechanism notes,
keepalive notice and gripper source, manipulation guidance."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import time
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import dispatch_budget, evaluator_notes, s2_guidance, task_mechanism_notes
from auriga.robot.backends.robocoliseum.evaluator_notes import (
    FAMILIES, S2_FAMILIES, S2_NOTES, notes_text, season2_family,
)
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload, public_segments
from test_robocoliseum_hosted_protocol import request36
from test_robocoliseum_protocol import command
import test_robocoliseum_w4_workbench as w4_workbench

PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")
KEYCAP = "g2op_crsemb_keyboard_keycap_swap"
TRASH = "g2op_crsemb_open_short_trash_can_and_throw_garbage"
STEPS = ["either gripper picks up the keycap puller by its handle",
         "lowers the puller onto the numpad One keycap and pulls it straight off",
         "places the green One keycap onto the empty numpad socket and releases it"]


def with_segments(segments=STEPS):
    payload = request36()
    payload["params"]["segments"] = segments
    return payload


class ConfigDefaultsTests(unittest.TestCase):
    def test_every_new_switch_defaults_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.evaluator_notes_season2, rc.forward_segments, rc.task_mechanism_notes,
                          rc.keepalive_notice, rc.keepalive_hold_gripper, rc.s2_manipulation_guidance),
                         (False, False, False, False, "measured", False))
        with self.assertRaises(Exception):
            Config.from_dict({"robocoliseum": {"keepalive_hold_gripper": "zero"}})


class SegmentsTests(unittest.TestCase):
    def test_public_segments_accepts_only_bounded_lists_of_text(self):
        self.assertEqual(public_segments(with_segments()), STEPS)
        self.assertEqual(public_segments(with_segments(["  a\n b "])), ["a b"])
        for bad in (None, [], "text", ["ok", ""], ["ok", 3], ["x" * 401], ["s"] * 17, {"a": 1}):
            self.assertIsNone(public_segments(with_segments(bad)), bad)
        self.assertIsNone(public_segments(request36()))
        self.assertIsNone(public_segments(None))

    def test_formal_payload_is_unchanged_by_segments(self):
        self.assertEqual(formal_payload(with_segments()), formal_payload(request36()))
        self.assertNotIn("segments", formal_payload(with_segments()))

    def test_bridge_keeps_valid_segments_only(self):
        for payload, expected in ((request36(), None), (with_segments(["", "x"]), None), (with_segments(), STEPS)):
            bridge = Bridge(); bridge.connect(); self.addCleanup(bridge.close)
            bridge.receive(payload)
            self.assertEqual(bridge.public_segments, expected)


class Season2NotesTests(unittest.TestCase):
    def test_default_and_season_one_text_are_unchanged(self):
        for profile in ("v3", "v4a"):
            for budget in ("off", "official_step_limits"):
                self.assertEqual(notes_text(KEYCAP, profile, budget), "")
                for task in ("g2op_if_x", "g2op_robust_x", "g2op_spatial_x", "g2op_manip_x", "stack_bowls", None):
                    self.assertEqual(notes_text(task, profile, budget, season2=True), notes_text(task, profile, budget))
                    for liftup in (False, True):
                        self.assertEqual(notes_text(task, profile, budget, liftup, season2=True),
                                         notes_text(task, profile, budget, liftup))

    def test_crsemb_family_lists_cited_notes_without_citations_or_objects(self):
        self.assertEqual(season2_family(TRASH), "crsemb")
        self.assertIsNone(season2_family("g2op_manip_x"))
        text = notes_text(TRASH, season2=True)
        self.assertTrue(text.startswith(evaluator_notes.S2_HEADER))
        self.assertEqual(len(text.splitlines()), 1 + len(S2_FAMILIES["crsemb"]))
        for key in S2_FAMILIES["crsemb"]:
            self.assertTrue(S2_NOTES[key][1])
            self.assertIn(S2_NOTES[key][0], text)
        self.assertNotIn(".py", text)
        self.assertIsNone(re.search(r"\[[^\]]*:\d+", text))
        for forbidden in ("benchmark_", "keycap", "keyboard", "trash", "pedal", "puller", "part_11", "0.1 m",
                          "problems.json", "every G2"):
            self.assertNotIn(forbidden, text)
        self.assertIsNone(re.search(r"-?\d+\.\d{3,}", text))
        self.assertIn("Release or stability is not checked", text)
        self.assertIn("own frame", text)  # reference_local Inside
        self.assertIn("set per problem", text)  # LiftUp height is not claimed as one value
        self.assertIn("about n x 30 native steps", text)  # PlaceOnRivet consecutive still checks
        v4a = notes_text(TRASH, "v4a", "official_step_limits", season2=True)
        self.assertNotIn(S2_NOTES["start"][0], v4a)
        self.assertNotIn(S2_NOTES["cadence"][0], v4a)
        self.assertIn(S2_NOTES["cadence"][0], notes_text(TRASH, "v4a", "off", season2=True))

    def test_season_one_notes_and_families_are_untouched(self):
        self.assertNotIn("rivet", evaluator_notes.NOTES)
        self.assertEqual(set(FAMILIES), {"instruction", "spatial", "manip"})

    @unittest.skipUnless(os.environ.get("AURIGA_GENIE36_ROOT") or os.environ.get("AURIGA_GENIE_ROOT"),
                         "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_citations_match_genie36_source(self):
        root = os.environ.get("AURIGA_GENIE36_ROOT")
        root = Path(root) if root else Path(os.environ["AURIGA_GENIE_ROOT"]).parent / "genie_sim_v36"
        if not root.is_dir():
            self.skipTest(f"no Genie 3.6 checkout at {root}")
        base = root / PACKAGE if (root / PACKAGE).is_dir() else root
        for key, (_, sources) in S2_NOTES.items():
            for path, first, last, anchor in sources:
                with self.subTest(key=key, path=path):
                    lines = (base / path).read_text().splitlines()
                    self.assertLessEqual(last, len(lines))
                    self.assertTrue(any(anchor in line for line in lines[first - 1:last]), (path, first, last, anchor))
        segments_source = (base / "benchmark/policy/corobotpolicy.py").read_text()
        self.assertIn('payload["params"]["segments"] = list(task_segments)', segments_source)


class MechanismNotesTests(unittest.TestCase):
    def test_only_curated_g2op_skills_get_a_note(self):
        self.assertEqual(task_mechanism_notes.skill(KEYCAP), "keyboard_keycap_swap")
        self.assertEqual(task_mechanism_notes.skill(TRASH), "open_short_trash_can_and_throw_garbage")
        for other in ("g2op_crsemb_hang_cups_on_cup_tree", "keyboard_keycap_swap", "g2op_manip_x", None):
            self.assertEqual(task_mechanism_notes.notes_text(other), "")
        keycap = task_mechanism_notes.notes_text(KEYCAP)
        self.assertIn("Only the keycap named by the task's step descriptions can be detached", keycap)
        self.assertIn("pedal", task_mechanism_notes.notes_text(TRASH))
        for text in (keycap, task_mechanism_notes.notes_text(TRASH)):
            self.assertNotIn("ASSETS/", text)
            self.assertNotIn("scene.usda", text)
        for _, sources in task_mechanism_notes.NOTES.values():
            self.assertTrue(sources)


class DispatchAndGuidanceTests(unittest.TestCase):
    def test_keepalive_notice_is_additive_and_off_by_default(self):
        for limits in (None, "[900,900,2700]"):
            base = dispatch_budget.instructions(limits)
            self.assertEqual(dispatch_budget.instructions(limits, 0.), base)
            on = dispatch_budget.instructions(limits, 110.)
            self.assertIn("within about 110 s", on)
            self.assertIn("mode='direct'", on)
            self.assertTrue(on.startswith(base.split(" Dispatch baselines")[0]))
        self.assertTrue(dispatch_budget.instructions("[900,900,2700]", 110.).endswith("24, 24, 72."))

    def test_guidance_names_no_task_objects(self):
        text = s2_guidance.instructions()
        for forbidden in ("keycap", "keyboard", "trash", "paper", "puller", "benchmark_"):
            self.assertNotIn(forbidden, text)
        self.assertIn("preferences, not rules", text)


class KeepaliveGripperTests(unittest.TestCase):
    def bridge(self, mode):
        bridge = Bridge()
        bridge.keepalive_hold_s = .5
        bridge.keepalive_hold_gripper = mode
        bridge.connect()
        bridge.receive(request36())
        self.addCleanup(bridge.close)
        return bridge

    def run_actor_row_then_keepalive(self, bridge):
        sent = command()
        sent["left_effector"] = [[0.]]
        sent["right_effector"] = [[.3]]
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, sent, timeout_s=2)
            time.sleep(.05)
            bridge.next_command()
            bridge.mark_sent()
            bridge.receive(request36())  # measured grippers stay [-.5, -.5]
            result.result(timeout=1)
        wire = bridge.next_command()["result"]
        self.assertEqual(bridge.keepalive_rows, 0)
        return wire

    def test_measured_default_holds_the_measured_opening(self):
        wire = self.run_actor_row_then_keepalive(self.bridge("measured"))
        self.assertEqual((wire["left_effector"], wire["right_effector"]), ([[-.5]], [[-.5]]))

    def test_commanded_repeats_the_last_actor_gripper_values(self):
        wire = self.run_actor_row_then_keepalive(self.bridge("commanded"))
        self.assertEqual((wire["left_effector"], wire["right_effector"]), ([[0.]], [[.3]]))
        self.assertEqual(wire["left_arm"], {"kind": "JOINT_ABS", "values": [[0.] * 7]})

    def test_commanded_before_any_actor_row_falls_back_to_measured(self):
        wire = self.bridge("commanded").next_command()["result"]
        self.assertEqual(wire["right_effector"], [[-.5]])


class Season2WorkbenchTests(unittest.TestCase):
    """The W4 workbench start path, with an optional params.segments in the first native request."""

    segments = None

    def start(self, robocoliseum, task="g2op_manip_sorting_packages"):
        original = w4_workbench.request
        segments = self.segments

        def request_with_segments():
            payload = original()
            if segments is not None:
                payload["params"]["segments"] = list(segments)
            return payload
        w4_workbench.request = request_with_segments
        try:
            return w4_workbench.W4WorkbenchTests.start(self, robocoliseum, task)
        finally:
            w4_workbench.request = original

    def test_all_new_switches_off_keep_prompt_and_instructions_identical(self):
        base, base_instructions = self.start({'evaluator_semantics_notes': True, 'chunk_dispatch': True,
                                              'keepalive_hold_s': 110}, task=KEYCAP)
        self.segments = STEPS
        record, instructions = self.start({'evaluator_semantics_notes': True, 'chunk_dispatch': True,
                                           'keepalive_hold_s': 110}, task=KEYCAP)
        self.assertEqual(record["prompt"], base["prompt"])
        scrub = lambda text: re.sub(r"/tmp[^\s]*?/run/", "<run>/", text)  # per-test temporary run root
        self.assertEqual(scrub(instructions), scrub(base_instructions))
        for key in ("public_task_segments", "task_mechanism_notes"):
            self.assertNotIn(key, record)
        self.assertNotIn("Official evaluator semantics", record["prompt"])
        self.assertNotIn("Manipulation preferences", instructions)
        self.assertNotIn("within about", instructions)

    def test_switches_on_reach_the_task_text_and_instructions(self):
        self.segments = STEPS
        record, instructions = self.start({'evaluator_semantics_notes': True, 'evaluator_notes_season2': True,
                                           'forward_segments': True, 'task_mechanism_notes': True,
                                           'chunk_dispatch': True, 'keepalive_hold_s': 110, 'keepalive_notice': True,
                                           's2_manipulation_guidance': True, 'w34_profile': 'v4a'}, task=KEYCAP)
        prompt = record["prompt"]
        self.assertIn("Step descriptions sent by the simulator", prompt)
        self.assertIn("2. lowers the puller onto the numpad One keycap and pulls it straight off", prompt)
        self.assertIn("Public asset mechanics for this task", prompt)
        self.assertIn("Official evaluator semantics for Season II", prompt)
        self.assertLess(prompt.index("Step descriptions"), prompt.index("Public asset mechanics"))
        self.assertLess(prompt.index("Public asset mechanics"), prompt.index("Official evaluator semantics"))
        self.assertEqual(record["public_task_segments"]["segments"], STEPS)
        self.assertTrue(record["task_mechanism_notes"]["delivered"])
        self.assertTrue(record["evaluator_semantics_notes"]["delivered"])
        self.assertIn("within about 110 s", instructions)
        self.assertIn("Manipulation preferences", instructions)

    def test_forward_segments_without_segments_records_not_delivered(self):
        record, _ = self.start({'forward_segments': True}, task=TRASH)
        self.assertFalse(record["public_task_segments"]["delivered"])
        self.assertNotIn("Step descriptions", record["prompt"])


if __name__ == "__main__":
    unittest.main()
