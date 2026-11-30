"""robocoliseum.evaluator_semantics_notes: static cited notes keyed by task family."""
import os
from pathlib import Path
import re
import unittest

from auriga.robot.backends.robocoliseum.evaluator_notes import COMMON, FAMILIES, G2_LIFTUP, NOTES, family, notes_text

PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")


class EvaluatorNotesTests(unittest.TestCase):
    def test_family_follows_track_prefix_only(self):
        self.assertEqual(family("g2op_if_pick_block_color"), "instruction")
        self.assertEqual(family("g2op_robust_camqualgen_pick_block_number"), "instruction")
        self.assertEqual(family("g2op_spatial_sort_number"), "spatial")
        self.assertEqual(family("g2op_manip_pour_workpiece"), "manip")
        for other in ("g2op_crsemb_hang_cups_on_cup_tree", "stack_bowls", None, 3):
            self.assertIsNone(family(other))
            self.assertEqual(notes_text(other), "")

    def test_every_note_is_cited_and_family_scoped(self):
        for name, keys in FAMILIES.items():
            self.assertEqual(keys[:len(COMMON)], COMMON)
            self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual([name for name, keys in FAMILIES.items() if "onfloor" in keys], ["spatial"])
        self.assertEqual([name for name, keys in FAMILIES.items() if "vlm" in keys], ["manip"])
        text = notes_text("g2op_manip_open_door")
        for key in FAMILIES["manip"]:
            body, sources = NOTES[key]
            self.assertTrue(sources)
            self.assertIn(body, text)
        self.assertEqual(len(text.splitlines()), 1 + len(FAMILIES["manip"]))

    def test_citations_stay_out_of_model_text(self):
        # The cited Genie files are not in the actor sandbox: provenance only, never sent.
        for task in ("g2op_if_x", "g2op_spatial_x", "g2op_manip_x"):
            text = notes_text(task)
            self.assertNotIn(".py", text)
            self.assertNotIn("plugins/", text)
            self.assertIsNone(re.search(r"\[[^\]]*:\d+", text))
            self.assertIn("this task may use only some of them", text)
            self.assertIn("fixed checker constants", text)

    def test_stage_start_evaluation_count_and_vlm_timing(self):
        for keys in FAMILIES.values():
            self.assertIn("start", keys)
        start = NOTES["start"][0]
        self.assertIn("twice when stage 1 starts at step 0", start)
        self.assertIn("three times when a later stage starts", start)
        vlm = NOTES["vlm"][0]
        self.assertNotIn("30 native steps apart", vlm)
        # n = 10: 2 start evaluations + 8 checks -> step 240; 3 + 7 checks -> T + 210; then 10 checks = 300 steps.
        self.assertIn("step 240", vlm)
        self.assertIn("T + 210", vlm)
        self.assertIn("every 300 steps", vlm)
        self.assertIn("check_interval", NOTES["mixed"][0])

    def test_onfloor_exit_only_in_spatial_text(self):
        self.assertNotIn("Onfloor", notes_text("g2op_manip_x"))
        self.assertNotIn("Onfloor", notes_text("g2op_if_x"))
        self.assertIn("Onfloor", notes_text("g2op_spatial_x"))

    def test_notes_name_no_task_objects_or_tasks(self):
        text = "\n".join(notes_text(task) for task in ("g2op_if_x", "g2op_spatial_x", "g2op_manip_x"))
        for forbidden in ("benchmark_", "pick_block", "sorting", "scoop", "popcorn", "pour", "shelf", "door",
                          "laptop", "carton", "scanner", "bottle", "problems.json", "placeholder"):
            self.assertNotIn(forbidden, text)
        self.assertIsNone(re.search(r"-?\d+\.\d{3,}", text))  # no world coordinates

    def test_g2_liftup_switch_changes_only_the_manip_liftup_line(self):
        for profile in ("v3", "v4a"):
            for task in ("g2op_if_x", "g2op_robust_x", "g2op_spatial_x", "g2op_manip_x", "g2op_crsemb_x"):
                off, on = notes_text(task, profile), notes_text(task, profile, g2_liftup=True)
                self.assertEqual(off, notes_text(task, profile, "off", False))  # default stays byte-identical
                if family(task) != "manip":
                    self.assertEqual(on, off)
                    continue
                changed = [(a, b) for a, b in zip(off.splitlines(), on.splitlines()) if a != b]
                self.assertEqual(len(off.splitlines()), len(on.splitlines()))
                self.assertEqual(changed, [(f"- {NOTES['liftup'][0]}", f"- {G2_LIFTUP[0]}")])
        self.assertIn("(default 0.05 m)", NOTES["liftup"][0])
        self.assertIn("every G2 manip problem that uses LiftUp sets 0.1 m", G2_LIFTUP[0])
        self.assertNotIn("0.05", G2_LIFTUP[0])
        text = notes_text("g2op_manip_x", "v4a", g2_liftup=True)
        for forbidden in ("benchmark_", "hold_pot", " pot", "problems.json"):
            self.assertNotIn(forbidden, text)

    @unittest.skipUnless(os.environ.get("AURIGA_GENIE_ROOT"), "set AURIGA_GENIE_ROOT to a Genie Sim checkout (1c925cde)")
    def test_citations_match_pinned_genie_source(self):
        root = Path(os.environ["AURIGA_GENIE_ROOT"])
        base = root / PACKAGE if (root / PACKAGE).is_dir() else root
        for key, (_, sources) in [*NOTES.items(), ("g2_liftup", G2_LIFTUP)]:
            for path, first, last, anchor in sources:
                with self.subTest(key=key, path=path):
                    lines = (base / path).read_text().splitlines()
                    self.assertLessEqual(last, len(lines))
                    self.assertTrue(any(anchor in line for line in lines[first - 1:last]), (path, first, last, anchor))


if __name__ == "__main__":
    unittest.main()
