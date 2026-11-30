"""Season II round 1 text switches (default-off): keepalive_notice_version, s2_manipulation_guidance_version,
task_mechanism_notes_version, evaluator_notes_season2_finemanip, program_run_libraries_note."""
import os
from pathlib import Path
import re
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import dispatch_budget, evaluator_notes, s2_guidance, task_mechanism_notes
from auriga.robot.backends.robocoliseum.evaluator_notes import S2_FAMILIES, S2_NOTES, notes_text, season2_family
from auriga.runtime.actions.robocoliseum import PROGRAM_RUN_LIBRARIES_NOTE
import test_robocoliseum_season2_switches as season2

KEYCAP, TRASH = season2.KEYCAP, season2.TRASH
SCRAPE = "g2op_crsemb_scrape_chicken_bone_into_bin"
FINEMANIP = [f"g2crsb90d_finemanip_{name}" for name in task_mechanism_notes.FINEMANIP]
COIN = "g2crsb90d_finemanip_insert_coin_into_money_box"
# The keepalive clause as released before keepalive_notice_version existed (origin/main 1118529).
V1_CLAUSE = ("decide the next motion promptly, inspect with read-only tools within that interval, and for a routine "
             "motion prefer robot_action mode='direct' (the same preview checks, then execution in one call) over a "
             "separate preview turn.")
TASK_WORDS = ("keycap", "keyboard", "trash", "paper", "puller", "benchmark_")


def genie36_roots():
    root = os.environ.get("AURIGA_GENIE36_ROOT")
    if not root and os.environ.get("AURIGA_GENIE_ROOT"):
        root = str(Path(os.environ["AURIGA_GENIE_ROOT"]).parent / "genie_sim_v36")
    if not root or not Path(root).is_dir():
        return None, None
    root = Path(root)
    package = root / season2.PACKAGE if (root / season2.PACKAGE).is_dir() else root
    assets = os.environ.get("AURIGA_GENIE36_ASSETS")
    assets = Path(assets) if assets else root.parent.parent / "assets-v36"
    return package, assets if assets.is_dir() else None


class ConfigTests(unittest.TestCase):
    def test_new_options_default_to_previous_behaviour(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.keepalive_notice_version, rc.s2_manipulation_guidance_version,
                          rc.task_mechanism_notes_version, rc.evaluator_notes_season2_finemanip,
                          rc.program_run_libraries_note), ("v1", "v1", "v1", False, False))
        for key in ("keepalive_notice_version", "s2_manipulation_guidance_version", "task_mechanism_notes_version"):
            self.assertEqual(getattr(Config.from_dict({"robocoliseum": {key: "v2"}}).robocoliseum, key), "v2")
            with self.assertRaises(Exception):
                Config.from_dict({"robocoliseum": {key: "v9"}})


class KeepaliveNoticeTests(unittest.TestCase):
    def test_v1_is_the_released_clause(self):
        self.assertEqual(dispatch_budget.KEEPALIVE_CLAUSES["v1"], V1_CLAUSE)
        for limits in (None, "[900,900,2700]"):
            on = dispatch_budget.instructions(limits, 110.)
            self.assertEqual(dispatch_budget.instructions(limits, 110., "v1"), on)
            self.assertIn("spends dispatches: " + V1_CLAUSE, on)
            self.assertEqual(dispatch_budget.instructions(limits, 0., "v2"), dispatch_budget.instructions(limits))

    def test_v2_replaces_only_the_last_clause(self):
        v1 = dispatch_budget.instructions("[450,450]", 110.)
        v2 = dispatch_budget.instructions("[450,450]", 110., "v2")
        head = v1.split("spends dispatches: ")[0]
        self.assertTrue(v2.startswith(head + "spends dispatches: decide the next motion promptly and inspect"))
        self.assertTrue(v2.endswith(" Dispatch baselines of this episode's official stages, in stage order: 12, 12."))
        for phrase in ("For free-space transit that stays well clear of the table and objects, prefer robot_action "
                       "mode='direct'", "end the approach at the pre-grasp pose, check it in a fresh view, then "
                       "close and lift", "within about 10 cm of the tabletop or the target without first inspecting "
                       "the previewed pose"):
            self.assertIn(phrase, v2)
        self.assertNotIn("routine motion", v2)


class GuidanceTests(unittest.TestCase):
    def test_v1_unchanged_and_v2_keeps_items_one_and_four(self):
        self.assertEqual(s2_guidance.instructions(), s2_guidance.TEXT)
        self.assertEqual(s2_guidance.instructions("v1"), s2_guidance.TEXT)
        v1, v2 = s2_guidance.TEXT, s2_guidance.instructions("v2")
        items = lambda text: re.split(r" \((\d)\) ", text)  # noqa: E731
        one, two = items(v1), items(v2)
        self.assertEqual(one[0], two[0])
        self.assertEqual(one[1:3], two[1:3])  # item 1
        self.assertEqual(one[7:9], two[7:9])  # item 4
        self.assertIn("only after a fresh view confirms the part is open (lid visibly raised, drawer out)", v2)
        self.assertIn("re-approach and press again before holding", v2)
        self.assertIn("grasp and lift, then confirm the hold in a fresh view", v2)
        self.assertIn("but the grasp check comes first", v2)
        self.assertIn("a closing gripper needs about 60 rows", v2)
        self.assertIn("For thin or flat objects (coin, straw, card)", v2)
        for word in TASK_WORDS:
            self.assertNotIn(word, v2)


class MechanismNotesV2Tests(unittest.TestCase):
    def test_v1_is_unchanged(self):
        for task in (KEYCAP, TRASH, SCRAPE, COIN, None):
            self.assertEqual(task_mechanism_notes.notes_text(task, "v1"), task_mechanism_notes.notes_text(task))
        for task in (SCRAPE, *FINEMANIP):
            self.assertEqual(task_mechanism_notes.notes_text(task), "")
        self.assertEqual(task_mechanism_notes.NOTES["open_short_trash_can_and_throw_garbage"][0][:43],
                         "The short trash can's lid is opened by its ")

    def test_v2_covers_scrape_and_every_finemanip_task(self):
        self.assertEqual(task_mechanism_notes.notes_text(KEYCAP, "v2"), task_mechanism_notes.notes_text(KEYCAP))
        trash = task_mechanism_notes.notes_text(TRASH, "v2")
        self.assertNotEqual(trash, task_mechanism_notes.notes_text(TRASH))
        self.assertIn("Press the pedal from the front at pedal height, not top-down under the rim.", trash)
        self.assertIn("Confirm in a fresh view that the lid is raised", trash)
        for task in (SCRAPE, *FINEMANIP):
            text = task_mechanism_notes.notes_text(task, "v2")
            self.assertTrue(text.startswith(task_mechanism_notes.HEADER + "\n- "), task)
            self.assertEqual(len(text.splitlines()), 2)
            for leak in ("ASSETS", "PKG", ".py", ".json", "usda", "benchmark_", "_000", "problems"):
                self.assertNotIn(leak, text, (task, leak))
        self.assertIn("lowest 4 cm", task_mechanism_notes.notes_text(COIN, "v2"))
        self.assertIn("below the tabletop", task_mechanism_notes.notes_text(SCRAPE, "v2"))
        for wrong in ("g2op_crsemb_insert_coin_into_money_box", "g2crsb90d_finemanip_keyboard_keycap_swap",
                      "g2crsb90d_finemanip_", "insert_coin_into_money_box", 7):
            self.assertEqual(task_mechanism_notes.notes_text(wrong, "v2"), "", wrong)

    def test_every_new_note_has_verifiable_sources(self):
        self.assertEqual(set(task_mechanism_notes.V2_ANCHORS) | {"keyboard_keycap_swap",
                                                                "open_short_trash_can_and_throw_garbage"},
                         set(task_mechanism_notes.NOTES_V2))
        for key, anchors in task_mechanism_notes.V2_ANCHORS.items():
            self.assertTrue(anchors, key)
            for root, path, first, last, anchor in anchors:
                self.assertIn(root, ("PKG", "ASSETS"))
                self.assertLessEqual(first, last)
                self.assertTrue(anchor)
            self.assertTrue(task_mechanism_notes.NOTES_V2[key][1])

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_anchors_match_genie36_release(self):
        package, assets = genie36_roots()
        checked = 0
        for key, anchors in task_mechanism_notes.V2_ANCHORS.items():
            for root, path, first, last, anchor in anchors:
                base = package if root == "PKG" else assets
                if base is None:
                    continue
                with self.subTest(key=key, path=path, anchor=anchor):
                    lines = (base / path).read_text().splitlines()
                    self.assertLessEqual(last, len(lines))
                    self.assertTrue(any(anchor in line for line in lines[first - 1:last]), (path, first, last))
                    checked += 1
        self.assertGreater(checked, 0)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_instance_invariant_facts_hold_for_all_twenty_instances(self):
        package, _ = genie36_roots()
        tasks = package / "benchmark/config/llm_task"
        coin = sorted((tasks / "insert_coin_into_money_box").glob("*/problems.json"))
        self.assertEqual(len(coin), 20)
        for path in coin:
            self.assertIn('\\"height_from_bottom\\":0.04', path.read_text())
        for path in sorted((tasks / "insert_building_block").glob("*/problems.json")):
            self.assertIn("|0.16,0.16,0.16", path.read_text())
        for path in sorted((tasks / "insert_straw_into_milk_tea_cup").glob("*/problems.json")):
            self.assertIn('"hold_seconds": 1.0', path.read_text())
        for path in sorted((tasks / "scrape_chicken_bone_into_bin_g2_omnipicker").glob("*/scene_info.json")):
            self.assertIn("below_table_edge", path.read_text())


class FinemanipEvaluatorNotesTests(unittest.TestCase):
    def test_off_by_default_and_crsemb_unchanged(self):
        for profile in ("v3", "v4a"):
            for budget in ("off", "official_step_limits"):
                self.assertEqual(notes_text(COIN, profile, budget, season2=True), "")
                self.assertEqual(notes_text(COIN, profile, budget, season2_finemanip=True), "")
                for task in (TRASH, KEYCAP, "g2op_manip_x", "g2op_if_x", None):
                    self.assertEqual(notes_text(task, profile, budget, season2=True, season2_finemanip=True),
                                     notes_text(task, profile, budget, season2=True))
        self.assertIsNone(season2_family(COIN))
        self.assertEqual(season2_family(COIN, finemanip=True), "finemanip")
        self.assertEqual(season2_family(TRASH, finemanip=True), "crsemb")

    def test_finemanip_family_lists_cited_notes_without_objects(self):
        text = notes_text(COIN, season2=True, season2_finemanip=True)
        self.assertTrue(text.startswith(evaluator_notes.S2_HEADER))
        self.assertEqual(len(text.splitlines()), 1 + len(S2_FAMILIES["finemanip"]))
        for key in S2_FAMILIES["finemanip"]:
            self.assertTrue(S2_NOTES[key][1], key)
            self.assertIn(S2_NOTES[key][0], text)
        for key in ("pickup", "liftup", "pushpull"):
            self.assertNotIn(key, S2_FAMILIES["finemanip"])
        self.assertIn("recorded once and never reset", text)
        self.assertIn("height above the container's bottom", text)
        self.assertIn("never released", text)
        self.assertIn("hovering above the shaft's end is not overlap", text)
        self.assertIn("leaving the volume for one step restarts the interval", text)
        self.assertNotIn(".py", text)
        self.assertIsNone(re.search(r"\[[^\]]*:\d+", text))
        for word in TASK_WORDS + ("coin", "straw", "gear", "pen", "cap", "phone", "plug", "ethernet", "block",
                                  "0.04", "0.16"):
            self.assertIsNone(re.search(rf"\b{re.escape(word)}\b", text.lower()), word)
        v4a = notes_text(COIN, "v4a", "official_step_limits", season2=True, season2_finemanip=True)
        self.assertNotIn(S2_NOTES["start"][0], v4a)
        self.assertIn(S2_NOTES["inbbox"][0], v4a)


class LibrariesNoteTests(unittest.TestCase):
    def test_note_states_the_runtime_split(self):
        self.assertIn("numpy and scipy can be imported inside program_run", PROGRAM_RUN_LIBRARIES_NOTE)
        self.assertIn("not by python3 run through exec_command", PROGRAM_RUN_LIBRARIES_NOTE)


class RoundOneWorkbenchTests(season2.Season2WorkbenchTests):
    """The W4 workbench start path with the round-1 switches."""

    def test_all_new_switches_off_keep_prompt_and_instructions_identical(self):
        pass

    def test_switches_on_reach_the_task_text_and_instructions(self):
        pass

    def test_forward_segments_without_segments_records_not_delivered(self):
        pass

    def test_versions_without_their_switch_change_nothing(self):
        common = {'evaluator_semantics_notes': True, 'chunk_dispatch': True, 'keepalive_hold_s': 110}
        base, base_instructions = self.start(common, task=TRASH)
        record, instructions = self.start(dict(common, keepalive_notice_version='v2',
                                               s2_manipulation_guidance_version='v2',
                                               task_mechanism_notes_version='v2',
                                               evaluator_notes_season2_finemanip=True), task=TRASH)
        scrub = lambda text: re.sub(r"/tmp[^\s]*?/run/", "<run>/", text)  # noqa: E731
        self.assertEqual(record["prompt"], base["prompt"])
        self.assertEqual(scrub(instructions), scrub(base_instructions))
        self.assertNotIn("task_mechanism_notes", record)

    def test_v2_texts_reach_the_task_text_and_instructions(self):
        on = {'evaluator_semantics_notes': True, 'evaluator_notes_season2': True, 'task_mechanism_notes': True,
              'chunk_dispatch': True, 'keepalive_hold_s': 110, 'keepalive_notice': True,
              's2_manipulation_guidance': True, 'w34_profile': 'v4a'}
        v1_record, v1_instructions = self.start(on, task=TRASH)
        record, instructions = self.start(dict(on, keepalive_notice_version='v2',
                                               s2_manipulation_guidance_version='v2',
                                               task_mechanism_notes_version='v2',
                                               evaluator_notes_season2_finemanip=True,
                                               program_run_libraries_note=True), task=TRASH)
        self.assertIn("Press the pedal from the front", record["prompt"])
        self.assertNotIn("Press the pedal from the front", v1_record["prompt"])
        self.assertEqual(record["task_mechanism_notes"]["version"], "v2")
        self.assertNotIn("version", v1_record["task_mechanism_notes"])
        self.assertEqual(record["evaluator_semantics_notes"]["text"], v1_record["evaluator_semantics_notes"]["text"])
        self.assertIn("end the approach at the pre-grasp pose", instructions)
        self.assertIn("a closing gripper needs about 60 rows", instructions)
        self.assertIn(PROGRAM_RUN_LIBRARIES_NOTE, instructions)
        self.assertNotIn(PROGRAM_RUN_LIBRARIES_NOTE, v1_instructions)
        self.assertIn("for a routine motion prefer", v1_instructions)
        self.assertNotIn("for a routine motion prefer", instructions)


class ManipulationGuidanceV4Tests(unittest.TestCase):
    """Iteration 2 (F2): v4 is v3 plus items 7-9, generic and free of task names, numbers and checker words."""

    def test_v4_is_v3_plus_the_added_items_in_both_variants(self):
        for compliant in (False, True):
            v3 = s2_guidance.instructions("v3", compliant=compliant)
            v4 = s2_guidance.instructions("v4", compliant=compliant)
            self.assertEqual(v4, v3 + s2_guidance.V4_ADDED)
        self.assertEqual(s2_guidance.V4_ADDED.format(), s2_guidance.V4_ADDED)  # no clause slot: no checker variant

    def test_added_items_name_no_task_number_or_checker_fact(self):
        text = s2_guidance.V4_ADDED
        self.assertEqual([item for item in re.findall(r"\d+", text)], ["7", "8", "9"])
        lowered = text.lower()
        for word in ("budget", "step", "limit", "checker", "score", "rows", "row ", "evaluat", "stage",
                     "seconds", "trash", "benchmark_", "write_", "pen_", "money"):
            self.assertNotIn(word, lowered)
        # Object categories (cap, lid, keycap, plug, container) are named like the v1-v3 lists; task names are not.
        for name in ("hang_cups", "keyboard_keycap", "write_uppercase", "open_short_trash", "crsemb", "finemanip"):
            self.assertNotIn(name, lowered)

    def test_option_accepts_v4_and_keeps_v1_default(self):
        self.assertEqual(Config().robocoliseum.s2_manipulation_guidance_version, "v1")
        rc = Config.from_dict({"robocoliseum": {"s2_manipulation_guidance": True,
                                                "s2_manipulation_guidance_version": "v4"}}).robocoliseum
        self.assertEqual(rc.s2_manipulation_guidance_version, "v4")


if __name__ == "__main__":
    unittest.main()
