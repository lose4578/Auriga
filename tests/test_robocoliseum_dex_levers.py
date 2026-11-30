"""Iteration 2 dex round 1 levers (2026-11-27), each default off and independently switchable:

* ``robocoliseum.hand_synergy_preset='pinch'`` (existing switch): the Wuji robot note now states the pinch contact
  point instead of the power-grasp point; the power (default) and custom notes are byte-identical to before.
* ``robocoliseum.s2_handling_guidance='v1'`` and ``s2_cloth_guidance='v1'`` (``dex_guidance``): one execution-contract
  paragraph each, independent of ``s2_manipulation_guidance``.
"""
import json
import re
import unittest

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import dex_guidance
from auriga.robot.backends.robocoliseum.embodiments import wuji

from test_robocoliseum_emb_wuji import config, native_rc

# The robot note's grasp sentence before this change (59e0cb8), shown for every preset.
POWER_SENTENCE = ("For a power grasp the object centre sits about flange + [0, +0.04, 0.125] m (left) or "
                  "[0, -0.04, 0.125] m (right): use that tool_offset_local_m with grasp_position_m, and approach so "
                  "the palm faces the object.")
NOTE_BEFORE = ("This G2 carries Wuji five-finger hands with 20 joints each (Genie robot G2_crsB_wuji). Tool texts say "
               "'gripper' and 'jaw'; here they mean the hand. Each hand is driven by one closure value in the usual "
               "gripper convention (-0.785 open, 0 fully closed) along the '{preset}' synergy: the adapter sends "
               "open + s*(grasp - open) to all 20 joints with s = 1 + value/0.785, and reads the measured hand back "
               "as its closest point on that synergy, so a hand stopped on an object reads between -0.785 and 0. "
               "Commanding 0 squeezes with the fingers' full drive force. The palm faces flange +y on the left hand "
               "and flange -y on the right hand; the fingers extend along flange +z (open fingertips about 0.22 m "
               "from the flange) and curl toward the palm. " + POWER_SENTENCE)


class _Compliant:
    """A RoboColiseumConfig read as under submission_compliance (wuji.note reads only that flag from it)."""
    def __init__(self, rc):
        self._rc = rc

    def __getattr__(self, name):
        return True if name == "submission_compliance" else getattr(self._rc, name)


class WujiNoteTests(unittest.TestCase):
    def test_power_and_custom_notes_are_unchanged(self):
        rc = config().robocoliseum
        self.assertTrue(wuji.note(rc).startswith(NOTE_BEFORE.format(preset="power")))
        self.assertIn(POWER_SENTENCE + wuji._clause("gripper", rc) + " The arms are G2 arms", wuji.note(rc))
        custom = config(hand_grasp_q=json.dumps(list(wuji.PRESETS["power"]*2))).robocoliseum
        self.assertTrue(wuji.note(custom).startswith(NOTE_BEFORE.format(preset="custom")))
        self.assertEqual(wuji.GRASP_POINT_SENTENCES["power"], POWER_SENTENCE)

    def test_pinch_note_states_the_pinch_point(self):
        for rc in (config(hand_synergy_preset="pinch").robocoliseum,
                   native_rc("libuipc", hand_synergy_preset="pinch"), native_rc("mujoco", hand_synergy_preset="pinch")):
            text = wuji.note(rc)
            with self.subTest(runtime=rc.native_runtime):
                self.assertNotIn("For a power grasp", text)
                self.assertIn("along the 'pinch' synergy", text)
                self.assertIn("[0.01, +0.085, 0.145] m (left) or [0.01, -0.085, 0.145] m (right)", text)
                self.assertIn("about 0.08 m beyond the pinch point", text)
                self.assertTrue(text.startswith(NOTE_BEFORE.format(preset="pinch").replace(POWER_SENTENCE, "")))
        ring = wuji.note(config(hand_synergy_preset="ring").robocoliseum)
        self.assertNotIn("For a power grasp", ring)
        self.assertIn("no contact point is calibrated", ring)

    def test_pinch_point_matches_the_preset_geometry(self):
        # The stated point is the midpoint of the thumb and index pads of the pinch preset (URDF FK, module comment):
        # thumb [0.01, 0.081, 0.145], index [0.01, 0.089, 0.145].
        midpoint = [(a + b)/2 for a, b in zip((0.01, 0.081, 0.145), (0.01, 0.089, 0.145))]
        self.assertEqual([round(x, 3) for x in midpoint], [0.01, 0.085, 0.145])

    def test_compliant_pinch_note_drops_the_checker_clause(self):
        rc = _Compliant(config(hand_synergy_preset="pinch").robocoliseum)
        self.assertNotIn("hand_*_index_link4", wuji.note(rc))
        self.assertIn("[0.01, +0.085, 0.145]", wuji.note(rc))


class DexGuidanceTests(unittest.TestCase):
    def test_defaults_are_off_and_add_nothing(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.s2_handling_guidance, rc.s2_cloth_guidance), ("off", "off"))
        self.assertEqual(dex_guidance.instructions(rc), [])

    def test_each_switch_alone_and_both(self):
        for changes, expected in (({"s2_handling_guidance": "v1"}, [dex_guidance.HANDLING_V1]),
                                  ({"s2_handling_guidance": "v2"}, [dex_guidance.HANDLING_V2]),
                                  ({"s2_cloth_guidance": "v1"}, [dex_guidance.CLOTH_V1]),
                                  ({"s2_handling_guidance": "v1", "s2_cloth_guidance": "v1"},
                                   [dex_guidance.HANDLING_V1, dex_guidance.CLOTH_V1])):
            rc = Config.from_dict({"robocoliseum": changes}).robocoliseum
            with self.subTest(changes=changes):
                self.assertEqual(dex_guidance.instructions(rc), expected)
        with self.assertRaises(ConfigError):
            Config.from_dict({"robocoliseum": {"s2_cloth_guidance": "v2"}})

    def test_texts_name_no_task_number_or_checker_fact(self):
        for text in (dex_guidance.HANDLING_V1, dex_guidance.HANDLING_V2, dex_guidance.CLOTH_V1):
            self.assertEqual(re.findall(r"\d", text), [])
            lowered = text.lower()
            for word in ("budget", "step", "limit", "checker", "score", "point", "rows", "row ", "evaluat", "stage",
                         "second", "episode", "floor", "ends", "success", "progress", "dexmanip", "take_the",
                         "fold_cloth", "cloth_hanger", "drawstring", "stack_bowls", "cover_cup", "wuji"):
                with self.subTest(word=word):
                    self.assertNotIn(word, lowered)

    def test_workbench_appends_the_paragraphs_only_when_on(self):
        import importlib.util
        from pathlib import Path
        script = Path(__file__).resolve().parents[1] / "scripts" / "s2_identity_render.py"
        spec = importlib.util.spec_from_file_location("s2_identity_render_dex", script)
        render_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(render_module)
        task = "g2crsbwuji_dexmanip_take_the_book"
        base = dict(render_module.WUJI_NOTES)
        off = render_module.render(task, base)["instructions"]
        self.assertNotIn("Handling preferences", off)
        self.assertNotIn("Cloth preferences", off)
        on = render_module.render(task, dict(base, s2_handling_guidance="v1", s2_cloth_guidance="v1"))["instructions"]
        self.assertIn("\n" + dex_guidance.HANDLING_V1 + "\n" + dex_guidance.CLOTH_V1, on)
        self.assertEqual(on.replace("\n" + dex_guidance.HANDLING_V1, "").replace("\n" + dex_guidance.CLOTH_V1, ""), off)
        on2 = render_module.render(task, dict(base, s2_handling_guidance="v2"))["instructions"]
        self.assertIn("\n" + dex_guidance.HANDLING_V2, on2)
        self.assertEqual(on2.replace("\n" + dex_guidance.HANDLING_V2, ""), off)


if __name__ == "__main__":
    unittest.main()
