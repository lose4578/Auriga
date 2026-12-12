"""Gate atom_l1_v1 with atom_level_updates = gripper: the defaults are the call timing of 0a55aaf (two motions per call,
24-step hold items, 24 rows per inference, a supervisor check after every chunk, gripper events confirmed on the two
rows after the trigger and within the chunk, no measured-jaw close confirmation), and
configs/atom-l1-single-motion.json selects the previous defaults (docs/development/configuration.md)."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import json
import unittest

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import delegation_gate
from test_atom_l1_gripper import DEFAULT_TEXT_DIGESTS, L1, digest_of

PRESET = Path(__file__).resolve().parents[1] / "configs" / "atom-l1-single-motion.json"
ATOM_L1 = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice")
GRIPPER = dict(ATOM_L1, atom_level_updates="gripper")
LEVELS = dict(adapter="atom", gate="atom_levels_v1", instruction_levels="model_choice")
NEW_DEFAULTS = dict(atom_l1_min_motions=2, atom_l1_hold_steps=24, atom_l1_post_close_steps=0,
                    atom_l1_max_close_settle_rows=2, atom_l1_max_open_settle_rows=2, atom_l1_settle_within_chunk=True,
                    atom_l1_physical_close_check=False)
PREVIOUS = dict(replan_steps=16, atom_l1_monitor_every_chunks=2, atom_l1_min_motions=1, atom_l1_hold_steps=0,
                atom_l1_post_close_steps=0, atom_l1_max_close_settle_rows=10, atom_l1_max_open_settle_rows=6,
                atom_l1_settle_within_chunk=False, atom_l1_physical_close_check=True)
MEMORY = dict(atom_recent_mode="auto", atom_allow_legacy_server=False, atom_per_call_omit=True, atom_long_term_max=None)
# sha256 of the robot_policy_delegate definition + startup guidance (test_atom_l1_gripper.digest_of, memory episode)
# that the evaluated code (the parent of this change) renders for gripper mode with atom_l1_min_motions=2, atom_l1_hold_steps=24,
# atom_l1_post_close_steps=0, replan_steps=24, atom_l1_monitor_every_chunks=1, atom_l1_max_close_settle_rows=2,
# atom_l1_max_open_settle_rows=2, atom_l1_settle_within_chunk=True, atom_l1_physical_close_check=False,
# atom_per_call_omit=True (the test_atom_l1_gripper L1 base otherwise).
EVALUATED_DIGESTS = {"every": "e9931d90567bdab8b265a83ca938d1e0762b0a2789785614bdb33cf00c2fd889",
                     "suited": "20155cb90f44dcaba37574bfa2005093f4e6ff2b0722e1b6ad4e96f2176dd318"}
# The same digest on the tree before this change at its defaults with replan_steps 16 (memory episode), per
# atom_l1_use / atom_global_task: the texts of the previous defaults.
PREVIOUS_DIGESTS = {("every", "send"): "7598d25ddb1e09ea0efaffec02a7b78942fa1d6bc56fcbe93a025b1c0a58abd8",
                    ("every", "omit"): "9e35d439b5e4a6c36af65d4bd8d476839197b8fe935719e2648217265d29d4e2",
                    ("suited", "send"): "b2e6168a3ee96c9d6e9362f1e244211a6ef1179ab2d91b33acf10ab427b1a657",
                    ("suited", "omit"): "93fc0731f012cbf639aa63f9d8ca94ca11909409174fecaeb3e28ab58bb991ce"}
MON = dict(monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key", server_url="ws://h:1")
# The same digest at the pure defaults of every other mode, on the tree before this change.
OTHER_MODE_DIGESTS = {
    ("none", "delegation"): (dict(server_url="ws://h:1"),
                             "2b59958c39c08536011e14d3ac10caef1d80186476248bd776f71591d11d2b20"),
    ("pickplace_v9", "delegation"): (dict(MON, gate="pickplace_v9"),
                                     "c3249db483c2f9eb781f982dc2645f80a03ec9248b48d34f386dbb81772cfaf9"),
    ("atom_levels_v1", "delegation"): (dict(MON, **LEVELS),
                                       "176f56bcb8cec10ae19b67936fbe0f04f0d04d629d468b19ac568df26329577b"),
    ("atom_levels_v1", "episode"): (dict(MON, **LEVELS),
                                    "81d5fd0258671a8ae8923793d60427f618f1ce20c79d20b90e8894c6972e328f"),
    ("atom_levels_v1 supervisor", "episode"): (dict(MON, atom_level_updates="supervisor", **LEVELS),
                                               "c7015e8bd19dc3212ffab68f6e25c7ec35f1b9c0a6eba435b2b269d1b12fd128"),
    ("atom_l3l2_v1", "episode"): (dict(MON, adapter="atom", gate="atom_l3l2_v1", instruction_levels="l3_l2"),
                                  "3ca6ce37a9cb64ca27d7983bf7b885569c154d9776218a746c5244b959aee2f0"),
    ("atom_l1_v1 fixed", "delegation"): (dict(MON, **ATOM_L1),
                                         "0532d9f079d093f549e21c4e34dc575e9d4da4806ad5ba91c9daf346ce4c301a"),
    ("atom_l1_v1 fixed", "episode"): (dict(MON, **ATOM_L1),
                                      "cde81235e12eb53075b6a39b008ed20517bb088adf00598d70f19a5af6d58a27"),
    ("atom_l1_v1 fixed suited", "episode"): (dict(MON, atom_l1_use="suited", **ATOM_L1),
                                             "2bcbc6057d70b2004397598a41504de039f15909494ab4d161aabf695a84246b"),
}


def wall(**values):
    return Config.from_dict(dict(wall_oss=values)).wall_oss


def rendered_config(base, **values):
    return Config.from_dict(dict(features=dict(wall_oss=True), wall_oss={**base, "server_url": "ws://h:1", **values}))


def preset():
    return json.loads(PRESET.read_text())["wall_oss"]


class NewDefaults(unittest.TestCase):
    def test_default_values(self):
        defaults = Config().wall_oss
        for name, value in dict(NEW_DEFAULTS, replan_steps=None, atom_l1_monitor_every_chunks=None, **MEMORY).items():
            self.assertEqual(getattr(defaults, name), value, name)
        self.assertIsNone(Config().to_dict()["wall_oss"]["replan_steps"])

    def test_automatic_replan_steps_and_cadence(self):
        for values, expected in ((GRIPPER, (24, 1)), ({}, (16, 2)), (LEVELS, (16, 2)),
                                 (dict(ATOM_L1, atom_level_updates="fixed"), (16, 2)),
                                 (dict(adapter="atom", gate="atom_l3l2_v1", instruction_levels="l3_l2"), (16, 2))):
            settings = wall(**values)
            with self.subTest(values=values):
                self.assertEqual((settings.replan_steps, settings.atom_l1_monitor_every_chunks), (None, None))
                self.assertEqual((delegation_gate.replan_steps(settings),
                                  delegation_gate.atom_l1_monitor_every_chunks(settings)), expected)
        self.assertEqual(delegation_gate.atom_settings(wall(**GRIPPER))[0], 24)
        self.assertEqual(delegation_gate.atom_settings(wall(**GRIPPER))[7:9], (2, 24))
        self.assertEqual(delegation_gate.monitor_steps(wall(**GRIPPER)), 4 * 24)

    def test_an_explicit_value_wins(self):
        for values, expected in ((dict(replan_steps=16, atom_l1_monitor_every_chunks=2, **GRIPPER), (16, 2)),
                                 (dict(replan_steps=24, atom_l1_monitor_every_chunks=1, **LEVELS), (24, 1))):
            settings = wall(**values)
            self.assertEqual((delegation_gate.replan_steps(settings),
                              delegation_gate.atom_l1_monitor_every_chunks(settings)), expected)
        self.assertEqual(delegation_gate.replan_steps(wall(replan_steps=20)), 20)

    def test_stub_settings(self):
        self.assertEqual(delegation_gate.replan_steps(SimpleNamespace(replan_steps=20)), 20)
        self.assertEqual(delegation_gate.replan_steps(SimpleNamespace(replan_steps=None)), 16)
        self.assertEqual(delegation_gate.replan_steps(SimpleNamespace(replan_steps=None, **GRIPPER)), 24)
        self.assertEqual(delegation_gate.replan_steps(SimpleNamespace(replan_steps=None, gate="atom_l1_v1",
                                                                      atom_level_updates="gripper")), 16)
        self.assertEqual(delegation_gate.atom_l1_monitor_every_chunks(SimpleNamespace()), 2)

    def test_automatic_value_survives_load(self):
        # Config.load starts from the exported defaults; None stays automatic, so the gripper run gets 24.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "gripper.json"
            path.write_text(json.dumps(dict(version=1, wall_oss=GRIPPER)))
            settings = Config.load(path, environ={}).wall_oss
        self.assertEqual((settings.replan_steps, delegation_gate.replan_steps(settings)), (None, 24))
        self.assertEqual(delegation_gate.atom_l1_monitor_every_chunks(settings), 1)
        again = Config.from_dict(Config.from_dict(dict(wall_oss=GRIPPER)).to_dict()).wall_oss
        self.assertEqual(delegation_gate.replan_steps(again), 24)


class EvaluatedEquivalence(unittest.TestCase):
    def test_gripper_defaults_render_the_evaluated_texts(self):
        # The whole-step texts (the default with atom_l1_use suited or automatic) are checked in
        # test_atom_l1_whole_step.py; these digests are those of the texts without them.
        base = {key: value for key, value in L1.items() if key != "replan_steps"}
        for use, expected in EVALUATED_DIGESTS.items():
            cfg = rendered_config(dict(base, atom_level_updates="gripper"), atom_l1_use=use, atom_memory="episode",
                                  atom_l1_whole_step=False)
            with self.subTest(use=use):
                self.assertEqual(digest_of(cfg), expected)


class SingleMotionPreset(unittest.TestCase):
    def test_loads_validates_and_selects_the_previous_defaults(self):
        settings = Config.load(PRESET, environ={}).wall_oss
        self.assertEqual((settings.adapter, settings.gate, settings.instruction_levels, settings.atom_level_updates),
                         ("atom", "atom_l1_v1", "model_choice", "gripper"))
        for name, value in dict(PREVIOUS, **MEMORY).items():
            self.assertEqual(getattr(settings, name), value, name)
        self.assertEqual(delegation_gate.atom_settings(settings)[0], 32)
        self.assertEqual(delegation_gate.atom_settings(settings)[7:], (1, 0))

    def test_renders_the_texts_of_the_previous_defaults(self):
        values = preset()
        for (use, task), expected in PREVIOUS_DIGESTS.items():
            cfg = rendered_config(L1, **values, atom_l1_use=use, atom_global_task=task, atom_memory="episode")
            with self.subTest(use=use, task=task):
                self.assertEqual(digest_of(cfg), expected)
        # DEFAULT_TEXT_DIGESTS were rendered with the test base's replan_steps 24.
        for (updates, use, task, extra), expected in DEFAULT_TEXT_DIGESTS.items():
            if updates != "gripper":
                continue
            cfg = rendered_config(L1, **{**values, "replan_steps": 24, "atom_l1_use": use, "atom_global_task": task,
                                         "atom_memory": "episode", **dict(extra)})
            with self.subTest(use=use, task=task, extra=extra):
                self.assertEqual(digest_of(cfg), expected)


class Validation(unittest.TestCase):
    def test_non_default_values_need_gripper_mode(self):
        fixed = dict(ATOM_L1)
        for name, value, error in (
                ("atom_l1_physical_close_check", True, "physical_close_check_requires_gate_atom_l1_v1"),
                ("atom_l1_settle_within_chunk", False, "settle_within_chunk_requires_gate_atom_l1_v1"),
                ("atom_l1_min_motions", 1, "min_motions_and_hold_steps_require_atom_level_updates_gripper"),
                ("atom_l1_hold_steps", 0, "min_motions_and_hold_steps_require_atom_level_updates_gripper"),
                ("atom_l1_post_close_steps", 24, "post_close_steps_requires_gate_atom_l1_v1")):
            for base in (fixed, LEVELS, {}):
                with self.subTest(name=name, base=base), self.assertRaisesRegex(ConfigError,
                                                                                "wall_oss_atom_l1_" + error):
                    wall(**{**base, name: value})
            wall(**{**GRIPPER, name: value, **({"atom_l1_hold_steps": 0} if name == "atom_l1_min_motions" else {})})
        with self.assertRaisesRegex(ConfigError, "wall_oss_atom_l1_hold_steps_requires_atom_l1_min_motions_2"):
            wall(atom_l1_min_motions=1, **GRIPPER)
        wall(atom_l1_min_motions=1, atom_l1_hold_steps=0, **GRIPPER)
        wall(atom_l1_hold_steps=30, **GRIPPER)

    def test_other_modes_validate_and_render_as_before(self):
        Config()
        for (mode, memory), (values, expected) in OTHER_MODE_DIGESTS.items():
            cfg = Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(
                values, **({"atom_memory": memory} if values.get("adapter") == "atom" else {}))))
            with self.subTest(mode=mode, memory=memory):
                self.assertEqual(delegation_gate.atom_settings(cfg.wall_oss)[7:], (1, 0))
                self.assertEqual(digest_of(cfg), expected)


if __name__ == "__main__":
    unittest.main()
