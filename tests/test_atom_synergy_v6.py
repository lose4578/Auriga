"""Unit tests for Atom Synergy v6 (physical boundary gate, 0-step L3->L2+L1 counterfactual rescue, & circuit breaker)."""
import json
from pathlib import Path
import unittest

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate, delegation_gate
from auriga.runtime.tools.builtins import create_registry
from test_atom_delegate import RecordingPolicy
from test_atom_l1_gripper import GRASP, GRIP, PLACE, SUB, ends
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, temporary


BENCHMARK_TASK_NAMES = (
    "arrange_largest_number", "classify_objects", "classify_objects_by_language", "deposit_coin",
    "fasten_screws", "fill_egg_holder", "fill_pen_holder", "fold_clothes", "hang_mugs",
    "insert_tubes", "make_toast", "organize_table", "pack_objects_into_box", "plug_in_charger",
    "pour_by_language", "pour_liquid_into_cup", "put_bottles_into_dustbin", "sort_nesting_dolls_by_size",
    "stack_bowls", "store_laptop_and_headphones", "store_tools_in_toolbox", "sweep_blocks",
    "build_tower", "play_stacking_toy",
)


class SynergyV6ConfigAndGateCheck(unittest.TestCase):
    def test_defaults_omitted_and_validation_enforced(self):
        default_wall = Config().to_dict().get("wall_oss", {})
        for key in ("atom_synergy_v6", "atom_mc_omit_l3_fallback",
                    "atom_mc_omit_l3_min_probability", "atom_mc_calibration_bias_omit_l3",
                    "atom_max_non_progress_calls"):
            self.assertNotIn(key, default_wall)

        with self.assertRaises(ConfigError):
            Config.from_dict(dict(wall_oss=dict(GRIP, atom_synergy=True, atom_synergy_v6=True)))
        with self.assertRaises(ConfigError):
            Config.from_dict(dict(wall_oss=dict(GRIP, atom_mc_omit_l3_fallback=True)))

        # Legacy atom_settings tuple length unchanged when atom_synergy_v6 is False.
        v5_cfg = Config.from_dict(dict(wall_oss=dict(
            GRIP, atom_synergy=True, atom_synergy_v4=True, atom_grasp_snap="exec",
        )))
        v5_tuple = delegation_gate.atom_settings(v5_cfg.wall_oss)
        self.assertEqual(len(v5_tuple), 17)
        self.assertFalse(delegation_gate.synergy_v6_enabled(v5_tuple))

        # Preset configs/atom-synergy-v6-mc3000.json loads cleanly and activates element 17.
        preset_path = Path(__file__).resolve().parents[1] / "configs" / "atom-synergy-v6-mc3000.json"
        doc = json.loads(preset_path.read_text(encoding="utf-8"))
        doc["wall_oss"].update(
            server_url="ws://127.0.0.1:19658",
            monitor_base_url="http://127.0.0.1:9999/v1",
            monitor_key_file="/tmp/key",
        )
        v6_cfg = Config.from_dict(doc)
        self.assertAlmostEqual(v6_cfg.wall_oss.atom_mc_calibration_bias_omit_l3, -0.35)
        v6_tuple = delegation_gate.atom_settings(v6_cfg.wall_oss)
        self.assertEqual(len(v6_tuple), 18)
        self.assertTrue(delegation_gate.synergy_v6_enabled(v6_tuple))

    def test_v6_gate_texts_are_task_agnostic(self):
        tool_text, dev_text = atom_delegation_gate._render_synergy_v6(
            steps=144, every=48, streak=2, fraction=0.8, memory="episode",
            global_task="send", post_close=24, min_takeover=44,
        )
        help_blob = " ".join(atom_delegation_gate.FIELD_HELP_L1_SYNERGY_V6.values())
        combined = f"{tool_text}\n{dev_text}\n{help_blob}".lower()
        for task_name in BENCHMARK_TASK_NAMES:
            self.assertNotIn(task_name, combined, f"Forbidden task name {task_name} found in Synergy v6 text!")
        self.assertIn("pouring", combined)
        self.assertIn("omit_global_task=true", combined)


class OmitL3CounterfactualRescueCheck(DelegationFixture):
    def _make_v6_harness(self, policy):
        h, _ = self.harness(
            temporary(self), policy,
            wall_oss=dict(
                GRIP,
                atom_synergy=True,
                atom_synergy_v4=True,
                atom_synergy_v6=True,
                atom_l1_min_motions=1,
                atom_l1_hold_steps=0,
                atom_mc_min_probability=0.28,
                atom_mc_prompt="as_sent",
                atom_mc_gate_inferences=1,
                atom_mc_remaining_steps_mode="call_budget_capped",
                atom_mc_calibration_temperature=3.171,
                atom_mc_calibration_bias=-1.7285,
                atom_mc_omit_l3_fallback=True,
                atom_mc_omit_l3_min_probability=0.34,
            ),
            robot_class=CameraRobot,
        )
        h.tool_registry = create_registry((), runtime=h)
        h.delegate_monitor = FakeMonitor(["done", "done"])
        return h

    def test_rescues_when_omitting_ood_l3_restores_high_confidence(self):
        class OodL3Policy(RecordingPolicy):
            def __init__(self):
                super().__init__()
                self.seen = []

            def infer(self, capture_paths, instruction, task_instruction="<not passed>", *, task_levels=None, **extra):
                omit = bool((task_levels or {}).get("omit_global_task"))
                cf = bool(extra.get("counterfactual"))
                self.seen.append((omit, cf, instruction))
                out = super().infer(capture_paths, instruction, task_instruction)
                return dict(out, q_l2=(0.68 if omit else 0.01))

        pol = OodL3Policy()
        h = self._make_v6_harness(pol)
        resp = self.delegate(
            h, call="r1", sub_task=SUB, left_arm_motion=GRASP,
            next_motions=[dict(left_arm_motion=PLACE, **ends("open"))], **ends("close"),
        )
        self.assertTrue(resp.success, resp.data)
        rec = resp.data["receipt"]
        self.assertEqual(rec["stop_reason"], "monitor_done")
        self.assertGreater(rec["policy_steps_used"], 0)
        # First call had omit=False (q=0.01), counterfactual probe had omit=True & cf=True (q=0.68 -> rescued!).
        self.assertEqual(pol.seen[0][0:2], (False, False))
        self.assertEqual(pol.seen[1][0:2], (True, True))
        self.assertNotIn("Global Task:", rec["atom_mc"]["inferences"][0].get("prompt_preview", ""))

    def test_still_rejects_at_zero_steps_when_physical_motion_also_low_confidence(self):
        class TrulyOodPolicy(RecordingPolicy):
            def infer(self, capture_paths, instruction, task_instruction="<not passed>", *, task_levels=None, **extra):
                out = super().infer(capture_paths, instruction, task_instruction)
                return dict(out, q_l2=0.05)

        pol = TrulyOodPolicy()
        h = self._make_v6_harness(pol)
        resp = self.delegate(h, call="r2", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        self.assertTrue(resp.success, resp.data)
        rec = resp.data["receipt"]
        self.assertEqual(rec["status"], "rejected")
        self.assertEqual(rec["stop_reason"], "atom_low_confidence")
        self.assertEqual(rec["policy_steps_used"], 0)


class NonProgressCircuitBreakerCheck(DelegationFixture):
    def test_circuit_breaker_fast_rejects_after_two_zero_progress_calls(self):
        class LowConfPolicy(RecordingPolicy):
            def __init__(self):
                super().__init__()
                self.infer_count = 0

            def infer(self, capture_paths, instruction, task_instruction="<not passed>", **extra):
                self.infer_count += 1
                out = super().infer(capture_paths, instruction, task_instruction)
                return dict(out, q_l2=0.02)

        pol = LowConfPolicy()
        h, _ = self.harness(
            temporary(self), pol,
            wall_oss=dict(
                GRIP,
                atom_synergy=True,
                atom_synergy_v4=True,
                atom_synergy_v6=True,
                atom_l1_min_motions=1,
                atom_l1_hold_steps=0,
                atom_mc_min_probability=0.28,
                atom_mc_prompt="as_sent",
                atom_mc_gate_inferences=1,
                atom_max_non_progress_calls=2,
            ),
            robot_class=CameraRobot,
        )
        h.tool_registry = create_registry((), runtime=h)
        h.delegate_monitor = FakeMonitor([])

        r1 = self.delegate(h, call="cb1", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        self.assertEqual(r1.data["receipt"]["stop_reason"], "atom_low_confidence")
        self.assertEqual(pol.infer_count, 1)

        r2 = self.delegate(
            h, call="cb2", sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
            subtask_queue=[dict(sub_task=SUB, left_arm_motion=PLACE, **ends("open"))],
        )
        self.assertEqual(r2.data["receipt"]["stop_reason"], "atom_low_confidence")
        self.assertEqual(pol.infer_count, 2)
        guidance2 = r2.data["receipt"]["next_action_guidance"]
        self.assertIn("circuit-breaker engaged", guidance2.lower())
        self.assertNotIn("resume them via robot_policy_delegate", guidance2)

        # 3rd call is short-circuited at 0 policy inferences and 0 sim steps, passing output contract cleanly.
        r3 = self.delegate(
            h, call="cb3", sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
            subtask_queue=[dict(sub_task=SUB, left_arm_motion=PLACE, **ends("open"))],
        )
        self.assertTrue(r3.success, r3.data)
        self.assertEqual(pol.infer_count, 2)
        self.assertEqual(r3.data["receipt"]["inference_calls"], 0)
        self.assertEqual(r3.data["receipt"]["policy_steps_used"], 0)
        self.assertEqual(r3.data["receipt"]["status"], "rejected")
        self.assertIn("circuit-breaker active", r3.data["receipt"]["stop_detail"])


if __name__ == "__main__":
    unittest.main()
