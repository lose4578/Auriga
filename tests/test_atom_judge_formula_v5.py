"""Unit tests for Atom 100k Judge formula decoupling (S3b hazard priors, calibrated adaptive budget, takeover brake)."""
import math
import unittest

from auriga.core.config import Config, ConfigError
from auriga.runtime.policy import trajectory_fusion as tf
from auriga.runtime.policy.confidence_signals import _logit, assess_chunk_health, calibrate_probability
from test_atom_l1_gripper import GRASP, GRIP, PLACE, SUB, ends
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, temporary
from test_trajectory_fusion import MovingPolicy


def _straight_rows(n=24, step=0.004):
    return [
        dict(
            left_ee_pose=[0.30 + step * i, 0.15, 0.85, 1.0, 0.0, 0.0, 0.0],
            right_ee_pose=[0.30, -0.20, 0.85, 1.0, 0.0, 0.0, 0.0],
            left_ee_joint_state=[1.0],
            right_ee_joint_state=[1.0],
        )
        for i in range(n)
    ]


class HazardPriorDecouplingCheck(unittest.TestCase):
    def test_default_matches_legacy_70k_constants(self):
        rows = _straight_rows()
        default_health = assess_chunk_health(rows, ("left",), q_raw=0.35, q_start_raw=0.35)
        explicit_70k = assess_chunk_health(
            rows, ("left",), q_raw=0.35, q_start_raw=0.35,
            mc_logit_mean=0.9817, mc_logit_std=2.1920, mc_drop_mean=0.0984, mc_drop_std=0.1993,
        )
        self.assertEqual(default_health["p_hazard"], explicit_70k["p_hazard"])

    def test_100k_prior_eliminates_false_hazard_inflation(self):
        rows = _straight_rows()
        # A healthy 100k Judge score at its natural mean (q_raw = 0.35, logit = -0.6190) was penalized under 70k priors.
        q_100k_mean = 0.35
        legacy = assess_chunk_health(rows, ("left",), q_raw=q_100k_mean, q_start_raw=q_100k_mean)
        adapted = assess_chunk_health(
            rows, ("left",), q_raw=q_100k_mean, q_start_raw=q_100k_mean,
            mc_logit_mean=_logit(q_100k_mean), mc_logit_std=1.65, mc_drop_mean=0.06, mc_drop_std=0.15,
        )
        self.assertLess(adapted["p_hazard"], legacy["p_hazard"])
        # At its own mean logit and mean q_drop, the 100k Judge has zero confidence penalty relative to neutral.
        adapted_at_mean_drop = assess_chunk_health(
            rows, ("left",), q_raw=q_100k_mean, q_start_raw=q_100k_mean + 0.06,
            mc_logit_mean=_logit(q_100k_mean), mc_logit_std=1.65, mc_drop_mean=0.06, mc_drop_std=0.15,
        )
        neutral = assess_chunk_health(
            rows, ("left",), q_raw=None, q_start_raw=None,
            mc_logit_mean=_logit(q_100k_mean), mc_logit_std=1.65, mc_drop_mean=0.06, mc_drop_std=0.15,
        )
        self.assertAlmostEqual(adapted_at_mean_drop["p_hazard"], neutral["p_hazard"], places=4)


class TakeoverBrakeSuppressionCheck(DelegationFixture):
    def test_brake_applies_flag(self):
        self.assertTrue(tf.brake_applies("exec", "monitor_takeover", brake_on_takeover=True))
        self.assertFalse(tf.brake_applies("exec", "monitor_takeover", brake_on_takeover=False))
        for normal_stop in ("monitor_done", "max_policy_steps", "motions_done"):
            self.assertTrue(tf.brake_applies("exec", normal_stop, brake_on_takeover=False))

    def test_config_validation_and_default_omission(self):
        default_doc = Config().to_dict()
        self.assertNotIn("fusion_brake_on_takeover", default_doc.get("wall_oss", {}))
        self.assertNotIn("atom_mc_hazard_logit_mean", default_doc.get("wall_oss", {}))
        self.assertNotIn("atom_adaptive_budget_use_calibrated", default_doc.get("wall_oss", {}))
        with self.assertRaises(ConfigError):
            Config.from_dict(dict(wall_oss=dict(adapter="wallx", fusion_brake_on_takeover=False)))

    def test_delegation_skips_brake_on_emergency_takeover_when_disabled(self):
        from auriga.runtime.tools.builtins import create_registry

        def run_case(monitor_verdict, brake_on_takeover):
            policy = MovingPolicy([])
            harness, robot = self.harness(
                temporary(self), policy,
                wall_oss=dict(
                    GRIP, atom_l1_monitor_every_chunks=1,
                    fusion_mode="exec", fusion_brake_on_takeover=brake_on_takeover,
                ),
                robot_class=CameraRobot,
            )
            harness.tool_registry = create_registry((), runtime=harness)
            harness.delegate_monitor = FakeMonitor([monitor_verdict])
            resp = self.delegate(
                harness, call="g1", sub_task=SUB, left_arm_motion=GRASP,
                next_motions=[dict(left_arm_motion=PLACE, **ends("open"))], **ends("close"),
            )
            self.assertTrue(resp.success, resp.data)
            return robot, resp.data["receipt"]

        robot_tk_on, rec_tk_on = run_case("takeover", True)
        robot_tk_off, rec_tk_off = run_case("takeover", False)
        self.assertEqual(rec_tk_on["stop_reason"], "monitor_takeover")
        self.assertEqual(rec_tk_off["stop_reason"], "monitor_takeover")
        # With brake_on_takeover=True: 1 policy chunk + 1 brake chunk = 2 robot batches; False: immediate stop (1 batch).
        self.assertEqual(len(robot_tk_on.received), 2)
        self.assertEqual(len(robot_tk_off.received), 1)


class CalibratedAdaptiveBudgetCheck(unittest.TestCase):
    def test_calibration_unlocks_healthy_100k_judge_score(self):
        # Raw q = 0.36 is < legacy 0.45 raw floor, but with prior-aligned bias (+0.65, T=1.25) calibrated_p = 0.515 >= 0.34.
        p_cal = calibrate_probability(0.36, temperature=1.25, logit_bias=0.65)
        self.assertGreater(p_cal, 0.45)
        cfg = Config.from_dict(dict(wall_oss=dict(
            GRIP,
            atom_mc_min_probability=0.18,
            atom_mc_soft_warn_probability=0.34,
            atom_mc_calibration_temperature=1.25,
            atom_mc_calibration_bias=0.65,
            atom_adaptive_budget_multiplier=1.5,
            atom_adaptive_budget_use_calibrated=True,
        )))
        self.assertTrue(cfg.wall_oss.atom_adaptive_budget_use_calibrated)
        self.assertAlmostEqual(cfg.wall_oss.atom_mc_calibration_bias, 0.65)


class MacroL3L2WholeTaskMcFallbackCheck(DelegationFixture):
    def test_l3_l2_whole_task_skips_mc_scoring_while_subtask_scores(self):
        from test_atom_delegate import RecordingPolicy, STEP

        class L2OnlyScoredPolicy(RecordingPolicy):
            def __init__(self):
                super().__init__()
                self.mc_calls = []

            def infer(self, capture_paths, instruction, task_instruction="<not passed>", **mc):
                self.mc_calls.append(dict(mc))
                out = super().infer(capture_paths, instruction, task_instruction)
                if "mc_remaining_steps" in mc:
                    out = dict(out, q_l2=0.85, l3_sent=True)
                return out

        def make_harness(pol):
            h, _ = self.harness(
                temporary(self), pol,
                wall_oss=dict(
                    adapter="atom", gate="pickplace_v9", instruction_levels="l3_l2",
                    replan_steps=16, atom_mc_min_probability=0.25, atom_mc_prompt="as_sent",
                ),
            )
            h.delegate_monitor = FakeMonitor([])
            return h

        # 1) Whole-episode instruction == native task_instruction (no L2 subtask): executes cleanly without mc kwargs.
        policy_whole = L2OnlyScoredPolicy()
        h_whole = make_harness(policy_whole)
        native = h_whole.actor_presentation.present_text(h_whole.latest["task_instruction"]).strip()
        whole = self.delegate(h_whole, instruction=native, max_policy_steps=16)
        self.assertTrue(whole.success, whole.data)
        self.assertEqual(whole.data["receipt"]["stop_reason"], "max_policy_steps")
        self.assertEqual(policy_whole.mc_calls[0], {})

        # 2) Distinct L2 subtask instruction != native: sends mc_remaining_steps + mc_prompt='as_sent' and records q_l2.
        policy_sub = L2OnlyScoredPolicy()
        h_sub = make_harness(policy_sub)
        sub = self.delegate(h_sub, instruction=STEP, max_policy_steps=16)
        self.assertTrue(sub.success, sub.data)
        self.assertEqual(policy_sub.mc_calls[0].get("mc_prompt"), "as_sent")
        self.assertEqual(sub.data["receipt"]["atom_mc"]["q_l2_first"], 0.85)


class ParetoVlaFallbackFinalizerCheck(DelegationFixture):
    def test_vla_fallback_executes_remaining_steps_with_zero_monitor_calls(self):
        from test_atom_delegate import RecordingPolicy

        policy = RecordingPolicy()
        harness, robot = self.harness(
            temporary(self), policy,
            wall_oss=dict(
                adapter="atom", gate="pickplace_v9", instruction_levels="l3_l2",
                replan_steps=16, atom_pareto_tier="vla_primary",
                atom_max_actor_calls=2, atom_finalize_on_call_cap=True,
                atom_finalize_vla_fallback=True,
            ),
            step_limit=48,
        )
        mon = FakeMonitor(["normal", "normal", "normal"])
        harness.delegate_monitor = mon
        summary = harness.finalize_to_native_terminal(reason="atom_pareto_call_cap")
        self.assertTrue(summary["vla_fallback_attempted"])
        self.assertEqual(summary["vla_fallback_steps"], 48)
        self.assertEqual(len(mon.calls), 0)
        self.assertEqual(len(robot.received), 3)


if __name__ == "__main__":
    unittest.main()
