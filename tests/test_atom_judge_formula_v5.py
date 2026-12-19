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


if __name__ == "__main__":
    unittest.main()
