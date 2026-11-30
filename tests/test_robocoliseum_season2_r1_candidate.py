"""Season II round 1 candidate arm: the texts and motion switches together (branch s2-r1)."""
import unittest

from auriga.core.config import Config, ConfigError
from test_robocoliseum_finemanip import CRSB
import test_robocoliseum_season2_switches as season2

ON_ARM = {"chunk_dispatch": True, "finalize_episode_done": True, "hold_chunk_rows": 60,
          "evaluator_semantics_notes": True, "evaluator_notes_season2": True, "forward_segments": True,
          "task_mechanism_notes": True, "keepalive_notice": True, "keepalive_hold_gripper": "commanded",
          "s2_manipulation_guidance": True}
TEXTS = {"keepalive_notice_version": "v2", "s2_manipulation_guidance_version": "v2",
         "task_mechanism_notes_version": "v3", "evaluator_notes_season2_finemanip": True,
         "evaluator_notes_season2_finemanip_version": "v2", "program_run_libraries_note": True}
MOTION = {"grasp_settle_rows": 60, "grasp_outcome_receipts": True, "grasp_outcome_version": "v2",
          "grasp_empty_gap_rad": 0.003, "motion_risk_report": True, "motion_risk_near_reference": "descent",
          "ik_jaw_symmetry": "report", "ik_jaw_symmetry_after_preview": True, "jaw_axis_report": True,
          "blocked_contact_receipts": True}
CANDIDATE_90D = {**ON_ARM, **TEXTS, **MOTION, "pinch_point": True}
CANDIDATE_OMNIPICKER = {**ON_ARM, **TEXTS, **MOTION}


class CandidateConfigTests(unittest.TestCase):
    def test_candidate_arm_validates_on_both_embodiments(self):
        rc = Config.from_dict({"robocoliseum": {**CRSB, **CANDIDATE_90D}}).robocoliseum
        for key, value in CANDIDATE_90D.items():
            self.assertEqual(getattr(rc, key), value, key)
        rc = Config.from_dict({"robocoliseum": dict(CANDIDATE_OMNIPICKER, keepalive_hold_s=110)}).robocoliseum
        self.assertFalse(rc.pinch_point)
        with self.assertRaisesRegex(ConfigError, "pinch_point_is_g2_crsb_90d_only"):
            Config.from_dict({"robocoliseum": CANDIDATE_90D})


class CandidateWorkbenchTests(season2.Season2WorkbenchTests):
    """The W4 workbench start path with every round-1 switch on (omnipicker task)."""

    def test_all_new_switches_off_keep_prompt_and_instructions_identical(self):
        pass

    def test_switches_on_reach_the_task_text_and_instructions(self):
        pass

    def test_forward_segments_without_segments_records_not_delivered(self):
        pass

    def test_motion_switches_leave_the_texts_arm_unchanged(self):
        texts_on = dict(ON_ARM, keepalive_hold_s=110, w34_profile="v4a", **TEXTS)
        base, base_instructions = self.start(texts_on, task=season2.TRASH)
        record, instructions = self.start(dict(texts_on, **MOTION), task=season2.TRASH)
        self.assertEqual(record["prompt"], base["prompt"])
        self.assertEqual(record["task_mechanism_notes"], base["task_mechanism_notes"])
        self.assertEqual(record["task_mechanism_notes"]["version"], "v3")
        # The texts-arm sentences survive the motion switches; robot_information gains only jaw_axes.
        for text in ("end the approach at the pre-grasp pose", "a closing gripper needs about 60 rows",
                     "numpy and scipy can be imported inside program_run"):
            self.assertIn(text, base_instructions)
            self.assertIn(text, instructions)
        self.assertNotIn('"jaw_axes"', base_instructions)
        self.assertIn('"jaw_axes"', instructions)


if __name__ == "__main__":
    unittest.main()
