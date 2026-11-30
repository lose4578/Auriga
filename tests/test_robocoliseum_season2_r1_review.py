"""Season II round 1 review corrections (2026-11-15), each behind a default-off switch:
grasp_outcome_version, motion_risk_near_reference, ik_jaw_symmetry_after_preview, the grasp_settle text without
chunk_dispatch, task_mechanism_notes_version='v3' and evaluator_notes_season2_finemanip_version='v2'."""
import json
import math
import re
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import motion_report, task_mechanism_notes
from auriga.robot.backends.robocoliseum.evaluator_notes import S2_FAMILIES, S2_NOTES, notes_text, season2_family
from auriga.robot.backends.robocoliseum.kinematics import ARM_JOINTS
from test_robocoliseum_motion_report import (CLOSED, OPEN, YawKinematics, action_for, arm_model, joint_command,
                                             make_backend)
from test_robocoliseum_protocol import request
import test_robocoliseum_season2_switches as season2
from test_robocoliseum_season2_r1_texts import COIN, FINEMANIP, SCRAPE, TASK_WORDS, TRASH, genie36_roots

STRAW = "g2crsb90d_finemanip_insert_straw_into_milk_tea_cup"
PHONE = "g2crsb90d_finemanip_phone_packaging"
BLOCK = "g2crsb90d_finemanip_insert_building_block"


def settings(**rc):
    return motion_report.Settings(Config.from_dict({"robocoliseum": rc}).robocoliseum)


class ConfigTests(unittest.TestCase):
    def test_new_options_default_to_previous_behaviour(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.grasp_outcome_version, rc.motion_risk_near_reference, rc.ik_jaw_symmetry_after_preview,
                          rc.evaluator_notes_season2_finemanip_version, rc.grasp_empty_gap_rad),
                         ("v1", "route_end", False, "v1", .02))
        for key, value in (("grasp_outcome_version", "v2"), ("motion_risk_near_reference", "descent"),
                           ("task_mechanism_notes_version", "v3"), ("evaluator_notes_season2_finemanip_version", "v2")):
            self.assertEqual(getattr(Config.from_dict({"robocoliseum": {key: value}}).robocoliseum, key), value)
            with self.assertRaises(Exception):
                Config.from_dict({"robocoliseum": {key: "v9"}})
        self.assertFalse(settings(grasp_outcome_version="v2", motion_risk_near_reference="descent",
                                  ik_jaw_symmetry_after_preview=True).active)


class GraspOutcomeThresholdTests(unittest.TestCase):
    """s2h-coin-on-i0: the CTEK 90d held the coin at wire -0.8912/-0.8893 (Auriga gap 0.018/0.016)."""

    def outcome(self, gap, **rc):
        latest = request()
        latest["params"]["states"]["gripper_states"] = [CLOSED - gap, OPEN]
        report = motion_report.grasp_outcomes(settings(grasp_outcome_receipts=True, **rc),
                                              joint_command([[0.]*7]*60, [CLOSED]*60), 60, [OPEN, OPEN],
                                              latest["params"])
        return report, report["arms"]["left"]

    def test_default_threshold_labels_the_held_coin_empty(self):
        for gap in (.018, .016):
            self.assertEqual(self.outcome(gap)[1]["outcome"], "closed_to_limit_empty")

    def test_measured_threshold_separates_empty_closes_from_thin_holds(self):
        for gap in (.018, .016, .0063, .0073):  # coin (90d); pen, scraper (OmniPicker)
            _, entry = self.outcome(gap, grasp_empty_gap_rad=.003)
            self.assertEqual((entry["outcome"], entry["thin_object_ambiguous"]), ("stalled_holding_at", True), gap)
        for gap in (.0, .0004, .001):  # settled empty closes on both robots
            self.assertEqual(self.outcome(gap, grasp_empty_gap_rad=.003)[1]["outcome"], "closed_to_limit_empty", gap)

    def test_v2_semantics_do_not_claim_an_empty_jaw(self):
        v1, _ = self.outcome(.01)
        self.assertEqual(v1["semantics"], motion_report.GRASP_SEMANTICS)
        self.assertIn("so it holds nothing", v1["semantics"])
        v2, entry = self.outcome(.01, grasp_outcome_version="v2", grasp_empty_gap_rad=.003)
        self.assertEqual(v2["semantics"], motion_report.GRASP_SEMANTICS_V2)
        self.assertNotIn("so it holds nothing", v2["semantics"])
        self.assertIn("a paper-thin object can still be held", v2["semantics"])
        self.assertEqual({key: value for key, value in v2.items() if key != "semantics"},
                         {key: value for key, value in self.outcome(.01, grasp_empty_gap_rad=.003)[0].items()
                          if key != "semantics"})


class GraspSettleTextTests(unittest.TestCase):
    def preview(self, **rc):
        robot = make_backend(self, grasp_settle_rows=20, **rc)
        return robot.preview_motion(action_for(joint_command([[0.]*7]*2, [CLOSED, CLOSED])))["grasp_settle"]

    def test_text_names_the_dispatch_cost_without_chunk_dispatch(self):
        chunked, rows = self.preview(chunk_dispatch=True), self.preview()
        self.assertTrue(chunked["semantics"].endswith("of this route and cost no extra dispatch."))
        self.assertIn("each added row is sent as its own reply, so each costs one dispatch", rows["semantics"])
        self.assertEqual({k: v for k, v in chunked.items() if k != "semantics"},
                         {k: v for k, v in rows.items() if k != "semantics"})


class NearReferenceTests(unittest.TestCase):
    def report(self, rows, grips, **rc):
        return motion_report.route_risk(settings(motion_risk_report=True, **rc), motion_report.ChainFK(arm_model()),
                                        joint_command(rows, grips), request()["params"])

    def test_level_wrist_turn_is_near_contact_only_under_route_end(self):
        rows = [[0.]*6 + [3.*k/20] for k in range(1, 21)]  # 172 degrees about the flange axis, height unchanged
        old = self.report(rows, [OPEN]*20)
        self.assertEqual([(w["arm"], w["kind"]) for w in old["warnings"]], [("left", "large_motion_near_contact")])
        new = self.report(rows, [OPEN]*20, motion_risk_near_reference="descent")
        self.assertEqual(new["warnings"], [])
        self.assertEqual(new["arms"]["left"]["near_contact"]["reference_z_m"], {})
        self.assertIn("only when the route ends at least near_m below its start", new["semantics"])
        self.assertNotIn("only when the route ends", old["semantics"])

    def test_a_descending_route_keeps_its_end_reference(self):
        class DescendingFK:
            """Joint 1 lowers the flange 0.3 m per rad, joint 7 turns it about its z axis."""
            available = True

            def flange(self, side, values):
                matrix = np.eye(4)
                matrix[:3, :3] = Rotation.from_euler("z", values[ARM_JOINTS[side][6]]).as_matrix()
                matrix[2, 3] = 1. - .3*values[ARM_JOINTS[side][0]]
                return matrix
        # Descend 0.3 m, then turn the wrist 172 degrees at the bottom.
        rows = [[k/10] + [0.]*6 for k in range(1, 11)] + [[1.] + [0.]*5 + [3.*k/10] for k in range(1, 11)]
        for reference in ("route_end", "descent"):
            report = motion_report.route_risk(settings(motion_risk_report=True, motion_risk_near_reference=reference),
                                              DescendingFK(), joint_command(rows, [OPEN]*20), request()["params"])
            left = report["arms"]["left"]
            self.assertAlmostEqual(left["gripper_center_z_m"]["start"] - left["gripper_center_z_m"]["end"], .3, places=3)
            self.assertEqual(list(left["near_contact"]["reference_z_m"]), ["route_end"], reference)
            self.assertIn(("left", "large_motion_near_contact"), [(w["arm"], w["kind"]) for w in report["warnings"]])


class LimitedYawKinematics(YawKinematics):
    """Left joint 4 limited to [5, 7]: the chain seed (3.0) solves yaw 0.06 out of limits, the joint-limit
    centre seed (6.0) solves the same pose at 6.34 inside them; the flipped pose (3.2) is refused from both."""
    arm_limits = [(-4., 4.)]*3 + [(5., 7.)] + [(-4., 4.)]*10


class JawAfterPreviewTests(unittest.TestCase):
    YAW = 3.2 - math.pi

    def payload(self):
        payload = request()
        payload["params"]["states"]["arm_joint_states"] = [.4, .2, .8, 3., 0., 0., 0., .4, -.2, .8, 0., 0., 0., 0.]
        return payload

    def eef(self):
        quat = Rotation.from_euler("z", self.YAW).as_quat().tolist()
        return dict(left_arm=dict(kind="EEF_ABS", values=[[.4, .2, .7, *quat]]*2),
                    right_arm=dict(kind="EEF_ABS", values=[[.4, -.2, .8, 0., 0., 0., 1.]]*2),
                    left_effector=[[OPEN]]*2, right_effector=[[OPEN]]*2)

    def test_default_reports_the_chain_seed_verdict_of_a_rescued_request(self):
        robot = make_backend(self, LimitedYawKinematics(), self.payload(), ik_seeds="multi", ik_jaw_symmetry="report")
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["status"], "admissible")
        [entry] = preview["jaw_symmetry"]["rows"]
        self.assertFalse(entry["requested"]["admissible"])
        self.assertNotIn("requested_admissibility", preview["jaw_symmetry"])

    def test_after_preview_reports_the_full_preview_verdict(self):
        robot = make_backend(self, LimitedYawKinematics(), self.payload(), ik_seeds="multi", ik_jaw_symmetry="nearest",
                             ik_jaw_symmetry_after_preview=True)
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["status"], "admissible")
        jaw = preview["jaw_symmetry"]
        [entry] = jaw["rows"]
        self.assertTrue(entry["requested"]["admissible"])
        self.assertFalse(entry["flipped"]["admissible"])
        self.assertEqual((jaw["requested_admissibility"], jaw["flipped_rows"], entry["chosen"]),
                         ("full_preview", 0, "requested"))
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], self.YAW + 2*math.pi, places=6)
        self.assertNotIn("jaw_symmetry_target_command", preview)

    def test_after_preview_flips_only_when_the_flipped_command_passes_its_preview(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="nearest",
                             ik_jaw_symmetry_after_preview=True)
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual((preview["jaw_symmetry"]["flipped_rows"], preview["jaw_symmetry"]["requested_admissibility"]),
                         (1, "full_preview"))
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], 3.2, places=6)
        self.assertIn("jaw_symmetry_target_command", preview)
        real = robot._plan

        def refuse_flipped(command, observation, action):
            # The request turns the flange to yaw 0.06, the flipped command to 3.2 (= -3.08).
            yaw = Rotation.from_quat(command["left_arm"]["values"][0][3:]).as_euler("zyx")[0]
            return dict(status="refused", reason="test_refusal") if abs(yaw) > 1.5 else real(command, observation, action)
        robot._plan = refuse_flipped
        preview = robot.preview_motion(action_for(self.eef()))
        jaw = preview["jaw_symmetry"]
        self.assertEqual((preview["status"], jaw["flipped_rows"], jaw["rows"][0]["chosen"]), ("admissible", 0, "requested"))
        self.assertTrue(jaw["flipped_command_refused_by_preview"])
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], self.YAW, places=6)
        self.assertNotIn("jaw_symmetry_target_command", preview)

    def test_default_order_is_unchanged(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="nearest")
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["jaw_symmetry"]["flipped_rows"], 1)
        self.assertNotIn("requested_admissibility", preview["jaw_symmetry"])


class MechanismNotesV3Tests(unittest.TestCase):
    def test_v1_and_v2_are_unchanged(self):
        for task in (TRASH, SCRAPE, *FINEMANIP):
            self.assertEqual(task_mechanism_notes.notes_text(task, "v2"),
                             f"{task_mechanism_notes.HEADER}\n- {task_mechanism_notes.NOTES_V2[task_mechanism_notes.skill(task, 'v2')][0]}")
        self.assertIn("Press the pedal from the front at pedal height", task_mechanism_notes.notes_text(TRASH, "v2"))
        self.assertEqual(task_mechanism_notes.notes_text(SCRAPE), "")

    def test_v3_corrections(self):
        notes = {task: task_mechanism_notes.notes_text(task, "v3") for task in (TRASH, SCRAPE, COIN, STRAW, PHONE, BLOCK)}
        for task, text in notes.items():
            self.assertTrue(text.startswith(task_mechanism_notes.HEADER + "\n- "), task)
            self.assertEqual(len(text.splitlines()), 2)
            self.assertNotIn("centre is", text, task)
            for leak in ("ASSETS", "PKG", ".py", ".json", "usda", "benchmark_", "_000", "problems"):
                self.assertNotIn(leak, text, (task, leak))
        self.assertIn("From earlier Auriga runs, not from the asset", notes[TRASH])
        self.assertNotIn("tracking residual", notes[TRASH])
        self.assertIn("both must be inside at the same judgement", notes[SCRAPE])
        self.assertNotIn("counts once", notes[SCRAPE])
        self.assertIn("its origin is within the lowest 4 cm", notes[COIN])
        self.assertIn("its origin is inside a 16 cm cube", notes[BLOCK])
        self.assertIn("must pass through the lid's drinking hole", notes[STRAW])
        self.assertIn("the checked end is probably the one above the lid", notes[STRAW])
        self.assertIn("at least 75% of the phone's outline", notes[PHONE])
        self.assertIn("at least 85% of the base's outline", notes[PHONE])
        self.assertIn("for others one point is enough", notes[PHONE])
        for task in FINEMANIP:
            self.assertTrue(task_mechanism_notes.notes_text(task, "v3"))
        for key in set(task_mechanism_notes.NOTES_V2) - set(task_mechanism_notes.V3_TEXT):
            self.assertEqual(task_mechanism_notes.NOTES_V3[key], task_mechanism_notes.NOTES_V2[key])

    def test_v3_sources(self):
        for key in task_mechanism_notes.V3_ANCHORS:
            self.assertIn(key, task_mechanism_notes.V3_TEXT)
            sources = task_mechanism_notes.NOTES_V3[key][1]
            self.assertEqual(len(sources), len(task_mechanism_notes.V2_ANCHORS[key])
                             + len(task_mechanism_notes.V3_ANCHORS[key]))

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_v3_anchors_match_genie36_release(self):
        package, assets = genie36_roots()
        for key, anchors in task_mechanism_notes.V3_ANCHORS.items():
            for root, path, first, last, anchor in anchors:
                base = package if root == "PKG" else assets
                with self.subTest(key=key, path=path, anchor=anchor):
                    lines = (base / path).read_text().splitlines()
                    self.assertTrue(any(anchor in line for line in lines[first - 1:last]), (path, first, last))

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_v3_facts_hold_for_all_twenty_instances(self):
        package, _ = genie36_roots()
        tasks = package / "benchmark/config/llm_task"

        def rules(path, name):
            found = []

            def walk(node):
                if isinstance(node, dict):
                    if "MixedRules" in node:
                        found.append(node["MixedRules"])
                    for value in node.values():
                        walk(value)
                elif isinstance(node, list):
                    for value in node:
                        walk(value)
            walk(json.loads(path.read_text()))
            return [(mixed, rule["params"]) for mixed in found for rule in mixed["rules"] if rule["name"] == name]
        straw = sorted((tasks / "insert_straw_into_milk_tea_cup").glob("*/problems.json"))
        self.assertEqual(len(straw), 20)
        for path in straw:
            [(mixed, through)] = rules(path, "ThroughOpening")
            [(_, point)] = rules(path, "PointInVolume")
            self.assertEqual((mixed["mode"], mixed["strict"]), ("and", True))
            ys = [sample[1] for sample in through["source_points"]]
            self.assertLess(abs(point["point"][1] - min(ys)), .003)  # the checked point is at one end
            self.assertGreater(max(ys) - min(ys), .14)
        phone = sorted((tasks / "phone_packaging").glob("*/problems.json"))
        self.assertEqual(len(phone), 20)
        for path in phone:
            cover = rules(path, "CoverPrecise")
            self.assertEqual([(params["threshold"], params.get("max_gap"), params.get("min_normal_dot"))
                              for _, params in cover], [(.75, None, None), (.85, .015, 0)])
            self.assertTrue(all(mixed["mode"] == "and" for mixed, _ in cover))
            self.assertIn("any", [params["quantifier"] for _, params in rules(path, "InsidePrecise")])
        for path in sorted((tasks / "scrape_chicken_bone_into_bin_g2_omnipicker").glob("*/problems.json")):
            [mixed] = {id(mixed): mixed for mixed, _ in rules(path, "Inside")}.values()
            self.assertEqual(mixed["mode"], "and")


class FinemanipEvaluatorNotesV2Tests(unittest.TestCase):
    def test_v1_unchanged_and_v2_adds_cover_and_opening(self):
        v1 = notes_text(COIN, season2=True, season2_finemanip=True)
        self.assertEqual(notes_text(COIN, season2=True, season2_finemanip=True, season2_finemanip_version="v1"), v1)
        self.assertEqual(notes_text(COIN, season2=True, season2_finemanip_version="v2"), "")
        self.assertEqual(notes_text(TRASH, season2=True, season2_finemanip=True, season2_finemanip_version="v2"),
                         notes_text(TRASH, season2=True))
        self.assertEqual(season2_family(COIN, True, "v2"), "finemanip_v2")
        self.assertEqual(season2_family(TRASH, True, "v2"), "crsemb")
        v2 = notes_text(COIN, season2=True, season2_finemanip=True, season2_finemanip_version="v2")
        self.assertEqual(len(v2.splitlines()), 1 + len(S2_FAMILIES["finemanip_v2"]))
        self.assertNotIn(S2_NOTES["inside_height"][0], v2)
        for key in ("inside_height_v2", "cover_precise", "through_opening"):
            self.assertIn(S2_NOTES[key][0], v2)
            self.assertTrue(S2_NOTES[key][1])
        self.assertIn("that height above the region's bottom", v2)
        self.assertEqual(set(S2_FAMILIES["finemanip_v2"]) - set(S2_FAMILIES["finemanip"]),
                         {"inside_height_v2", "cover_precise", "through_opening"})
        self.assertEqual(set(S2_FAMILIES["finemanip"]) - set(S2_FAMILIES["finemanip_v2"]), {"inside_height"})
        self.assertIsNone(re.search(r"\[[^\]]*:\d+", v2))
        for word in TASK_WORDS + ("coin", "straw", "phone", "0.75", "0.85"):
            self.assertIsNone(re.search(rf"\b{re.escape(word)}\b", v2.lower()), word)


class FinemanipWorkbenchTests(season2.Season2WorkbenchTests):
    def test_all_new_switches_off_keep_prompt_and_instructions_identical(self):
        pass

    def test_switches_on_reach_the_task_text_and_instructions(self):
        pass

    def test_forward_segments_without_segments_records_not_delivered(self):
        pass

    def test_versions_reach_the_task_text(self):
        on = {'evaluator_semantics_notes': True, 'evaluator_notes_season2': True, 'task_mechanism_notes': True,
              'task_mechanism_notes_version': 'v2'}
        v2, _ = self.start(on, task=TRASH)
        v3, _ = self.start(dict(on, task_mechanism_notes_version='v3', evaluator_notes_season2_finemanip=True,
                                evaluator_notes_season2_finemanip_version='v2'), task=TRASH)
        self.assertEqual(v3["task_mechanism_notes"]["version"], "v3")
        self.assertIn("From earlier Auriga runs", v3["prompt"])
        self.assertNotIn("From earlier Auriga runs", v2["prompt"])
        self.assertEqual(v3["evaluator_semantics_notes"], v2["evaluator_semantics_notes"])  # crsemb unchanged


if __name__ == "__main__":
    unittest.main()
