"""Season II round 5 switches (default off): hang texts (mechanism notes v5, evaluator notes v3), the hang grasp
hint, motion_reports_scope, grasp outcome labels v3 and the grasp settle audit event."""
from concurrent.futures import ThreadPoolExecutor
import json
import unittest

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import motion_report, task_mechanism_notes
from auriga.robot.backends.robocoliseum.evaluator_notes import S2_FAMILIES, S2_NOTES, notes_text, season2_family
from auriga.runtime.harness import Harness
from auriga.runtime.stage_budget_harness import GraspSettleAuditMixin, harness_class
from test_robocoliseum_finemanip import CRSB
from test_robocoliseum_motion_report import NEW_KEYS, OPEN, CLOSED, action_for, execute, joint_command, make_backend
from test_robocoliseum_protocol import request
import test_robocoliseum_r2 as r2
from test_robocoliseum_r2 import HANG, POUR, TRASH, COIN, SWITCHES, _harness, _serve
from test_robocoliseum_season2_r1_texts import genie36_roots

NEW_DEFAULTS = dict(grasp_outcome_version="v1", grasp_empty_tight_gap_rad=0.001, grasp_v3_settled_rows=80,
                    grasp_v3_converging_gap_rad=0.005, motion_reports_scope="all",
                    grasp_settle_audit=False, hang_grasp_hint=False, task_mechanism_notes_version="v1",
                    evaluator_notes_season2_version="v1")
# The r4 c2 arm's motion block (the runner's overrides) and its text switches.
MOTION = dict(grasp_settle_rows=60, grasp_outcome_receipts=True, grasp_outcome_version="v2", grasp_empty_gap_rad=0.003,
              motion_risk_report=True, motion_risk_near_reference="descent", ik_jaw_symmetry="report",
              ik_jaw_symmetry_after_preview=True, jaw_axis_report=True, blocked_contact_receipts=True)
# Left jaw closes from the measured -0.5 on three stationary rows (the fake request's arms stand at 0).
CLOSE = joint_command([[0.]*7]*3, [CLOSED]*3, right_grip=-.5)


class ConfigTests(unittest.TestCase):
    def test_defaults_keep_previous_behaviour(self):
        rc = Config().robocoliseum
        for key, value in NEW_DEFAULTS.items():
            self.assertEqual(getattr(rc, key), value, key)
        for key, value in (("grasp_outcome_version", "v3"), ("motion_reports_scope", "g2_crsb_90d"),
                           ("task_mechanism_notes_version", "v5"), ("evaluator_notes_season2_version", "v3"),
                           ("hang_grasp_hint", True), ("grasp_settle_audit", True)):
            self.assertEqual(getattr(Config.from_dict({"robocoliseum": {key: value}}).robocoliseum, key), value)
        with self.assertRaisesRegex(ConfigError, "grasp_empty_tight_gap_rad_above_grasp_empty_gap_rad"):
            Config.from_dict({"robocoliseum": {"grasp_outcome_version": "v3", "grasp_empty_gap_rad": .003,
                                               "grasp_empty_tight_gap_rad": .005}})
        # The tight gap is read only by v3.
        Config.from_dict({"robocoliseum": {"grasp_empty_gap_rad": .003, "grasp_empty_tight_gap_rad": .005}})


class MotionScopeTests(unittest.TestCase):
    def settings(self, **rc):
        return motion_report.Settings(Config.from_dict({"robocoliseum": rc}).robocoliseum)

    def test_scope_turns_the_block_off_on_the_omnipicker_only(self):
        default = self.settings(**MOTION)
        scoped = self.settings(**MOTION, motion_reports_scope="g2_crsb_90d")
        self.assertTrue(default.active)
        self.assertFalse(default.scope_suppressed)
        self.assertFalse(scoped.active)
        self.assertEqual((scoped.grasp_settle_rows, scoped.grasp_outcome_receipts, scoped.motion_risk_report,
                          scoped.jaw_symmetry, scoped.jaw_axis_report, scoped.blocked_contact_receipts),
                         (0, False, False, "off", False, False))
        ctek = self.settings(**CRSB, **MOTION, motion_reports_scope="g2_crsb_90d")
        reference = self.settings(**CRSB, **MOTION)
        for name in ("grasp_settle_rows", "grasp_outcome_receipts", "motion_risk_report", "jaw_symmetry",
                     "jaw_axis_report", "blocked_contact_receipts", "jaw_after_preview"):
            self.assertEqual(getattr(ctek, name), getattr(reference, name), name)
        self.assertTrue(ctek.active)

    def test_scoped_omnipicker_previews_and_receipts_add_nothing(self):
        robot = make_backend(self, chunk_dispatch=True, motion_reports_scope="g2_crsb_90d", **MOTION)
        preview = robot.preview_motion(action_for(joint_command([[0.]*7]*3, [OPEN, CLOSED, CLOSED])))
        self.assertFalse(NEW_KEYS & set(preview))
        self.assertEqual(len(preview["command"]["left_arm"]["values"]), 3)  # no settle rows
        receipt = execute(robot, action_for(preview["command"]))
        self.assertFalse(NEW_KEYS & set(receipt))
        self.assertFalse({"pinch_point", "jaw_axes"} & set(robot.robot_information()))


class GraspOutcomeV3Tests(unittest.TestCase):
    def settings(self, version="v3"):
        return motion_report.Settings(Config.from_dict({"robocoliseum": dict(
            grasp_outcome_receipts=True, grasp_outcome_version=version, grasp_empty_gap_rad=.003)}).robocoliseum)

    def outcome(self, grips, measured, before=(OPEN, OPEN), measured_before=None, executed=None, trace=None,
                version="v3", history=None):
        latest = request()
        latest["params"]["states"]["gripper_states"] = [measured, OPEN]
        report = motion_report.grasp_outcomes(self.settings(version), joint_command([[0.]*7]*len(grips), grips),
                                              executed or len(grips), list(before), latest["params"], trace,
                                              measured_before=measured_before, history=history)
        return report if report is None else (report["arms"].get("left"), report)

    @staticmethod
    def sample(row, q):
        return dict(control_row=row, state=dict(arms=dict(left=dict(gripper=dict(q_rad=[q])))))

    def test_empty_only_inside_the_tight_gap(self):
        empty, report = self.outcome([CLOSED]*60, -.0005, measured_before=[OPEN, OPEN])
        self.assertEqual(empty["outcome"], "closed_to_limit_empty")
        self.assertIn("uncertain_check_view", report["semantics"])
        self.assertIn("paper ball", report["semantics"])
        self.assertEqual(report["thresholds"]["tight_empty_gap_rad"], .001)
        # r3 trash c2-i0 seq 915: the paper ball held at 0.0022 after 83 rows.
        near, report = self.outcome([CLOSED]*83, -.0022, measured_before=[OPEN, OPEN])
        self.assertEqual((near["outcome"], near["label"], near["uncertain_reason"], near["rows_in_close"]),
                         ("uncertain_check_view", "uncertain_check_view", "near_limit_outside_tight_gap", 83))
        self.assertIn("overrides any general guidance", report["semantics"])
        self.assertEqual((report["thresholds"]["settled_rows"], report["thresholds"]["converging_gap_rad"]),
                         (80, .005))
        held, _ = self.outcome([CLOSED]*60, -.141, measured_before=[OPEN, OPEN])
        self.assertEqual((held["label"], held["thin_object_ambiguous"]), ("stalled_holding_at -0.141", False))
        self.assertEqual(self.outcome([CLOSED]*20, -.3)[0]["outcome"], "still_moving")
        self.assertEqual(self.outcome([OPEN]*60, -.78, before=(0., 0.))[0]["outcome"], "opened")

    def test_v2_labels_are_unchanged_by_the_new_argument(self):
        for measured in (-.0005, -.0013, -.141):
            for measured_before in (None, [OPEN, OPEN], [-.14, OPEN]):
                with_arg = self.outcome([CLOSED]*60, measured, measured_before=measured_before, version="v2")
                without = self.outcome([CLOSED]*60, measured, version="v2")
                self.assertEqual(with_arg, without)
        self.assertEqual(self.outcome([CLOSED]*60, -.0013, version="v2")[0]["outcome"], "closed_to_limit_empty")
        # v2 relabels an unchanged close (a pressing fist) every time; v3 does not unless the jaw moved.
        self.assertEqual(self.outcome([CLOSED]*5, 0., before=(0., 0.), version="v2")[0]["outcome"],
                         "closed_to_limit_empty")
        self.assertIsNone(self.outcome([CLOSED]*5, 0., before=(0., OPEN), measured_before=[0., OPEN]))
        self.assertIsNone(self.outcome([CLOSED]*5, -.2, before=(0., OPEN), measured_before=[-.2002, OPEN]))

    def test_closing_further_after_stopping_short_is_uncertain(self):
        # A close held from an earlier action that stalled at -0.14 (on the ball) and now reads closed.
        history = {}
        stalled, _ = self.outcome([CLOSED]*60, -.14, measured_before=[OPEN, OPEN], history=history)
        self.assertEqual(stalled["outcome"], "stalled_holding_at")
        self.assertTrue(history["left"]["stopped"])
        slipped, _ = self.outcome([CLOSED]*5, 0., before=(0., 0.), measured_before=[-.14, OPEN], history=history)
        self.assertEqual((slipped["outcome"], slipped["uncertain_reason"], slipped["measured_before_rad"]),
                         ("uncertain_check_view", "closed_further_after_stopping_short", -.14))
        moved, _ = self.outcome([CLOSED]*5, -.1, before=(0., 0.), measured_before=[-.14, OPEN], history=history)
        self.assertEqual(moved["outcome"], "stalled_holding_at")
        # Without an earlier stalled reading a held-over close is judged on its final gap alone.
        self.assertEqual(self.outcome([CLOSED]*5, 0., before=(0., 0.), measured_before=[-.14, OPEN])[0]["outcome"],
                         "closed_to_limit_empty")
        # Within one action: a plateau short of the target on consecutive rows, then the limit.
        trace = [self.sample(100, -.15), self.sample(101, -.1499), self.sample(160, 0.)]
        stopped, _ = self.outcome([CLOSED]*100, 0., measured_before=[OPEN, OPEN], trace=trace)
        self.assertEqual(stopped["uncertain_reason"], "closed_further_after_stopping_short")
        # A chunk end 60 rows into the close still short of the target counts as stopped too.
        late = [self.sample(100, -.12), self.sample(130, 0.)]
        self.assertEqual(self.outcome([OPEN]*10 + [CLOSED]*120, 0., measured_before=[OPEN, OPEN],
                                      trace=late)[0]["outcome"], "uncertain_check_view")
        # A reading taken while the jaw was still closing (before the close began, or early in it) is not a stop.
        early = [self.sample(20, -.3), self.sample(130, 0.)]
        self.assertEqual(self.outcome([OPEN]*10 + [CLOSED]*120, 0., measured_before=[OPEN, OPEN],
                                      trace=early)[0]["outcome"], "closed_to_limit_empty")
        before_close = [self.sample(5, OPEN), self.sample(6, OPEN), self.sample(130, 0.)]
        self.assertEqual(self.outcome([OPEN]*10 + [CLOSED]*120, 0., measured_before=[OPEN, OPEN],
                                      trace=before_close)[0]["outcome"], "closed_to_limit_empty")

    def test_review_cases_r3_r4_trash(self):
        # r4-trash-c2-i0-b seq 442 -> 609: the empty pedal fist still closing at 0.0088 after 42 rows, then 0.
        history = {}
        first, _ = self.outcome([CLOSED]*42, -.0088, measured_before=[OPEN, OPEN], history=history)
        self.assertEqual(first["outcome"], "still_moving")
        self.assertFalse(history["left"]["stopped"])
        held, _ = self.outcome([CLOSED]*24, 0., before=(0., 0.), measured_before=[-.0088, OPEN], history=history)
        self.assertEqual(held["outcome"], "closed_to_limit_empty")
        # Empty first closes ending inside the empty gap before the close settled (seq 341, 412, 417; r4 2309, 2453).
        for rows, measured in ((66, -.0012), (57, -.0025), (37, -.003), (70, -.0011), (53, -.0022)):
            empty, _ = self.outcome([CLOSED]*rows, measured, measured_before=[OPEN, OPEN])
            self.assertEqual((empty["outcome"], empty["still_converging"]), ("closed_to_limit_empty", True))
        # Slow empty closes just outside the empty gap (seq 372; r4 1823, 850) are still converging.
        for rows, measured in ((65, -.0031), (77, -.0039), (77, -.0044)):
            self.assertEqual(self.outcome([CLOSED]*rows, measured, measured_before=[OPEN, OPEN])[0]["outcome"],
                             "still_moving")
        self.assertEqual(self.outcome([CLOSED]*90, -.0044, measured_before=[OPEN, OPEN])[0]["outcome"],
                         "stalled_holding_at")
        # Rows in the close count across actions from the trace's native row counter (keepalive rows included).
        history = {}
        self.outcome([CLOSED]*40, -.02, measured_before=[OPEN, OPEN], trace=[self.sample(100, -.02)], history=history)
        later, _ = self.outcome([CLOSED]*10, -.002, before=(0., OPEN), measured_before=[-.02, OPEN],
                                trace=[self.sample(130, -.002)], history=history)
        self.assertEqual((later["rows_in_close"], later["outcome"]), (70, "closed_to_limit_empty"))
        settled, _ = self.outcome([CLOSED]*10, -.0015, before=(0., OPEN), measured_before=[-.0075, OPEN],
                                  trace=[self.sample(150, -.0015)], history=history)
        self.assertEqual((settled["rows_in_close"], settled["outcome"]), (90, "uncertain_check_view"))

    def test_per_row_empty_close_is_not_a_stop(self):
        # Genie [gripper-obs] of an empty left close (r4-trash-c2-i0-b): 0.003-0.005 rad per row while 0.03-0.06
        # short, then a slow tail inside the converging gap; per-row samples on consecutive rows.
        q, trace = OPEN, []
        for row in range(90):
            q = min(0., q + (.012 if q < -.065 else .004 if q < -.004 else .0001))
            trace.append(self.sample(row, q))
        trace[-1] = self.sample(89, 0.)
        empty, _ = self.outcome([CLOSED]*90, 0., measured_before=[OPEN, OPEN], trace=trace)
        self.assertEqual(empty["outcome"], "closed_to_limit_empty")
        # A per-row stall at 0.15 short (|dq| <= STALL_ROW_RAD) is a stop.
        stall = [self.sample(row, -.15 + row * 1e-5) for row in range(40)] + [self.sample(89, 0.)]
        self.assertEqual(self.outcome([CLOSED]*90, 0., measured_before=[OPEN, OPEN], trace=stall)[0]["uncertain_reason"],
                         "closed_further_after_stopping_short")

    def test_backend_receipt_skips_the_unchanged_fist(self):
        robot = make_backend(self, chunk_dispatch=True, grasp_outcome_receipts=True, grasp_outcome_version="v3",
                             grasp_empty_gap_rad=.003)
        closed = request()
        closed["params"]["states"]["gripper_states"] = [0., -.5]
        receipt = execute(robot, action_for(joint_command([[0.]*7]*2, [CLOSED, CLOSED], right_grip=-.5)),
                          payload=closed)
        self.assertEqual(receipt["grasp_outcome"]["arms"]["left"]["outcome"], "closed_to_limit_empty")
        again = execute(robot, action_for(joint_command([[0.]*7]*2, [CLOSED, CLOSED], right_grip=-.5),
                                          action_id="again"), payload=closed)
        self.assertNotIn("grasp_outcome", again)


class SettleAuditTests(unittest.TestCase):
    def test_backend_record_follows_the_preview(self):
        robot = make_backend(self, grasp_settle_rows=20, grasp_settle_audit=True)
        preview = robot.preview_motion(action_for(CLOSE, action_id="a1"))
        self.assertEqual(preview["grasp_settle"]["added_rows"], 17)
        self.assertEqual(robot.grasp_settle_record("a1"),
                         dict(action_id="a1", rows=20, added_rows=17, source="compiled_preview", preview_native_rows=20,
                              inserted=[dict(row=0, arms=["left"], held_rows=3, added_rows=17)]))
        self.assertEqual(robot.grasp_settle_record("a1")["source"], "not_compiled_by_a_preview")  # consumed
        off = make_backend(self, grasp_settle_rows=20)
        off.preview_motion(action_for(CLOSE, action_id="a1"))
        self.assertIsNone(off.grasp_settle_record("a1"))
        scoped = make_backend(self, grasp_settle_rows=20, grasp_settle_audit=True, motion_reports_scope="g2_crsb_90d")
        scoped.preview_motion(action_for(CLOSE, action_id="a1"))
        self.assertIsNone(scoped.grasp_settle_record("a1"))

    def test_harness_composition_and_private_event(self):
        base = {'backend': {'environment': 'robocoliseum'}}
        cls, _ = harness_class(Config.from_dict({**base, 'robocoliseum': dict(SWITCHES)}))
        self.assertIs(cls, Harness)
        cls, _ = harness_class(Config.from_dict({**base, 'robocoliseum': dict(SWITCHES, grasp_settle_audit=True)}))
        self.assertTrue(issubclass(cls, GraspSettleAuditMixin))
        for audit in (False, True):
            harness = _harness(self, **SWITCHES, grasp_settle_rows=20, grasp_settle_audit=audit)
            with ThreadPoolExecutor() as pool:
                future = pool.submit(harness.invoke, 'robot_action', dict(
                    mode='direct', observation_id=harness.latest["observation_id"], command=CLOSE),
                    {'tool_call_id': 'close'}, role='actor')
                _serve(harness, future)
                data = future.result(timeout=5).data
            self.assertNotIn("grasp_settle_applied", json.dumps(data, default=str))
            events = [event["payload"] for event in harness.store.events(limit=10000)
                      if event.get("type") == "grasp_settle.applied"]
            if not audit:
                self.assertEqual(events, [])
                continue
            self.assertEqual(len(events), 1)
            self.assertEqual((events[0]["added_rows"], events[0]["source"], events[0]["completed_native_steps"]),
                             (17, "compiled_preview", 20))


class HangTextTests(unittest.TestCase):
    def test_mechanism_v5_changes_only_the_hang_note(self):
        for task in (TRASH, POUR, "g2op_crsemb_keyboard_keycap_swap", "g2op_crsemb_scrape_chicken_bone_into_bin", COIN,
                     "g2op_crsemb_write_uppercase_letter_with_pen", "g2op_manip_x", None):
            self.assertEqual(task_mechanism_notes.notes_text(task, "v5"), task_mechanism_notes.notes_text(task, "v4"))
        v4, v5 = task_mechanism_notes.notes_text(HANG, "v4"), task_mechanism_notes.notes_text(HANG, "v5")
        self.assertIn("never touch the cup again", v4)
        self.assertNotIn("never touch", v5)
        self.assertNotIn("do not re-close", v5)
        for phrase in ("at least 90% of its open angle", "fully open (-0.785)", "grasp it again, hang it again",
                       "does not lose the stage", "two thirds", "branch passes through the handle"):
            self.assertIn(phrase, v5)
        for leak in ("PKG", ".py", ".json", "benchmark_", "problems", " 8 ", "0.825"):
            self.assertNotIn(leak, v5)

    def test_evaluator_v3_replaces_only_the_hang_note(self):
        self.assertEqual(season2_family(HANG, version="v3"), "crsemb_v3")
        self.assertEqual(season2_family(COIN, True, "v2", "v3"), "finemanip_v2")
        self.assertEqual([key if key != "hang_v3" else "hang" for key in S2_FAMILIES["crsemb_v3"]],
                         list(S2_FAMILIES["crsemb_v2"]))
        v2 = notes_text(HANG, season2=True, season2_version="v2")
        v3 = notes_text(HANG, season2=True, season2_version="v3")
        self.assertEqual(v3, v2.replace(S2_NOTES["hang"][0], S2_NOTES["hang_v3"][0]))
        hang = S2_NOTES["hang_v3"][0]
        self.assertNotIn("touching", hang)
        self.assertIn("at least 90% of its fully open angle", hang)
        self.assertIn("grasp it again, hang it again", hang)
        self.assertEqual(S2_NOTES["hang_v3"][1], S2_NOTES["hang"][1])
        self.assertEqual(notes_text(COIN, season2=True, season2_finemanip=True, season2_version="v3"),
                         notes_text(COIN, season2=True, season2_finemanip=True))

    def test_grasp_hint_is_generic_and_only_for_hang_tasks(self):
        self.assertEqual(task_mechanism_notes.hang_grasp_hint_text(HANG), task_mechanism_notes.HANG_GRASP_HINT)
        for task in (TRASH, POUR, COIN, "g2op_manip_x", "g1op_crsemb_hang_cups_on_cup_tree", None):
            self.assertEqual(task_mechanism_notes.hang_grasp_hint_text(task), "")
        hint = task_mechanism_notes.HANG_GRASP_HINT
        self.assertIn("hold it by its body, not by that feature", hint)
        self.assertIn("only tests that the object is lifted in a gripper", hint)
        self.assertIn("a preference, not a rule", hint)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_v5_anchors_and_hint_facts_match_genie36(self):
        package, _ = genie36_roots()
        for key, anchors in task_mechanism_notes.V5_ANCHORS.items():
            for root, path, first, last, anchor in anchors:
                lines = (package / path).read_text().splitlines()
                self.assertTrue(any(anchor in line for line in lines[first-1:last]), (key, path, anchor))
        tasks = package / "benchmark/config/llm_task/hang_cups_on_cup_tree_g2_omnipicker"
        instances = sorted(tasks.glob("*/instructions.json"))
        self.assertEqual(len(instances), 20)
        for path in instances:
            steps = json.loads(path.read_text())["subtask_steps"]
            self.assertIn("by its handle", steps[0]["instruction"])
            self.assertIn("Hang", steps[1]["checker"])
            # The scored pick-up stage (problems.json, not the step metadata): a lift in either gripper.
            problems = json.loads((path.parent / "problems.json").read_text())
            (problem,) = problems.values()
            (act,) = problem["Acts"]
            pick = act["ActionList"][0]["ActionSetWaitAny"]
            picks = sorted(item["PickUpOnGripper"].rsplit("|", 1)[1] for item in pick if "PickUpOnGripper" in item)
            self.assertEqual(picks, ["left_gripper", "right_gripper"], path)
            self.assertEqual([item for item in pick if "PickUpOnGripper" not in item], [{"StepOut": 450}], path)
            self.assertIn("Hang", act["ActionList"][1]["ActionSetWaitAny"][0], path)


class WorkbenchTests(r2.WorkbenchTests):
    BASE = dict(r2.WorkbenchTests.BASE, evaluator_notes_season2_version="v2", task_mechanism_notes_version="v4",
                s2_manipulation_guidance_version="v3", forward_segments=True)

    # The round-2 tests of the base class are not repeated here.
    test_explicit_off_values_equal_absent_switches = None
    test_p1_arm_reaches_prompt_instructions_and_tools = None
    test_insert_switch_adds_its_paragraph = None

    def test_explicit_off_round5_values_equal_absent_switches(self):
        for task in (HANG, TRASH):
            base = self.start(self.BASE, task)
            explicit = self.start(dict(self.BASE, hang_grasp_hint=False, grasp_settle_audit=False,
                                       motion_reports_scope="all", grasp_outcome_version="v1",
                                       grasp_empty_tight_gap_rad=0.001), task)
            self.assertEqual(base[0]["prompt"], explicit[0]["prompt"])
            self.assertEqual(base[1], explicit[1])
            self.assertEqual(json.dumps(base[2], sort_keys=True, default=str),
                             json.dumps(explicit[2], sort_keys=True, default=str))
            self.assertNotIn("hang_grasp_hint", base[0])

    def test_h_arm_reaches_the_prompt(self):
        off = self.start(self.BASE)[0]
        record = self.start(dict(self.BASE, hang_grasp_hint=True, task_mechanism_notes_version="v5",
                                 evaluator_notes_season2_version="v3"))[0]
        prompt = record["prompt"]
        self.assertIn(task_mechanism_notes.HANG_GRASP_HINT, prompt)
        self.assertIn(S2_NOTES["hang_v3"][0], prompt)
        self.assertNotIn(S2_NOTES["hang"][0], prompt)
        self.assertNotIn("never touch", prompt)
        self.assertIn("never touch the cup again", off["prompt"])
        self.assertEqual(record["hang_grasp_hint"], dict(task=HANG, delivered=True))
        trash = self.start(dict(self.BASE, hang_grasp_hint=True), TRASH)[0]
        self.assertNotIn(task_mechanism_notes.HANG_GRASP_HINT, trash["prompt"])
        self.assertEqual(trash["hang_grasp_hint"], dict(task=TRASH, delivered=False))


if __name__ == "__main__":
    unittest.main()


class InsertToolRegistrationTests(unittest.TestCase):
    """Regression: r4 p2 episodes died at registry build ('Config' object has no attribute 'config')."""

    def test_registry_builds_with_insert_primitive_from_a_bare_config(self):
        from auriga.core.config import Config
        from auriga.runtime.tools.builtins import create_registry
        config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": "G2_omnipicker"},
                                   "robocoliseum": {"chunk_dispatch": True, "insert_primitive": True}})
        names = set(create_registry(runtime=config)._specs)
        self.assertIn("robot_insert", names)
