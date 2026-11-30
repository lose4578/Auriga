"""Season II p2c (wbc): task_mechanism_notes_version='v6' and robocoliseum.wbc_contact_warning (both default off).

- v6 = v5 plus the g2crsb90d_wbc_* notes: every v5 note renders unchanged, every wbc task (and the
  sending_food alias) gets its note plus the whole-body base paragraph, and with s2_robot_notes_scope='all'
  the wbc stage summary follows it in the task text. With a Genie 3.6 checkout (AURIGA_GENIE36_ROOT) the
  V6_ANCHORS are checked against the release and the stated sizes against all 20 instances.
  Under v6 that summary is MECHANISM_NOTES_V6: no "checked together" for the latching checkers, no unsourced
  conveyor motion, and the sending_food alias; v1-v5 keep MECHANISM_NOTES.
- wbc_contact_warning: off, no receipt field; on, the base move is reported commanded_not_measured, and
  measured arm residuals above wbc_contact_residual_rad are listed: as arm_displaced_during_base_move only for an
  arm that held one target while driving, otherwise as arm_tracking_residual; a wheels chunk ended by the episode
  is listed with its executed rows marked an upper bound.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import unittest

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import task_mechanism_notes as tmn
from auriga.robot.backends.robocoliseum.embodiments import wbc
from test_robocoliseum_season2_r1_texts import genie36_roots
from test_robocoliseum_wbc import CHASSIS, TASKS, WBC, action, backend, hold, request_wbc

REPO = Path(__file__).resolve().parents[1]
PREFIX = "g2crsb90d_wbc_"
_spec = importlib.util.spec_from_file_location("s2_identity_render", REPO / "scripts/s2_identity_render.py")
identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(identity)
# One phrase per wbc task that only its v6 note carries (checked in the note text, not in the sources).
PHRASES = {
    "transport_cartons_to_table": ("at least half of the parcel's largest face", "the two brown parcels",
                                   "the cart tipped over"),
    "put_the_plates_on_the_shelf": ("only for the left gripper", "0.35 x 0.35 x 0.3 m", "overhung the table edge"),
    "match_and_pick_from_conveyor": ("pinkish-red", "only 900 native steps", "placing stage cannot pass"),
    "deliver_tissues": ("at least 80% of the tissue box's largest face", "carry the plate level", "arms drawn in"),
    "open_the_door": ("only 0.15 m along world y", "at most 10 degrees"),
    "clean_the_blackboard": ("only in the right gripper", "within 0.3 m of the floor height"),
    "pick_up_trash": ("only 300 native steps",),
}


def note(task, version="v6"):
    return tmn.notes_text(task, version)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_choices(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.task_mechanism_notes_version, rc.wbc_contact_warning, rc.wbc_contact_residual_rad),
                         ("v1", False, .05))
        self.assertEqual(Config.from_dict({"robocoliseum": {"task_mechanism_notes_version": "v6"}})
                         .robocoliseum.task_mechanism_notes_version, "v6")
        Config().with_overrides({"robocoliseum": {**WBC, "wbc_contact_warning": True}})
        for change in ({"wbc_contact_warning": True},
                       {"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json",
                        "wbc_contact_warning": True}):
            with self.subTest(change=change), self.assertRaisesRegex(ConfigError,
                                                                     "wbc_contact_warning_requires_g2_crsb_90d_wbc"):
                Config().with_overrides({"robocoliseum": change})


class NotesV6Tests(unittest.TestCase):
    def test_every_v5_note_is_unchanged(self):
        names = set(identity.TASKS) | {prefix + key for prefix, keys in tmn.V4_PREFIXES.items() for key in keys}
        for task in sorted(names):
            with self.subTest(task=task):
                if task.startswith(PREFIX):
                    self.assertEqual(note(task, "v5"), "")
                else:
                    self.assertEqual(note(task), note(task, "v5"))
        for key, value in tmn.NOTES_V5.items():
            self.assertEqual(tmn.NOTES_V6[key], value)

    def test_every_wbc_task_gets_its_note_and_the_base_paragraph(self):
        for task in TASKS + ("sending_food",):
            text = note(PREFIX + task)
            with self.subTest(task=task):
                self.assertTrue(text.startswith(tmn.HEADER + "\n- "))
                self.assertTrue(text.endswith(tmn.V6_GENERAL))
                self.assertNotIn("benchmark_", text)
                for phrase in PHRASES.get(tmn.V6_ALIASES.get(task, task), ()):
                    self.assertIn(phrase, text)
                self.assertTrue(tmn.NOTES_V6[task][1])
        self.assertEqual(note(PREFIX + "sending_food"), note(PREFIX + "deliver_tissues"))
        self.assertEqual(note(PREFIX + "open_the_roller_shutter"), f"{tmn.HEADER}\n- {tmn.V6_GENERAL}")
        for task in ("g2crsb90dwbc_wbc_open_the_door", PREFIX + "unknown", "g2crsb90d_finemanip_open_the_door", None):
            self.assertEqual(note(task), "")
        self.assertIn("commanded, not measured", tmn.V6_GENERAL)
        self.assertIn("From earlier Auriga runs, not from the task files", note(PREFIX + "transport_cartons_to_table"))

    def test_task_text_keeps_the_wbc_stage_summary_after_the_v6_note(self):
        base = dict(CHASSIS, task_mechanism_notes=True, forward_segments=False)
        door = PREFIX + "open_the_door"
        summary = wbc.mechanism_notes(door, Config().with_overrides({"robocoliseum": base}).robocoliseum)
        v5_all = identity.render(door, dict(base, task_mechanism_notes_version="v5", s2_robot_notes_scope="all"))
        v6_all = identity.render(door, dict(base, task_mechanism_notes_version="v6", s2_robot_notes_scope="all"))
        v6_g2op = identity.render(door, dict(base, task_mechanism_notes_version="v6"))
        self.assertIn(summary, v5_all["prompt"])
        self.assertNotIn(tmn.V6_GENERAL, v5_all["prompt"])
        self.assertIn(note(door) + "\n" + summary, v6_all["prompt"])
        self.assertIn(note(door), v6_g2op["prompt"])
        self.assertNotIn(summary, v6_g2op["prompt"])
        # A non-wbc task renders the same under v5 and v6.
        coin = "g2crsb90d_finemanip_insert_coin_into_money_box"
        crsb = dict(identity.F_FINEMANIP)
        self.assertEqual(identity.render(coin, dict(crsb, task_mechanism_notes_version="v6")),
                         identity.render(coin, crsb))

    def test_v6_stage_summary_matches_the_latching_checkers(self):
        base = dict(CHASSIS, task_mechanism_notes=True, forward_segments=False, s2_robot_notes_scope="all")
        v5 = Config().with_overrides({"robocoliseum": dict(base, task_mechanism_notes_version="v5")}).robocoliseum
        v6 = Config().with_overrides({"robocoliseum": dict(base, task_mechanism_notes_version="v6")}).robocoliseum
        for task in TASKS + ("sending_food",):
            with self.subTest(task=task):
                summary = wbc.mechanism_notes(PREFIX + task, v6)
                self.assertIsNotNone(summary)
                self.assertNotIn("checked together", summary)
                self.assertNotIn("same time as the base", summary)
                self.assertNotIn("keeps moving", summary)
                if task not in ("deliver_tissues", "match_and_pick_from_conveyor", "pick_up_trash",
                                "put_the_plates_on_the_shelf", "transport_cartons_to_table", "sending_food"):
                    self.assertEqual(summary, wbc.mechanism_notes(PREFIX + task, v5))
                prompt = identity.render(PREFIX + task, dict(base, task_mechanism_notes_version="v6"))["prompt"]
                self.assertIn(note(PREFIX + task) + "\n" + summary, prompt)
                self.assertNotIn("checked together", prompt)
        self.assertEqual(wbc.mechanism_notes(PREFIX + "sending_food", v6),
                         wbc.mechanism_notes(PREFIX + "deliver_tissues", v6))
        # v1-v5 keep the earlier table (flag-off identity).
        self.assertIsNone(wbc.mechanism_notes(PREFIX + "sending_food", v5))
        self.assertIn("(checked together)", wbc.mechanism_notes(PREFIX + "put_the_plates_on_the_shelf", v5))
        self.assertIn("keeps moving", wbc.mechanism_notes(PREFIX + "match_and_pick_from_conveyor", v5))

    def test_v6_review_corrections(self):
        plates, blackboard = note(PREFIX + "put_the_plates_on_the_shelf"), note(PREFIX + "clean_the_blackboard")
        self.assertNotIn("still holding both plates", plates)
        self.assertIn("reads only the base position and heading", plates)
        self.assertIn("The whole episode ends at 6000 native steps", blackboard)
        self.assertNotIn("belt keeps carrying", note(PREFIX + "match_and_pick_from_conveyor"))
        self.assertIn("11 to 13 m from both grippers", note(PREFIX + "match_and_pick_from_conveyor"))

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_v6_anchors_match_genie36(self):
        package, assets = genie36_roots()
        checked = 0
        for key, anchors in tmn.V6_ANCHORS.items():
            for root, path, first, last, anchor in anchors:
                base = package if root == "PKG" else assets
                if base is None:
                    continue
                with self.subTest(key=key, path=path, anchor=anchor):
                    lines = (base / path).read_text().splitlines()
                    self.assertLessEqual(last, len(lines))
                    self.assertTrue(any(anchor in line for line in lines[first-1:last]), (path, first, last))
                    checked += 1
        self.assertGreater(checked, 30)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_stated_values_hold_for_all_twenty_instances(self):
        package, _ = genie36_roots()
        tasks = package / "benchmark/config/llm_task"
        same = ("transport_cartons_to_table_wbc", "match_and_pick_from_conveyor", "sending_food", "open_the_door",
                "clean_the_blackboard", "pick_up_trash_wbc")
        for name in same:
            problems = sorted((tasks / name).glob("*/problems.json"))
            self.assertEqual(len(problems), 20, name)
            acts = {json.dumps(json.loads(path.read_text())["problem1"]["Acts"], sort_keys=True) for path in problems}
            self.assertEqual(len(acts), 1, name)
        plates = sorted((tasks / "put_the_plates_on_the_shelf").glob("*/problems.json"))
        self.assertEqual(len(plates), 20)
        for path in plates:
            text = path.read_text()
            for anchor in ("|left_gripper", "|right_gripper", '"RobotNearObject": "benchmark_dish_rack_001|1.0"',
                           "|0.35,0.35,0.3", '"StepOut": 1500', '"StepOut": 1800'):
                self.assertIn(anchor, text, path)


def reply(robot, payloads):
    """Serve one native reply per payload; returns the wire commands."""
    wires = []
    for payload in payloads:
        wires.append(robot.bridge.next_command()["result"])
        robot.bridge.mark_sent()
        robot.bridge.receive(payload)
    return wires


def run(robot, value, payloads):
    with ThreadPoolExecutor() as pool:
        output = pool.submit(robot.execute, value)
        wires = reply(robot, payloads)
        return output.result(timeout=5), wires


def displaced(index, value, **kwargs):
    payload = request_wbc(**kwargs)
    payload["params"]["states"]["arm_joint_states"][index] = value
    return payload


class ContactWarningTests(unittest.TestCase):
    def test_off_adds_no_receipt_field(self):
        robot = backend(self, **CHASSIS)
        rows = robot._chassis.required_rows([.3, 0., 0.])
        receipt, _ = run(robot, action(hold(rows, [.3, 0., 0.])), [displaced(9, .2)])
        self.assertNotIn("wbc_contact_warning", receipt)
        receipt, _ = run(robot, action(hold(3), "arms"), [displaced(2, .2)])
        self.assertNotIn("wbc_contact_warning", receipt)

    def test_base_move_is_reported_commanded_not_measured(self):
        robot = backend(self, **CHASSIS, wbc_contact_warning=True)
        rows = robot._chassis.required_rows([.3, .1, .2])
        receipt, _ = run(robot, action(hold(rows, [.3, .1, .2])), [request_wbc()])
        report = receipt["wbc_contact_warning"]
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["base_move"]["commanded_delta_xyyaw"], [.3, .1, .2])
        self.assertEqual((report["base_move"]["source_kind"], report["base_move"]["achieved"]),
                         ("commanded_not_measured", "unknown"))
        self.assertEqual((report["base_move"]["commanded_rows"], report["base_move"]["executed_rows"]), (rows, rows))
        self.assertEqual(report["threshold_rad"], .05)
        self.assertIn("Not measured: the base pose", report["scope"])

    def test_arm_pushed_while_driving(self):
        robot = backend(self, **CHASSIS, wbc_contact_warning=True, wbc_contact_residual_rad=.1)
        rows = robot._chassis.required_rows([.5, 0., 0.])
        move = dict(action(hold(rows, [.5, 0., 0.])), hold_native_steps=rows)  # as robot_base_move builds it
        receipt, _ = run(robot, move, [displaced(7+3, -.15)])
        report = receipt["wbc_contact_warning"]
        self.assertEqual(receipt["status"], "completed")  # base moves hold the arms: drift is reported, not failed
        self.assertEqual([item["kind"] for item in report["warnings"]], ["arm_displaced_during_base_move"])
        self.assertEqual(report["warnings"][0]["arms"], ["right"])
        self.assertEqual(report["arm_residuals"]["right"], dict(max_joint_error_rad=.15, joint_index=3, held=True))
        self.assertEqual(report["arm_residuals"]["left"]["max_joint_error_rad"], 0.)
        # Below the configured threshold: measured, not warned.
        receipt, _ = run(robot, dict(move, action_id="small"), [displaced(1, .08)])
        self.assertEqual(receipt["wbc_contact_warning"]["warnings"], [])
        self.assertEqual(receipt["wbc_contact_warning"]["arm_residuals"]["left"]["max_joint_error_rad"], .08)

    def test_base_move_ended_by_the_episode(self):
        robot = backend(self, **CHASSIS, wbc_contact_warning=True)
        rows = robot._chassis.required_rows([.4, 0., 0.])
        receipt, _ = run(robot, action(hold(rows, [.4, 0., 0.])), [request_wbc(done=True)])
        kinds = [item["kind"] for item in receipt["wbc_contact_warning"]["warnings"]]
        self.assertEqual((receipt["status"], kinds), ("partial", ["base_move_not_fully_executed"]))
        self.assertEqual(receipt["wbc_contact_warning"]["warnings"][0]["reason"], "native_episode_ended")
        # The chunk is acknowledged whole: the executed row count is only an upper bound.
        self.assertTrue(receipt["native_rows_are_upper_bound"])
        base_move = receipt["wbc_contact_warning"]["base_move"]
        self.assertEqual((base_move["executed_rows"], base_move["executed_rows_upper_bound"]), (rows, True))
        # A chunk that ran to its end (a fresh episode): no upper-bound mark.
        robot = backend(self, **CHASSIS, wbc_contact_warning=True)
        receipt, _ = run(robot, action(hold(rows, [.4, 0., 0.]), "full"), [request_wbc()])
        self.assertNotIn("native_rows_are_upper_bound", receipt)
        self.assertNotIn("executed_rows_upper_bound", receipt["wbc_contact_warning"]["base_move"])

    def test_wheels_with_a_moving_arm_route_is_tracking_not_pushed(self):
        robot = backend(self, **CHASSIS, wbc_contact_warning=True)
        rows = robot._chassis.required_rows([.3, 0., 0.])
        command = hold(rows, [.3, 0., 0.])
        # The right arm moves joint 3 to 0.2 rad over the chunk; the left arm holds.
        command["right_arm"]["values"] = [[0., 0., 0., .2*(index+1)/rows, 0., 0., 0.] for index in range(rows)]
        receipt, _ = run(robot, action(command), [displaced(7+3, .05)])  # measured 0.05: 0.15 short of the last row
        report = receipt["wbc_contact_warning"]
        self.assertEqual([item["kind"] for item in report["warnings"]], ["arm_tracking_residual"])
        self.assertEqual(report["warnings"][0]["arms"], ["right"])
        self.assertIn("cannot settle", report["warnings"][0]["meaning"])
        self.assertEqual((report["arm_residuals"]["right"]["held"], report["arm_residuals"]["left"]["held"]),
                         (False, True))
        self.assertIn("base_move", report)
        # A held arm pushed while the other arm moves: only the held one is 'displaced'.
        payload = displaced(7+3, .2)
        payload["params"]["states"]["arm_joint_states"][1] = .3
        receipt, _ = run(robot, action(command, "both"), [payload])
        kinds = {item["kind"]: item["arms"] for item in receipt["wbc_contact_warning"]["warnings"]}
        self.assertEqual(kinds, {"arm_displaced_during_base_move": ["left"]})

    def test_arm_chunk_residual(self):
        robot = backend(self, **CHASSIS, wbc_contact_warning=True)
        receipt, _ = run(robot, action(hold(3), "arms"), [displaced(2, .3)])
        report = receipt["wbc_contact_warning"]
        self.assertNotIn("base_move", report)
        self.assertEqual([item["kind"] for item in report["warnings"]], ["arm_tracking_residual"])
        self.assertEqual(report["arm_residuals"]["left"], dict(max_joint_error_rad=.3, joint_index=2, held=True))
        receipt, _ = run(robot, action(hold(3), "arms-ok"), [request_wbc()])
        self.assertEqual(receipt["wbc_contact_warning"]["warnings"], [])

    def test_arms_only_wbc_robot_without_chassis_control(self):
        robot = backend(self, **WBC, chunk_dispatch=True, wbc_contact_warning=True)
        receipt, _ = run(robot, action(hold(2)), [displaced(0, .2)])
        self.assertEqual([item["kind"] for item in receipt["wbc_contact_warning"]["warnings"]],
                         ["arm_tracking_residual"])

    def test_nothing_measured_nothing_reported(self):
        command = hold(2, [.1, 0., 0.])
        for status in ("rejected", "unknown"):
            self.assertIsNone(wbc.contact_warning(.05, command, request_wbc()["params"], dict(status=status), None))
        self.assertIsNone(wbc.contact_warning(.05, command, None, dict(status="completed", physics_advanced=True), None))
        # Stopped before any row ran (deadline or cancel): nothing measured after a dispatch.
        self.assertIsNone(wbc.contact_warning(.05, command, request_wbc()["params"],
                                              dict(status="stopped", physics_advanced=False), None))


if __name__ == "__main__":
    unittest.main()
