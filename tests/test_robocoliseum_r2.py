"""Season II round 2 switches (default off): Hang/PourVolume notes, physics note, guidance v3, mechanism notes
v4, stage clock (stage_mark), dispatch accounting and the robot_insert primitive."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unittest

from auriga.apps.gateway.workbench import Workbench
from auriga.core.config import Config, ConfigError
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import (dispatch_budget, evaluator_notes, insert_primitive, s2_guidance,
                                                stage_clock, task_mechanism_notes)
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.evaluator_notes import S2_FAMILIES, S2_NOTES, notes_text, season2_family
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.harness import Harness
from auriga.runtime.stage_budget_harness import StageBudgetHarness, harness_class
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request
from test_robocoliseum_season2_r1_texts import genie36_roots

HANG = "g2op_crsemb_hang_cups_on_cup_tree"
POUR = "g2op_crsemb_pour_50ml_into_graduated_cylinder"
TRASH = "g2op_crsemb_open_short_trash_can_and_throw_garbage"
COIN = "g2crsb90d_finemanip_insert_coin_into_money_box"
NEW_SWITCHES = dict(evaluator_notes_season2_version="v1", inference_physics_note=False, stage_clock=False,
                    dispatch_accounting=False, insert_primitive=False, s2_manipulation_guidance_version="v1",
                    task_mechanism_notes_version="v1")


class ConfigTests(unittest.TestCase):
    def test_defaults_are_off_and_cross_checks_hold(self):
        rc = Config().robocoliseum
        for key, value in NEW_SWITCHES.items():
            self.assertEqual(getattr(rc, key), value, key)
        for key, value in (("evaluator_notes_season2_version", "v2"), ("s2_manipulation_guidance_version", "v3"),
                           ("task_mechanism_notes_version", "v4")):
            self.assertEqual(getattr(Config.from_dict({"robocoliseum": {key: value}}).robocoliseum, key), value)
        with self.assertRaisesRegex(ConfigError, "stage_clock_requires_stage_budget_official_step_limits"):
            Config.from_dict({"robocoliseum": {"stage_clock": True}})
        with self.assertRaisesRegex(ConfigError, "insert_primitive_requires_chunk_dispatch"):
            Config.from_dict({"robocoliseum": {"insert_primitive": True}})
        Config.from_dict({"robocoliseum": {"stage_clock": True, "stage_budget": "official_step_limits",
                                           "insert_primitive": True, "chunk_dispatch": True}})


class NotesTests(unittest.TestCase):
    def test_v1_family_texts_are_unchanged(self):
        for task in (HANG, POUR, TRASH, COIN, "g2op_manip_x", None):
            for profile in ("v3", "v4a"):
                for kwargs in ({}, dict(season2=True), dict(season2=True, season2_finemanip=True,
                                                             season2_finemanip_version="v2")):
                    self.assertEqual(notes_text(task, profile, **kwargs),
                                     notes_text(task, profile, **kwargs, season2_version="v1"))
        self.assertEqual(S2_FAMILIES["crsemb_v2"][:len(S2_FAMILIES["crsemb"])], S2_FAMILIES["crsemb"])
        self.assertNotIn("hang", S2_FAMILIES["crsemb"])

    def test_v2_adds_hang_and_pour_to_crsemb_only(self):
        self.assertEqual(season2_family(HANG, version="v2"), "crsemb_v2")
        self.assertEqual(season2_family(COIN, True, "v2", "v2"), "finemanip_v2")
        self.assertEqual(notes_text(COIN, season2=True, season2_finemanip=True, season2_version="v2"),
                         notes_text(COIN, season2=True, season2_finemanip=True))
        v1 = notes_text(HANG, season2=True)
        v2 = notes_text(HANG, season2=True, season2_version="v2")
        self.assertEqual(v2, v1 + "\n- " + S2_NOTES["hang"][0] + "\n- " + S2_NOTES["pour_volume"][0])
        hang, pour = S2_NOTES["hang"][0], S2_NOTES["pour_volume"][0]
        self.assertIn("well above the class default of 5", hang)
        self.assertIn("fully open (-0.785)", hang)
        self.assertIn("at least 90% of its fully open angle", hang)
        self.assertIn("Support and contact are not checked", hang)
        self.assertIn("224 particles per ml", pour)
        self.assertIn("last 6 checks differ by at most 10 particles", pour)
        self.assertIn("within 5 degrees of upright", pour)
        self.assertIn("particles in flight, above the rim", pour)
        self.assertIn("includes its outer wall", pour)  # pour_volume.py 324-338: a fixed envelope, not the interior
        self.assertIn("re-tests every particle against the containers' current poses", pour)
        self.assertNotIn("stays stray", pour)
        self.assertNotIn("outside of either container", pour)
        self.assertIn("cancelled and scores 0", pour)
        for text in (hang, pour):
            self.assertNotIn(".py", text)
            self.assertIsNone(re.search(r"\b8\b|0\.82|0\.707|10080|12320|22500|cup|jug|cylinder", text))

    def test_new_notes_cite_existing_lines(self):
        for key in ("hang", "pour_volume"):
            for path, first, last, anchor in S2_NOTES[key][1]:
                self.assertLessEqual(first, last)
                self.assertTrue(anchor)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_physics_note_and_hang_facts_match_genie36(self):
        package, _ = genie36_roots()
        path, first, last, anchor = dispatch_budget.PHYSICS_NOTE_SOURCE
        lines = (package / path).read_text().splitlines()
        self.assertTrue(any(anchor in line for line in lines[first-1:last]))
        tasks = package / "benchmark/config/llm_task"
        hang = sorted((tasks / "hang_cups_on_cup_tree_g2_omnipicker").glob("*/problems.json"))
        self.assertEqual(len(hang), 20)
        for problem in hang:  # the 1 cm tolerance is the class default and every G2 problem's value
            self.assertRegex(problem.read_text(), r'"Hang": "[^"|]+\|0\.8\d+\|8\|0\.01"')
        pour = sorted((tasks / "pour_50ml_into_graduated_cylinder_g2_omnipicker").glob("*/problems.json"))
        self.assertEqual(len(pour), 20)
        for problem in pour:
            self.assertIn("|10080|12320|22500|6|10|5.0", problem.read_text())


class TextTests(unittest.TestCase):
    def test_physics_note_states_the_unknown_hosted_setting(self):
        note = dispatch_budget.PHYSICS_NOTE
        self.assertIn("may keep running while this policy computes", note)
        self.assertIn("whether the hosted evaluation does is unknown", note)
        self.assertIn("not pouring, not pressing against anything, nothing balanced", note)
        self.assertEqual(dispatch_budget.instructions("[450,750]", 110., "v2"),
                         dispatch_budget.instructions("[450,750]", 110., "v2"))

    def test_guidance_v3_is_v2_plus_item_six(self):
        self.assertEqual(s2_guidance.instructions("v2"), s2_guidance.TEXT_V2)
        v3 = s2_guidance.instructions("v3")
        self.assertTrue(v3.startswith(s2_guidance.TEXT_V2 + " (6) For hang and insert goals"))
        self.assertIn("choose the grasp yaw from the final pose", v3)
        self.assertIn("the pick-up stage only checks the lift", v3)

    def test_mechanism_v4_adds_hang_and_pour_only(self):
        for task in (TRASH, "g2op_crsemb_keyboard_keycap_swap", "g2op_crsemb_scrape_chicken_bone_into_bin", COIN):
            self.assertEqual(task_mechanism_notes.notes_text(task, "v4"), task_mechanism_notes.notes_text(task, "v3"))
        for task in (HANG, POUR):
            for version in ("v1", "v2", "v3"):
                self.assertEqual(task_mechanism_notes.notes_text(task, version), "")
            text = task_mechanism_notes.notes_text(task, "v4")
            self.assertTrue(text.startswith(task_mechanism_notes.HEADER + "\n- "))
            for leak in ("PKG", ".py", ".json", "benchmark_", "problems", " 8 ", "0.825"):
                self.assertNotIn(leak, text)
        self.assertEqual(task_mechanism_notes.notes_text("g2op_crsemb_write_uppercase_letter_with_pen", "v4"), "")
        self.assertIn("two thirds", task_mechanism_notes.notes_text(HANG, "v4"))
        self.assertIn("about 36 mm", task_mechanism_notes.notes_text(POUR, "v4"))

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_mechanism_v4_anchors_match_genie36(self):
        package, _ = genie36_roots()
        for key, anchors in task_mechanism_notes.V4_ANCHORS.items():
            for root, path, first, last, anchor in anchors:
                self.assertEqual(root, "PKG")
                lines = (package / path).read_text().splitlines()
                self.assertTrue(any(anchor in line for line in lines[first-1:last]), (key, path, anchor))


class StageClockMathTests(unittest.TestCase):
    LIMITS = stage_clock.stage_limits("[450,750]")

    def test_stage_one_runs_from_the_episode_start_without_margin(self):
        value = stage_clock.snapshot(self.LIMITS, None, 100, dict(dispatches=7, keepalive_dispatches=2))
        self.assertEqual((value["marked_stage"], value["assumed_stage_start_step"], value["last_check_step"]),
                         (1, 0, 450))
        self.assertEqual((value["steps_elapsed"], value["steps_left"], value["checks_left"]), (100, 350, 12))
        self.assertEqual((value["dispatch_baseline"], value["dispatches_in_stage"],
                          value["keepalive_dispatches_in_stage"]), (12, 7, 2))
        self.assertEqual(value["source"], "episode_start")

    def test_mark_is_conservative_by_one_check(self):
        mark = stage_clock.make_mark(2, "obs_1", 455, dict(dispatches_total=9, keepalive_dispatches_total=3))
        value = stage_clock.snapshot(self.LIMITS, mark, 900, dict(dispatches=20, keepalive_dispatches=4))
        # basis 455 -> check 450 -> minus one check 420; the stage then ends after check 420 + 750 = 1170.
        self.assertEqual((value["assumed_stage_start_step"], value["last_check_step"]), (420, 1170))
        self.assertEqual((value["steps_elapsed"], value["steps_left"], value["checks_left"]), (480, 270, 9))
        self.assertEqual((value["dispatch_baseline"], value["dispatches_in_stage"],
                          value["keepalive_dispatches_in_stage"]), (20, 11, 1))
        late = stage_clock.snapshot(self.LIMITS, mark, 1200, None)
        self.assertEqual((late["steps_left"], late["checks_left"]), (0, 0))
        self.assertNotIn("dispatches_in_stage", late)

    def test_never_overestimates_by_more_than_one_check_for_a_late_mark(self):
        # The real stage start T is a check step; a mark up to one check late still yields last_check_step <= T+limit.
        for real in range(30, 900, 30):
            for basis in range(max(0, real - 60), real + 30):
                mark = stage_clock.make_mark(2, "o", basis, None)
                last = stage_clock.snapshot(self.LIMITS, mark, 0, None)["last_check_step"]
                self.assertLessEqual(last, real + 750, (real, basis))
                self.assertGreaterEqual(last, real + 750 - 90, (real, basis))

    def test_invalid_marks_are_refused(self):
        for index, steps, used, message in ((0, 0, 0, "at_least_1"), (3, 0, 0, "exceeds_stage_count_2"),
                                            (2, None, 0, "basis_native_steps_unknown"),
                                            (2, 50, 10, "basis_after_current_step")):
            with self.assertRaisesRegex(ValueError, message):
                stage_clock.validate_mark(self.LIMITS, index, steps, used)

    def test_stage_one_is_a_reset_that_needs_no_basis_steps(self):
        stage_clock.validate_mark(self.LIMITS, 1, None, 0)  # the very first observation has no step count
        stage_clock.validate_mark(self.LIMITS, 1, 500, 10)
        schema = stage_clock.tool_definition("[450,750]")["inputSchema"]["properties"]["stage_index"]
        self.assertEqual((schema["minimum"], schema["maximum"]), (1, 2))
        self.assertIn("stage_index=1", stage_clock.tool_definition("[450,750]")["description"])
        self.assertIn("stage_index=1", stage_clock.instructions("[450,750]"))

    def test_nested_entries_count_as_one_stage_and_missing_limits_stay_null(self):
        self.assertEqual(stage_clock.stage_limits('[{"limit_steps":900,"stages":[300,600]},450]'), [900, 450])
        value = stage_clock.snapshot(None, None, 10, None)
        self.assertEqual((value["limit_steps"], value["steps_left"], value["stage_count"]), (None, None, None))
        self.assertIn("not supplied", stage_clock.instructions(None))
        self.assertEqual(stage_clock.tool_definition("[450,750]")["inputSchema"]["properties"]["stage_index"]["maximum"], 2)


def _harness(test, **robocoliseum):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})
    bridge = Bridge(); bridge.connect(); bridge.receive(request())
    backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
    store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
    test.addCleanup(store.close); test.addCleanup(backend.close)
    cls, extra = harness_class(config)
    harness = cls(store, backend, config=config, **extra)
    backend.on_episode_end = harness._native_progress
    harness.start()
    return harness


def _serve(harness, future, gripper=None, actual_q=None, right_positions=None):
    """Fake native loop: answer every reply until ``future`` is done; returns the reply row counts.
    ``right_positions[i]`` is the measured right flange position after reply i (both frames)."""
    bridge, rows = harness.robot.bridge, []
    deadline = time.monotonic() + 20
    while not future.done() and time.monotonic() < deadline:
        if bridge._pending is None:
            time.sleep(.005)
            continue
        wire = bridge.next_command()["result"]
        rows.append(len(wire["left_arm"]["values"]))
        bridge.mark_sent()
        incoming = request()
        if gripper is not None:
            incoming["params"]["states"]["gripper_states"] = list(gripper)
        if actual_q is not None:
            incoming["params"]["states"]["arm_joint_states"] = list(actual_q)
        if right_positions is not None:
            for frame in ("base_link", "arm_base_link"):
                incoming["params"]["states"]["end_pose"][frame]["right_arm"]["position"] = list(
                    right_positions[min(len(rows) - 1, len(right_positions) - 1)])
        bridge.receive(incoming)
    return rows


SWITCHES = dict(stage_budget="official_step_limits", stage_step_limits="[450,750]", chunk_dispatch=True, w34_profile="v4a")


class HarnessCompositionTests(unittest.TestCase):
    def test_switches_off_select_the_previous_classes(self):
        base = {'backend': {'environment': 'robocoliseum'}}
        for robocoliseum, expected in (({}, Harness), ({"stage_budget": "official_step_limits"}, StageBudgetHarness),
                                       (dict(SWITCHES), Harness)):
            cls, extra = harness_class(Config.from_dict({**base, 'robocoliseum': robocoliseum}))
            self.assertIs(cls, expected)
        cls, extra = harness_class(Config.from_dict({**base, 'robocoliseum': dict(SWITCHES, stage_clock=True,
                                                                                    dispatch_accounting=True)}))
        self.assertTrue(issubclass(cls, Harness))
        self.assertIs(cls.__mro__[-2], Harness)
        self.assertEqual(extra, {"stage_clock_limits": "[450,750]"})

    def test_tool_catalogue_changes_only_with_the_switches(self):
        off = _harness(self, **SWITCHES)
        self.assertFalse({"stage_mark", "robot_insert"} & set(off.tool_registry.names))
        self.assertNotIn("stage_clock", off.action_budget())
        on = _harness(self, **SWITCHES, stage_clock=True, insert_primitive=True)
        self.assertTrue({"stage_mark", "robot_insert"} <= set(on.tool_registry.names))
        self.assertEqual(set(on.tool_registry.names) - set(off.tool_registry.names), {"stage_mark", "robot_insert"})


class StageClockHarnessTests(unittest.TestCase):
    def test_mark_reads_the_basis_observation_and_reports_in_every_budget(self):
        harness = _harness(self, **SWITCHES, stage_clock=True)
        first = harness.latest["observation_id"]
        clock = harness.action_budget()["stage_clock"]
        self.assertEqual((clock["marked_stage"], clock["limit_steps"], clock["dispatches_total"]), (1, 450, 0))
        self.assertEqual(harness.latest["action_budget"]["stage_clock"]["marked_start_native_step"], 0)
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_action', dict(
                mode='direct', observation_id=first, command=command(40)), {'tool_call_id': 'move'}, role='actor')
            self.assertEqual(_serve(harness, future), [40])
            receipt = future.result(timeout=5).data["receipt"]
        self.assertEqual(receipt["action_budget"]["stage_clock"]["steps_elapsed"], 40)
        self.assertEqual(receipt["action_budget"]["stage_clock"]["dispatches_in_stage"], 1)
        basis = receipt["result_observation_id"]
        with self.assertRaisesRegex(ValueError, "unknown_basis_observation"):
            harness.invoke('stage_mark', dict(stage_index=2, basis_observation_id="obs_missing"),
                           {'tool_call_id': 'bad'}, role='actor')
        with self.assertRaisesRegex(ValueError, "basis_native_steps_unknown"):  # before any confirmed row
            harness.invoke('stage_mark', dict(stage_index=2, basis_observation_id=first), {'tool_call_id': 'early'}, role='actor')
        marked = harness.invoke('stage_mark', dict(stage_index=2, basis_observation_id=basis),
                                {'tool_call_id': 'mark'}, role='actor').data["stage_clock"]
        self.assertEqual((marked["marked_stage"], marked["marked_start_native_step"], marked["assumed_stage_start_step"],
                          marked["last_check_step"], marked["steps_left"], marked["checks_left"],
                          marked["dispatches_in_stage"]), (2, 40, 0, 750, 710, 24, 0))
        self.assertEqual(harness.action_budget()["stage_clock"], marked)
        self.assertEqual(harness.store.read_state("runtime", "stage_mark")["mark"]["basis_observation_id"], basis)
        # An early mark is undone with stage_index=1, even against an observation without a step count.
        cleared = harness.invoke('stage_mark', dict(stage_index=1, basis_observation_id=first),
                                 {'tool_call_id': 'undo'}, role='actor').data["stage_clock"]
        self.assertEqual((cleared["source"], cleared["marked_stage"], cleared["assumed_stage_start_step"],
                          cleared["last_check_step"], cleared["steps_left"], cleared["dispatches_in_stage"]),
                         ("episode_start", 1, 0, 450, 410, 1))
        self.assertEqual(harness.action_budget()["stage_clock"], cleared)
        self.assertIsNone(harness.store.read_state("runtime", "stage_mark")["mark"])


class DispatchAccountingTests(unittest.TestCase):
    def test_private_event_only(self):
        harness = _harness(self, **SWITCHES, dispatch_accounting=True)
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_action', dict(
                mode='direct', observation_id=harness.latest["observation_id"], command=command(3)),
                {'tool_call_id': 'move'}, role='actor')
            _serve(harness, future)
            data = future.result(timeout=5).data
        self.assertNotIn("stage_clock", data["receipt"]["action_budget"])
        events = harness.store.events(limit=10000)
        counters = [event["payload"] for event in events if event.get("type") == "dispatch.counters"]
        self.assertEqual(len(counters), 1)
        self.assertEqual((counters[0]["dispatches"], counters[0]["keepalive_dispatches"],
                          counters[0]["native_steps_used"]), (1, 0, 3))


class InsertGeometryTests(unittest.TestCase):
    def test_line_geometry_and_reports(self):
        geo = insert_primitive.geometry([0.36, -0.2, 0.8], [0.4, -0.2, 0.8], 0.04)
        self.assertEqual([round(x, 6) for x in geo["axis"]], [1., 0., 0.])
        self.assertEqual([round(x, 6) for x in geo["standoff"]], [0.32, -0.2, 0.8])
        points = insert_primitive.line(geo["standoff"], geo["goal"], 0.005)
        self.assertEqual(len(points), 16)
        self.assertAlmostEqual(points[-1][0], 0.4)
        depth = insert_primitive.depth_report([0.39, -0.19, 0.8], geo["entry"], geo["axis"], geo["length_m"])
        self.assertEqual((depth["achieved_depth_m"], depth["lateral_offset_m"]), (0.03, 0.01))
        self.assertTrue(insert_primitive.jaw_report(-0.777)["fully_open"])
        self.assertFalse(insert_primitive.jaw_report(-0.70)["fully_open"])
        with self.assertRaisesRegex(ValueError, "insert_length"):
            insert_primitive.geometry([0, 0, 0], [0, 0, 0.001], 0.04)
        offset = [0., 0., 0.14845]
        flange = insert_primitive.flange_from_reference([0.4, 0, 0.8], [0, 0, 0, 1], offset)
        self.assertAlmostEqual(flange[2], 0.8 - 0.14845)


class InsertToolTests(unittest.TestCase):
    ARGS = dict(arm="right", quaternion_xyzw=[0, 0, 0, 1], entry_position_m=[0.36, -0.2, 0.8],
                goal_position_m=[0.4, -0.2, 0.8])

    # Measured right flange after approach, insert, release and retreat (the fake IK never moves the joints).
    REACHED = [[0.32, -0.2, 0.8], [0.4, -0.2, 0.8], [0.4, -0.2, 0.8], [0.34, -0.2, 0.8]]

    def run_insert(self, harness, gripper, positions=REACHED, **extra):
        args = dict(self.ARGS, mode="direct", observation_id=harness.latest["observation_id"], **extra)
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_insert', args, {'tool_call_id': 'insert'}, role='actor')
            rows = _serve(harness, future, gripper=gripper, right_positions=positions)
            return future.result(timeout=10), rows

    def test_preview_compiles_without_motion(self):
        harness = _harness(self, **SWITCHES, insert_primitive=True)
        result = harness.invoke('robot_insert', dict(self.ARGS, observation_id=harness.latest["observation_id"]),
                                {'tool_call_id': 'p'}, role='actor')
        self.assertEqual(result.kind, "plan")
        self.assertEqual(result.data["status"], "planned")
        self.assertEqual([phase["phase"] for phase in result.data["phases"]], list(("approach", "insert",
                                                                                   "release", "retreat")))
        self.assertEqual(result.data["estimated_dispatches"], dict(min=4, max=6))
        self.assertEqual(harness.robot.bridge.dispatches, 0)

    def test_full_sequence_is_four_chunks(self):
        harness = _harness(self, **SWITCHES, insert_primitive=True)
        result, rows = self.run_insert(harness, gripper=[-.78, -.78])
        sequence = result.data["insert_sequence"]
        self.assertEqual(sequence["status"], "completed", sequence)
        self.assertEqual([phase["phase"] for phase in sequence["phases"]],
                         ["approach", "insert", "release", "retreat"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2], 60)
        self.assertEqual((sequence["dispatches_used"], sequence["dispatch_counters"]["dispatches"]), (4, 4))
        self.assertEqual(sequence["depth"]["achieved_depth_m"], 0.04)
        self.assertTrue(sequence["jaw"]["fully_open"])
        self.assertEqual(result.data["receipt"]["insert_sequence"], sequence)

    def test_stops_before_retreat_when_the_jaw_is_not_open(self):
        harness = _harness(self, **SWITCHES, insert_primitive=True)
        result, rows = self.run_insert(harness, gripper=[-.5, -.5])
        self.assertEqual(result.data["insert_sequence"]["jaw"]["open_fraction"], 0.637)
        sequence = result.data["insert_sequence"]
        self.assertEqual((sequence["status"], sequence["stop_reason"], sequence["stopped_before"]),
                         ("stopped", "release_not_fully_open", "retreat"))
        self.assertEqual(len(rows), 3)

    def test_stops_after_an_approach_that_did_not_arrive(self):
        harness = _harness(self, **SWITCHES, insert_primitive=True)
        result, rows = self.run_insert(harness, gripper=[-.78, -.78], positions=[[0.4, -0.2, 0.8]])
        sequence = result.data["insert_sequence"]
        self.assertEqual((sequence["stop_reason"], sequence["stopped_before"]), ("approach_not_completed", "insert"))
        self.assertEqual(sequence["phases"][0]["reason"], "eef_tracking_error")
        self.assertEqual(len(rows), 1)

    def test_stops_before_release_when_the_insert_falls_short(self):
        harness = _harness(self, **SWITCHES, insert_primitive=True)
        result, rows = self.run_insert(harness, gripper=[-.78, -.78], entry_position_m=[0.4, -0.2, 0.8],
                                       goal_position_m=[0.44, -0.2, 0.8],
                                       positions=[[0.36, -0.2, 0.8], [0.4, -0.2, 0.8]])  # blocked at the entry
        sequence = result.data["insert_sequence"]
        self.assertEqual((sequence["stop_reason"], sequence["stopped_before"]), ("insert_depth_short", "release"))
        self.assertEqual(sequence["depth"]["achieved_depth_m"], 0.0)
        self.assertEqual(len(rows), 2)


class WorkbenchTests(unittest.TestCase):
    def start(self, robocoliseum, task=HANG):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'run': {'task': task, 'benchmark': True, 'run_dir': str(root / 'run')},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'self_briefing': False, 'object_table': False, 'scene3d': False,
                         'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        payload = request()
        payload['params']['prompt'] = 'Hang the cup on the cup rack'
        bridge = Bridge(); bridge.connect(); bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=root / 'robot', bridge=bridge, kinematics=Kinematics())
        self.addCleanup(backend.close)
        workbench = Workbench(root / 'run', robot=backend, config=config)
        self.addCleanup(workbench.store.close)
        captured = {}

        class Reached(Exception):
            pass

        def session_start(tools, instructions, *rest):
            captured.update(tools=tools, instructions=instructions)
            raise Reached()
        workbench.session.start = session_start
        with self.assertRaises(Reached):
            asyncio.run(workbench.start("", benchmark=True))
        record = [record for record in workbench.store.records("configuration") if "prompt" in record][0]
        scrub = lambda text: re.sub(r"/tmp[^\s]*?/run/", "<run>/", text)  # noqa: E731
        return record, scrub(captured["instructions"]), captured["tools"]

    BASE = dict(SWITCHES, keepalive_hold_s=110, keepalive_notice=True, evaluator_semantics_notes=True,
                evaluator_notes_season2=True, task_mechanism_notes=True, task_mechanism_notes_version="v3",
                s2_manipulation_guidance=True, s2_manipulation_guidance_version="v2")

    def test_explicit_off_values_equal_absent_switches(self):
        base = self.start(self.BASE)
        explicit = self.start(dict(self.BASE, **{key: value for key, value in NEW_SWITCHES.items()
                                                 if key not in ("task_mechanism_notes_version",
                                                                "s2_manipulation_guidance_version")}))
        self.assertEqual(base[0]["prompt"], explicit[0]["prompt"])
        self.assertEqual(base[1], explicit[1])
        self.assertEqual(json.dumps(base[2], sort_keys=True, default=str),
                         json.dumps(explicit[2], sort_keys=True, default=str))

    def test_p1_arm_reaches_prompt_instructions_and_tools(self):
        off_record, off_instructions, _ = self.start(self.BASE)
        record, instructions, tools = self.start(dict(
            self.BASE, evaluator_notes_season2_version="v2", task_mechanism_notes_version="v4",
            s2_manipulation_guidance_version="v3", inference_physics_note=True, stage_clock=True))
        prompt = record["prompt"]
        self.assertIn(S2_NOTES["hang"][0], prompt)
        self.assertNotIn(S2_NOTES["hang"][0], off_record["prompt"])
        self.assertIn("two thirds of that stage's step limit", prompt)
        self.assertIn('"stage_clock":', prompt)
        self.assertIn(dispatch_budget.PHYSICS_NOTE, instructions)
        self.assertIn("(6) For hang and insert goals", instructions)
        self.assertIn("Stage clock (action_budget.stage_clock)", instructions)
        self.assertNotIn("Stage clock", off_instructions)
        names = [tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None) for tool in tools]
        self.assertIn("stage_mark", json.dumps(tools, default=str))
        self.assertNotIn("robot_insert", json.dumps(tools, default=str))
        self.assertTrue(names)

    def test_insert_switch_adds_its_paragraph(self):
        _, instructions, tools = self.start(dict(self.BASE, insert_primitive=True))
        self.assertIn("Insert/hang primitive (robot_insert)", instructions)
        self.assertIn("robot_insert", json.dumps(tools, default=str))


if __name__ == "__main__":
    unittest.main()
