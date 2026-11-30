"""Season II p2a switches (all default off): pour_spawn_frame_note, evaluator_notes_pour_spawn, ink_overlap_note,
wuji_notes_version and g1_motion_extensions.

Off: the task text, instructions and tools are those of the switch-free start, and the G1 profile still rejects
the motion switches. On: the notes reach the pour/write task text of the crsemb notes task only (g2op, and g1/arx/
agilex through s2_robot_notes_scope='all'), evaluator_notes_pour_spawn alone makes the PourVolume evaluator note
state the starting-pose frames, the Wuji v2 notes are instance-neutral, and ik_seeds='multi' / ik_alternatives run
on G1 through its own kinematics. With a Genie 3.6 checkout (``AURIGA_GENIE36_ROOT``) the
cited problem and checker facts are checked; skipped otherwise.
"""
from copy import deepcopy
import json
import re
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import evaluator_notes, task_mechanism_notes as tmn
from test_robocoliseum_r2 import HANG, POUR, TRASH
import test_robocoliseum_r2 as r2
from test_robocoliseum_season2_r1_texts import genie36_roots
from test_robocoliseum_emb_g1 import G1_RC, G1Kinematics, g1_request
from test_robocoliseum_motion_extensions import CartesianKinematics, eef_command
from test_robocoliseum_emb_wuji import ISAAC as WUJI_RC

ROBOTS = ("g2op", "g1", "arxone", "agilex")
POUR_SKILL = "pour_50ml_into_graduated_cylinder"
WRITE_SKILL = "write_uppercase_letter_with_pen"
WRITE = "g2op_crsemb_" + WRITE_SKILL
SWITCHES = ("pour_spawn_frame_note", "ink_overlap_note")
SEASON2 = dict(evaluator_semantics_notes=True, evaluator_notes_season2=True)
WUJI_NOTES_RC = dict(WUJI_RC, s2_robot_notes_scope="all", **SEASON2)
CRSEMB_RCS = (G1_RC, dict(embodiment_profile="arx", native_robot_config="arx.json", contact_geometry="off"),
              dict(embodiment_profile="agilex", native_robot_config="agilex.json", contact_geometry="off"))


class ConfigTests(unittest.TestCase):
    def test_defaults_are_off_and_settable(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.pour_spawn_frame_note, rc.evaluator_notes_pour_spawn, rc.ink_overlap_note,
                          rc.wuji_notes_version, rc.g1_motion_extensions), (False, False, False, "v1", False))
        on = Config.from_dict({"robocoliseum": dict(pour_spawn_frame_note=True, ink_overlap_note=True)}).robocoliseum
        self.assertEqual((on.pour_spawn_frame_note, on.ink_overlap_note), (True, True))
        for version in ("v2", "v3"):
            self.assertTrue(Config.from_dict({"robocoliseum": dict(
                SEASON2, evaluator_notes_season2_version=version, evaluator_notes_pour_spawn=True)})
                .robocoliseum.evaluator_notes_pour_spawn)
        self.assertEqual(Config.from_dict({"robocoliseum": dict(WUJI_NOTES_RC, wuji_notes_version="v2")})
                         .robocoliseum.wuji_notes_version, "v2")

    def test_switches_fail_closed_where_they_would_be_silent(self):
        reason = "evaluator_notes_pour_spawn_requires_season2_evaluator_notes_v2_or_v3"
        for rc in ({}, dict(SEASON2), dict(SEASON2, evaluator_semantics_notes=False, evaluator_notes_season2_version="v3"),
                   dict(SEASON2, evaluator_notes_season2=False, evaluator_notes_season2_version="v3")):
            with self.subTest(rc=rc), self.assertRaisesRegex(ConfigError, reason):
                Config.from_dict({"robocoliseum": dict(rc, evaluator_notes_pour_spawn=True)})
        for missing in ("s2_robot_notes_scope", "evaluator_semantics_notes", "evaluator_notes_season2"):
            rc = {key: value for key, value in WUJI_NOTES_RC.items() if key != missing}
            with self.subTest(missing=missing), self.assertRaisesRegex(
                    ConfigError, "wuji_notes_version_requires_evaluator_notes_season2_and_s2_robot_notes_scope_all"):
                Config.from_dict({"robocoliseum": dict(rc, wuji_notes_version="v2")})
        for robot in CRSEMB_RCS:
            for switch in SWITCHES:
                with self.subTest(profile=robot["embodiment_profile"], switch=switch):
                    with self.assertRaisesRegex(ConfigError, f"{switch}_requires_s2_robot_notes_scope_all"):
                        Config.from_dict({"robocoliseum": dict(robot, **{switch: True})})
                    Config.from_dict({"robocoliseum": dict(robot, s2_robot_notes_scope="all", **{switch: True})})
        # A robot without crsemb tasks (wuji) keeps the switches as a recorded no-op.
        Config.from_dict({"robocoliseum": dict(WUJI_RC, pour_spawn_frame_note=True, ink_overlap_note=True)})

    def test_robot_options_fail_closed_on_other_profiles(self):
        with self.assertRaisesRegex(ConfigError, "wuji_options_require_g2_crsb_wuji"):
            Config.from_dict({"robocoliseum": {"wuji_notes_version": "v2"}})
        with self.assertRaisesRegex(ConfigError, "g1_motion_extensions_requires_g1_omnipicker"):
            Config.from_dict({"robocoliseum": {"g1_motion_extensions": True}})
        with self.assertRaisesRegex(ConfigError, "g1_motion_extensions_requires_g1_omnipicker"):
            Config.from_dict({"robocoliseum": dict(WUJI_RC, g1_motion_extensions=True)})


class NoteTextTests(unittest.TestCase):
    def test_notes_match_the_pour_and_write_notes_tasks_of_every_crsemb_robot(self):
        from auriga.robot.backends.robocoliseum.embodiments import NOTE_KINDS, notes_task, specs
        self.assertTrue(set(SWITCHES) <= set(NOTE_KINDS))
        prefixes = {spec.crsemb_prefix for spec in specs().values() if spec.crsemb_prefix}
        self.assertEqual(prefixes, {f"{robot}_crsemb_" for robot in ROBOTS})
        scope_all = Config.from_dict({"robocoliseum": {"s2_robot_notes_scope": "all"}}).robocoliseum
        for robot in ROBOTS:
            pour, write = f"{robot}_crsemb_{POUR_SKILL}", f"{robot}_crsemb_{WRITE_SKILL}"
            for switch in SWITCHES:
                self.assertEqual(notes_task(pour, switch, scope_all), POUR)
                self.assertEqual(notes_task(write, switch, scope_all), WRITE)
            # Without scope 'all' only the g2op task names match.
            self.assertEqual(bool(tmn.pour_spawn_frame_note_text(pour)), robot == "g2op")
            self.assertEqual(bool(tmn.ink_overlap_note_text(write)), robot == "g2op")
        self.assertEqual(tmn.pour_spawn_frame_note_text(POUR), tmn.POUR_SPAWN_FRAME_NOTE)
        self.assertEqual(tmn.ink_overlap_note_text(WRITE), tmn.INK_OVERLAP_NOTE)
        self.assertEqual(tmn.pour_spawn_frame_note_text(WRITE), "")
        self.assertEqual(tmn.ink_overlap_note_text(POUR), "")
        for task in (HANG, TRASH, "g1op_crsemb_" + POUR_SKILL, POUR + "_x", "g2crsb90d_finemanip_" + POUR_SKILL,
                     None, 3):
            self.assertEqual(tmn.pour_spawn_frame_note_text(task), "")
            self.assertEqual(tmn.ink_overlap_note_text(task), "")

    def test_pour_note_content(self):
        text = tmn.POUR_SPAWN_FRAME_NOTE
        for phrase in ("starting poses", "physics never moves", "Never touch, push or tip the graduated cylinder",
                       "without contact", "75 mm around the jug's axis", "from 15 mm below to 130 mm above",
                       "still held in the air", "back down upright on its starting spot (within about 2 cm)",
                       "release it", "judged at each check on its own", "may still fall into the cylinder",
                       "keeps every later check from passing", "45-55 ml", "within 10 particles", "last 6 checks",
                       "every 30 native steps", "at least about 200 native steps", "scores 0"):
            self.assertIn(phrase, text)
        self.assertNotRegex(text, r"benchmark_|instance \d|current pose|never recovered|in the air\) fail")

    def test_ink_note_content(self):
        text = tmn.INK_OVERLAP_NOTE
        for phrase in ("within 5 mm of the paper", "full 1.5 mm width at 4 mm or closer", "0.2 mm at 5 mm",
                       "sigma 2 mm", "(precision x coverage)^1.2", ">= 0.85 and then stays passed",
                       "every stroke is offset sideways by 1.0 mm scores about 0.95", "1.2 mm about 0.89",
                       "1.5 mm about 0.73 (a clear fail)", "at most 3 strokes, so a skipped stroke fails",
                       "a short stray mark costs little", "within about 1 mm", "at most 4 mm above the paper",
                       "lift the tip more than 5 mm", "second pass along the centreline", "do not push the paper"):
            self.assertIn(phrase, text)
        self.assertNotRegex(text, r"benchmark_|writing_template|letter [A-Z]\b|still passes|at the pass line|"
                                  r"do not retrace|stray marks fail")

    def test_evaluator_pour_note_is_replaced_only_when_on(self):
        spawn, current = evaluator_notes.S2_NOTES["pour_volume_spawn"][0], evaluator_notes.S2_NOTES["pour_volume"][0]
        self.assertIn("stay where the two containers started", spawn)
        self.assertNotIn("current pose", spawn.replace("not their current poses", ""))
        for version in ("v2", "v3"):
            off = evaluator_notes.notes_text(POUR, season2=True, season2_version=version)
            on = evaluator_notes.notes_text(POUR, season2=True, season2_version=version, pour_spawn_frame=True)
            self.assertIn(current, off)
            self.assertEqual(on, off.replace(current, spawn))
        # The crsemb family text is shared by every crsemb task, so the hang task's notes change the same way.
        hang = dict(season2=True, season2_version="v3")
        self.assertEqual(evaluator_notes.notes_text(HANG, pour_spawn_frame=True, **hang),
                         evaluator_notes.notes_text(HANG, **hang).replace(current, spawn))
        # v1 has no PourVolume note; other families are untouched.
        for task, kwargs in ((POUR, dict(season2=True)), ("g2crsb90d_finemanip_insert_coin_into_money_box",
                                                           dict(season2=True, season2_finemanip=True)),
                             ("g2op_manip_sorting_packages", {})):
            self.assertEqual(evaluator_notes.notes_text(task, pour_spawn_frame=True, **kwargs),
                             evaluator_notes.notes_text(task, **kwargs))

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_cited_genie_facts(self):
        package, _ = genie36_roots()
        source = (package / "plugins/ader/action/custom/pour_volume.py").read_text()
        self.assertIn("M_r = self._world_matrix(self._prim_path(self.receiver_obj))", source)
        self.assertIn("SOURCE_ENVELOPE_RADIUS = 0.075", source)
        self.assertIn("SOURCE_ENVELOPE_Z = (-0.015, 0.130)", source)
        self.assertIn('self.progress_info["SCORE"] = 0', source)
        # Spill is computed per update from that update's particles (no latch).
        self.assertIn("stray = ~(in_jug | in_receiver)", source)
        self.assertIn("self._spilled = int(stray.sum())", source)
        api = (package / "app/controllers/api_core.py").read_text()
        self.assertIn('entity_path = prim_path + "/entity"', api)
        ink = (package / "plugins/ader/action/custom/ink_overlap.py").read_text()
        self.assertIn("self._score = (self._precision * self._coverage) ** self.quality_exponent", ink)
        tasks = package / "benchmark/config/llm_task"
        for robot in ("g2_omnipicker", "g1", "arxone", "agilex"):
            pours = sorted(tasks.glob(f"{POUR_SKILL}_{robot}/*/problems.json"))
            writes = sorted(tasks.glob(f"{WRITE_SKILL}_{robot}/*/problems.json"))
            self.assertEqual((len(pours), len(writes)), (20, 20), robot)
            for path in writes:
                guide = json.loads((path.parent / "writing_guide.json").read_text())
                self.assertIn(guide["letter"], "TGBOAI")
                self.assertLessEqual(sum(1 for stroke in guide["stroke_centerlines_uv_m"] if stroke), 3)
            for path in pours:
                text = path.read_text()
                self.assertIn('"PourVolume": "liquid/entity/Particles|cylinder|jug|10080|12320|22500|6|10|5.0"', text)
                self.assertIn('"StepOut": 2700', text)
            for path in writes:
                self.assertRegex(path.read_text(), r'"InkOverlap": "Ink/strokes\|paper/entity/writing_template_[A-Z]'
                                                   r'\|0\.85\|0\.002\|0\|0\.0025\|0\.00075\|0\.0004\|1\.2\|0\.001"')


def _ink_vertices(path, width=0.0015):
    """pen_writer.py end-cap vertices (9 per half circle) of a 2D polyline traced at full width."""
    points, radius = [], width / 2
    for start, end in zip(path[:-1], path[1:]):
        direction = (end - start) / np.linalg.norm(end - start)
        side = np.array([-direction[1], direction[0]])
        for angle in np.pi * np.arange(9) / 8:
            points.append(end + side * np.cos(angle) * radius + direction * np.sin(angle) * radius)
            points.append(start - side * np.cos(angle) * radius - direction * np.sin(angle) * radius)
    return np.array(points)


def _resample(path, step):
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    query = np.linspace(0, lengths[-1], max(2, int(lengths[-1] / step) + 1))
    return np.stack([np.interp(query, lengths, path[:, k]) for k in range(2)], 1)


def _ink_score(guides, ink):
    """ink_overlap.py:349-365 with the problems.json parameters (sigma 2 mm, band 0.75, ink 0.4, ramp 0-2.5 mm)."""
    def nearest(a, b):
        return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1)
    distance = np.maximum(nearest(ink, np.vstack(guides)) - 0.00075, 0)
    precision = np.exp(-distance ** 2 / (2 * 0.002 ** 2)).mean()
    coverage = np.mean([np.clip((0.0025 - np.maximum(nearest(guide, ink) - 0.0004, 0)) / 0.0025, 0, 1).mean()
                        for guide in guides])
    return (precision * coverage) ** 1.2


class InkReplayTests(unittest.TestCase):
    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_note_numbers_follow_the_checker_formula(self):
        package, _ = genie36_roots()
        letters = {}
        for path in sorted((package / "benchmark/config/llm_task").glob(f"{WRITE_SKILL}_*/*/writing_guide.json")):
            guide = json.loads(path.read_text())
            letters.setdefault(guide["letter"], [np.array(s) for s in guide["stroke_centerlines_uv_m"] if len(s)])
        self.assertEqual(set(letters), set("TGBOAI"))

        def sideways(path, offset):
            tangent = np.gradient(path, axis=0)
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            return path + offset * np.stack([-tangent[:, 1], tangent[:, 0]], 1)
        bands = {0.0010: (0.93, 0.97), 0.0012: (0.85, 0.92), 0.0015: (0.70, 0.77), 0.0020: (0.0, 0.55)}
        for letter, strokes in letters.items():
            guides = [_resample(stroke, 0.001) for stroke in strokes]
            paths = [_resample(stroke, 0.0008) for stroke in strokes]
            for offset, (low, high) in bands.items():
                score = _ink_score(guides, np.vstack([_ink_vertices(sideways(p, offset)) for p in paths]))
                self.assertTrue(low <= score <= high, (letter, offset, score))
            if len(strokes) > 1:
                skipped = _ink_score(guides, np.vstack([_ink_vertices(p) for p in paths[1:]]))
                self.assertLess(skipped, 0.85, letter)
        # The T: a 1.5 mm offset fails, a second pass on the centreline passes; a short stray dash costs little.
        guides = [_resample(stroke, 0.001) for stroke in letters["T"]]
        paths = [_resample(stroke, 0.0008) for stroke in letters["T"]]
        good = np.vstack([_ink_vertices(p) for p in paths])
        off = np.vstack([_ink_vertices(sideways(p, 0.0015)) for p in paths])
        self.assertLess(_ink_score(guides, off), 0.85)
        self.assertGreater(_ink_score(guides, np.vstack([off, good])), 0.9)
        dash = lambda length: _ink_vertices(np.stack([np.linspace(0, length, int(length / 0.0008) + 1) - 0.035,  # noqa: E731
                                                      np.full(int(length / 0.0008) + 1, 0.02)], 1))
        self.assertGreater(_ink_score(guides, np.vstack([good, dash(0.005)])), 0.95)
        self.assertLess(_ink_score(guides, np.vstack([good, dash(0.030)])), 0.85)


class WorkbenchTests(unittest.TestCase):
    start = r2.WorkbenchTests.start
    BASE = dict(r2.WorkbenchTests.BASE, evaluator_notes_season2_version="v3", task_mechanism_notes_version="v5",
                forward_segments=True)

    def same(self, first, second):
        self.assertEqual(first[0]["prompt"], second[0]["prompt"])
        self.assertEqual(first[1], second[1])
        self.assertEqual(json.dumps(first[2], sort_keys=True, default=str),
                         json.dumps(second[2], sort_keys=True, default=str))

    def test_explicit_off_equals_absent(self):
        off = dict(pour_spawn_frame_note=False, evaluator_notes_pour_spawn=False, ink_overlap_note=False)
        tasks = [f"{robot}_crsemb_{skill}" for robot in ROBOTS for skill in (POUR_SKILL, WRITE_SKILL)] + [HANG]
        for base in ({}, self.BASE, dict(self.BASE, s2_robot_notes_scope="all")):
            for task in tasks:
                absent = self.start(base, task)
                self.same(absent, self.start(dict(base, **off), task))
                for switch in SWITCHES:
                    self.assertNotIn(switch, absent[0])
                if "evaluator_semantics_notes" in absent[0]:
                    self.assertNotIn("pour_volume_note", absent[0]["evaluator_semantics_notes"])

    def test_other_robots_get_the_notes_through_scope_all(self):
        for robot in ROBOTS[1:]:
            for switch, skill, note in (("pour_spawn_frame_note", POUR_SKILL, tmn.POUR_SPAWN_FRAME_NOTE),
                                        ("ink_overlap_note", WRITE_SKILL, tmn.INK_OVERLAP_NOTE)):
                task = f"{robot}_crsemb_{skill}"
                with self.subTest(task=task):
                    scope = dict(s2_robot_notes_scope="all")
                    on = self.start(dict(scope, **{switch: True}), task)
                    self.assertEqual(on[0]["prompt"].replace("\n" + note, ""), self.start(scope, task)[0]["prompt"])
                    self.assertEqual(on[0][switch], dict(task=task, delivered=True))
                    self.assertEqual(self.start({switch: True}, task)[0][switch], dict(task=task, delivered=False))

    def test_on_appends_the_note_to_its_task_only(self):
        for switch, task, note in (("pour_spawn_frame_note", POUR, tmn.POUR_SPAWN_FRAME_NOTE),
                                   ("ink_overlap_note", WRITE, tmn.INK_OVERLAP_NOTE)):
            with self.subTest(switch=switch):
                off = self.start({}, task)
                on = self.start({switch: True}, task)
                self.assertEqual(on[0]["prompt"].count(note), 1)
                self.assertEqual(on[0]["prompt"].replace("\n" + note, ""), off[0]["prompt"])
                self.assertEqual(on[1], off[1])
                self.assertEqual(on[0][switch], dict(task=task, delivered=True))
                other = WRITE if task == POUR else POUR
                self.same(self.start({}, other), self.start({switch: True}, other))
                self.assertEqual(self.start({switch: True}, other)[0][switch], dict(task=other, delivered=False))

    def test_pour_switches_with_the_season2_texts(self):
        current = evaluator_notes.S2_NOTES["pour_volume"][0]
        spawn = evaluator_notes.S2_NOTES["pour_volume_spawn"][0]
        off = self.start(self.BASE, POUR)[0]
        self.assertIn(current, off["prompt"])
        # The task note alone leaves the evaluator note as it was.
        note = self.start(dict(self.BASE, pour_spawn_frame_note=True), POUR)[0]
        self.assertEqual(note["prompt"].replace("\n" + tmn.POUR_SPAWN_FRAME_NOTE, ""), off["prompt"])
        self.assertEqual(note["evaluator_semantics_notes"], off["evaluator_semantics_notes"])
        # The evaluator switch alone replaces the PourVolume line in every crsemb task and records it.
        for task in (POUR, HANG, WRITE):
            before = self.start(self.BASE, task)[0]
            after = self.start(dict(self.BASE, evaluator_notes_pour_spawn=True), task)[0]
            self.assertEqual(after["prompt"], before["prompt"].replace(current, spawn))
            self.assertNotIn(current, after["prompt"])
            self.assertEqual(after["evaluator_semantics_notes"]["pour_volume_note"], "pour_volume_spawn")
            self.assertNotIn("pour_spawn_frame_note", after)
        both = self.start(dict(self.BASE, pour_spawn_frame_note=True, evaluator_notes_pour_spawn=True), POUR)[0]
        self.assertEqual(both["prompt"].replace(spawn, current).replace("\n" + tmn.POUR_SPAWN_FRAME_NOTE, ""),
                         off["prompt"])


class WujiNotesTests(unittest.TestCase):
    def rc(self, version):
        return Config.from_dict({"robocoliseum": dict(WUJI_NOTES_RC, wuji_notes_version=version)}).robocoliseum

    def test_v1_is_unchanged_and_v2_changes_three_tasks(self):
        from auriga.robot.backends.robocoliseum.embodiments import family_notes, wuji
        v1, v2 = self.rc("v1"), self.rc("v2")
        for task in ("cover_cup_lid", "pick_up_a_package", "stack_bowls", "take_the_book", "take_the_scissors",
                     "fold_cloth", "cloth_hanger", "drawstring_bag", "rubik_cube_solve", "wok_flip"):
            name = "g2crsbwuji_dexmanip_" + task
            key = wuji._task_key(name)
            self.assertEqual(family_notes(name, "evaluator", v1),
                             "Evaluator (Genie 3.6 dexmanip, G2 crsB Wuji): " + wuji._EVALUATOR[key])
            changed = family_notes(name, "evaluator", v2) != family_notes(name, "evaluator", v1)
            self.assertEqual(changed, task in ("cover_cup_lid", "take_the_book", "take_the_scissors"), task)
            self.assertEqual(family_notes(name, "mechanism", v2), family_notes(name, "mechanism", v1))

    def test_v2_content(self):
        from auriga.robot.backends.robocoliseum.embodiments import wuji
        book, scissors, lid = (wuji._EVALUATOR_V2[key] for key in ("take_the_book", "take_the_scissors",
                                                                  "cover_cup_lid"))
        for text in (book, scissors):
            self.assertIn("left in some instances, right in others", text)
            self.assertNotRegex(text, r"the (left|right) hand (holds|picks)")
        for phrase in ("world +x", "book's own axes do not matter", "2 consecutive checks", "origin below 0.3 m",
                       "ends the episode", "tilting it past 40 degrees", "do not let it fall",
                       "the task instruction names", "about 14-43 cm in front", "about 7-9 cm below to 19-21 cm above"):
            self.assertIn(phrase, book)
        for phrase in ("its x axis", "40-60", "reaches the floor before", "at most 8 cm"):
            self.assertNotIn(phrase, book)
        self.assertIn("either hand", scissors)
        self.assertIn("floor end the episode", scissors)
        self.assertIn("benchmark_cup_131 in some instances, benchmark_cup_114 in others", lid)

    @unittest.skipUnless(genie36_roots()[0], "set AURIGA_GENIE36_ROOT (or AURIGA_GENIE_ROOT with a sibling genie_sim_v36)")
    def test_instance_facts(self):
        package, _ = genie36_roots()
        tasks = package / "benchmark/config/llm_task"
        sides = {"take_the_book": set(), "take_the_scissors": set()}
        for task in sides:
            for folder in sorted((tasks / task).iterdir()):
                problem = (folder / "problems.json").read_text()
                (side,) = set(re.findall(r"(left|right)_gripper", problem))
                instruction = json.loads((folder / "instructions.json").read_text())["instructions"][0]["instruction"]
                self.assertEqual(re.search(r"(left|right)", instruction, re.I).group(1).lower(), side, folder)
                sides[task].add(side)
            self.assertEqual(sides[task], {"left", "right"})
        book = (tasks / "take_the_book/0/problems.json").read_text()
        self.assertIn("|40|1,0,0", book)
        self.assertIn("-0.10,2.32,1.11|0.8,0.28,0.28", book)
        cups = {tuple(sorted(set(re.findall(r"benchmark_cup_\d+", (folder / "problems.json").read_text()))))
                for folder in (tasks / "cover_cup_lid").iterdir()}
        self.assertEqual(cups, {("benchmark_cup_115", "benchmark_cup_131"), ("benchmark_cup_114", "benchmark_cup_115")})
        origins = [entry["xyz"] for folder in (tasks / "take_the_book").iterdir()
                   for name, entry in json.loads((folder / "scene_info.json").read_text())["layout"].items()
                   if name.startswith("benchmark_book_")]
        ys, zs = [xyz[1] for xyz in origins], [xyz[2] for xyz in origins]
        # InBBox centre (-0.10, 2.32, 1.11), full size (0.8, 0.28, 0.28): y 2.18-2.46, z 0.97-1.25.
        self.assertEqual((round(min(ys) - 2.46, 2), round(max(ys) - 2.18, 2)), (0.14, 0.43))
        self.assertEqual((round(min(zs) - 0.97, 2), round(max(zs) - 0.97, 2)), (0.07, 0.09))
        self.assertEqual((round(1.25 - max(zs), 2), round(1.25 - min(zs), 2)), (0.19, 0.21))
        rotated = (package / "plugins/ader/action/custom/rotated.py").read_text()
        self.assertIn("delta_R = current_R @ self._initial_R_map[obj_name].T", rotated)
        self.assertIn("if self._pass_frame >= 2:", rotated)


class G1Cartesian(CartesianKinematics):
    """CartesianKinematics with the G1 spec, binding body/head limits and robot model."""

    def __init__(self, spec, **kwargs):
        super().__init__(**kwargs)
        g1 = G1Kinematics(spec)
        self.spec, self.body_limits, self.head_limits = spec, g1.body_limits, g1.head_limits
        self.robot_model = g1.robot_model


def g1_observed(left=(.4, .2, .8), right=(.4, -.2, .8), quat=(0., 0., 0., 1.)):
    rotvec = Rotation.from_quat(quat).as_rotvec().tolist()
    payload = g1_request(arms=[*left, *rotvec, 0., *right, *rotvec, 0.])
    poses = {"left_arm": dict(position=list(left), orientation=list(quat)),
             "right_arm": dict(position=list(right), orientation=list(quat))}
    payload["params"]["states"]["end_pose"] = {"base_link": deepcopy(poses), "arm_base_link": deepcopy(poses)}
    return payload


class G1MotionTests(unittest.TestCase):
    ON = dict(G1_RC, g1_motion_extensions=True, ik_seeds="multi", ik_alternatives=True)

    def test_g1_accepts_seeds_and_alternatives_only_with_the_option(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        self.assertEqual(spec("g1_omnipicker").opt_in_motion_switches, ("ik_seeds", "ik_alternatives"))
        self.assertFalse(spec("g1_omnipicker").motion_features)
        rc = Config.from_dict({"robocoliseum": self.ON}).robocoliseum
        self.assertEqual((rc.ik_seeds, rc.ik_alternatives), ("multi", True))
        for change, reason in (({"g1_motion_extensions": False}, "ik_seeds_unavailable_on_profile"),
                               ({"contact_geometry": "registered"}, "contact_geometry_requires_omnipicker_geometry"),
                               ({"cartesian_line_path": True}, "cartesian_line_path_unavailable_on_profile"),
                               ({"gripper_center_reference": True}, "gripper_center_reference_requires"),
                               ({"gripper_until_still": True}, "gripper_until_still_unavailable_on_profile"),
                               ({"insert_primitive": True, "chunk_dispatch": True}, "insert_primitive_unavailable"),
                               ({"pinch_point": True}, "pinch_point")):
            with self.subTest(change=change), self.assertRaisesRegex(ConfigError, reason):
                Config.from_dict({"robocoliseum": {**self.ON, **change}})
        # The option alone (switches off) is a valid no-op; the other robots have no opt-in list.
        Config.from_dict({"robocoliseum": dict(G1_RC, g1_motion_extensions=True)})
        for profile in ("arx", "agilex", "g2_crsb_wuji"):
            self.assertEqual(spec(profile).opt_in_motion_switches, ())

    def test_opt_in_lists_fail_early(self):
        from dataclasses import fields, replace
        from auriga.core.config import RoboColiseumConfig
        from auriga.robot.backends.robocoliseum.embodiments import (OPT_IN_MOTION_OPTIONS, opt_in_motion_switches,
                                                                     spec, specs)
        with self.assertRaisesRegex(ValueError, "embodiment_opt_in_motion_switch_unsupported"):
            replace(spec("g1_omnipicker"), opt_in_motion_switches=("ik_seeds", "contact_geometry"))
        with self.assertRaisesRegex(ConfigError, "embodiment_opt_in_motion_option_missing:arx"):
            opt_in_motion_switches(replace(spec("arx"), opt_in_motion_switches=("ik_seeds",)),
                                   Config().robocoliseum)
        names = {item.name for item in fields(RoboColiseumConfig)}
        for profile, option in OPT_IN_MOTION_OPTIONS.items():
            self.assertIn(option, names)
            self.assertTrue(spec(profile).opt_in_motion_switches)
            with self.assertRaisesRegex(ConfigError, f"{option}_requires_{profile}"):
                Config.from_dict({"robocoliseum": {option: True}})
        self.assertEqual({found.profile for found in specs().values() if found.opt_in_motion_switches},
                         set(OPT_IN_MOTION_OPTIONS))

    def test_tool_schema_gains_the_options_only_when_on(self):
        from auriga.runtime.actions.robocoliseum import definition
        off = definition(Config.from_dict({"robocoliseum": G1_RC}).robocoliseum)["inputSchema"]["properties"]
        on = definition(Config.from_dict({"robocoliseum": self.ON}).robocoliseum)["inputSchema"]["properties"]
        self.assertFalse({"ik_seeds", "max_alternatives"} & set(off))
        self.assertTrue({"ik_seeds", "max_alternatives", "alternative_z_offsets_m"} <= set(on))
        self.assertNotIn("eef_reference", on)
        self.assertEqual({key: value for key, value in on.items() if key in off}, off)

    def backend(self, kinematics, robocoliseum):
        from auriga.robot.backends.robocoliseum.backend import RobotBackend
        from auriga.robot.backends.robocoliseum.protocol import Bridge
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bridge = Bridge()
        backend = RobotBackend(config=Config.from_dict({"robocoliseum": robocoliseum}), run_dir=temporary.name,
                               bridge=bridge, kinematics=kinematics, observation_profile="rgbd_proprio_calibrated_v1")
        self.addCleanup(backend.close)
        bridge.connect()
        bridge.receive(g1_observed(left=(.4, .2, .7), right=(.4, -.2, .7)))
        backend.start()
        return backend

    @staticmethod
    def action(command):
        from auriga.robot.backends.robocoliseum.contract import FRAME, TCP
        return dict(type="RoboColiseumAction", action_id="g1-motion", based_on_observation_id="o", mode="absolute",
                    frame_id=FRAME, tcp_config_id=TCP, command=command, timeout_s=2.)

    def test_multi_seed_rescues_a_g1_target_from_the_joint_limit_centre(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        g1 = spec("g1_omnipicker")
        # The arms stand at z 0.7 and the target is z 0.8. The solve converges only from the joint-limit-centre
        # seed (x joint 0); the chain/measured seed has x = 0.4.
        reachable = lambda side, target, seed: abs(seed[0]) < 1e-9  # noqa: E731
        command = eef_command([[.4, .2, .8, 0., 0., 0., 1.]])
        off = self.backend(G1Cartesian(g1, reachable=reachable), G1_RC).preview_motion(self.action(command))
        self.assertNotEqual(off["status"], "admissible")
        self.assertNotIn("ik_seeding", off)
        on = self.backend(G1Cartesian(g1, reachable=reachable), self.ON).preview_motion(self.action(command))
        self.assertEqual(on["status"], "admissible", on.get("rejection_reason"))
        self.assertIn("ik_seeding", on)

    def test_alternatives_report_a_reachable_g1_pose(self):
        from auriga.robot.backends.robocoliseum.embodiments import spec
        g1 = spec("g1_omnipicker")
        reachable = lambda side, target, seed: side == "right" or target[2] >= .85  # noqa: E731
        command = eef_command([[.4, .2, .8, 0., 0., 0., 1.]])
        result = self.backend(G1Cartesian(g1, reachable=reachable), self.ON).preview_motion(self.action(command))
        self.assertNotEqual(result["status"], "admissible")
        (report,) = result["alternatives"]
        self.assertEqual(report["arm"], "left")
        self.assertEqual(report["reachable"][0]["family"], "base_z_offset_m")
        self.assertAlmostEqual(report["reachable"][0]["position_m"][2], .86)


if __name__ == "__main__":
    unittest.main()
