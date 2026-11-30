"""The RoboCasa365 public task rules (auriga/cortex/context/robocasa_task_rules.json, robocasa.public_task_rules): every
Target50 task has its success conditions, the model-visible text names no simulator or evaluator internals, no
episode end and no provenance, a task without an entry is refused, and the text reaches the model unchanged. Version 2
(robocasa_task_rules_v2.json, robocasa.public_task_rules_catalog=v2) changes exactly the rules defined through a fixture
joint or a state the fixture draws, keeps every other entry of version 1, and passes the same scans."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from auriga.cortex.context.public_task_rules import (ROBOCASA_CATALOG_PATH, ROBOCASA_CATALOG_V2_PATH,
                                                     robocasa_public_task_rules)

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / "benchmarks/robocasa365-target50-dev/group.json"
HORIZONS = ROOT / "auriga/robot/backends/robocasa/horizons.json"
# Internal names the model-visible rules may not contain: RoboCasa/robosuite identifiers (obj, fxtr, MuJoCo body and
# site handles, the success predicate), any snake_case or CamelCase identifier (task and fixture classes included),
# source files and line references. Words of natural language (object, fixture, simulated time) pass.
INTERNAL_NAMES = (
    ("obj identifier", r"\bobjs?\b|\bobj_\w*|\w+_obj\b|_obj_"),
    ("fxtr identifier", r"fxtr"),
    ("MuJoCo state array", r"xpos|xquat|xmat|qpos"),
    ("body id", r"body_id|name2id"),
    ("MuJoCo site", r"\bsites?\b"),
    ("simulator handle", r"\bsim\.|\benv\.|\bself\.|\bOU\."),
    ("success predicate", r"check_success"),
    ("snake_case identifier", r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"),
    ("CamelCase identifier", r"\b[A-Z][a-z0-9]+[A-Z]\w*"),
    ("source file", r"\.py\b|\.xml\b|robocasa/|:\d"),
)
# Nothing in the rules may say when or why an episode ends or what a continuation means.
EPISODE_END = ("terminat", "episode end", "ends the episode", "end of the episode", "ends automatically",
               "continuation", "is over")


def internal_names(text, task_names=()):
    """(kind, match) for every internal name in ``text``: INTERNAL_NAMES and the RoboCasa task class names."""
    found = [(kind, match.group(0)) for kind, pattern in INTERNAL_NAMES for match in re.finditer(pattern, text)]
    return found + [("task class name", name) for name in task_names if name in text]


def catalog():
    return json.loads(ROBOCASA_CATALOG_PATH.read_text(encoding="utf-8"))


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]
        cls.task_names = tuple(json.loads(HORIZONS.read_text())["horizons"])      # every RoboCasa 1.0.1 task class

    def test_every_target50_task_has_its_rules_and_provenance(self):
        document = catalog()
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(sorted(document["tasks"]), sorted(self.tasks))
        self.assertEqual((document["version"], document["heading"]), (1, "Task success conditions:"))
        source = document["derived_from"]
        self.assertEqual((source["package"], source["version"], source["repository"]),
                         ("robocasa", "1.0.1", "https://github.com/robocasa/robocasa"))
        self.assertRegex(source["commit"], r"^[0-9a-f]{40}$")
        digest = hashlib.sha256(ROBOCASA_CATALOG_PATH.read_bytes()).hexdigest()
        for task in self.tasks:
            with self.subTest(task=task):
                entry, record = document["tasks"][task], robocasa_public_task_rules(task)
                self.assertTrue(entry["public_rules"])
                self.assertEqual(record["text"], "Task success conditions:\n"
                                 + "\n".join("- " + rule for rule in entry["public_rules"]))
                self.assertEqual((record["task"], record["catalog"], record["version"], record["status"],
                                  record["catalog_sha256"], record["public_rules"]),
                                 (task, "robocasa365", 1, "documented", digest, entry["public_rules"]))
                self.assertEqual((record["derived_from"], record["source_lines"]), (source, entry["source"]))
                # Every rule is traced to the RoboCasa source by file and line range.
                for line in entry["source"]:
                    self.assertRegex(line, r"^robocasa/[\w/]+\.(py|xml):\d+")
                self.assertTrue(entry["thresholds"])
                self.assertIn(entry["review"]["verdict"], ("verified", "corrected"))

    def test_the_corrections_of_the_independent_review_are_recorded(self):
        tasks = catalog()["tasks"]
        corrected = {task for task, entry in tasks.items() if entry["review"]["verdict"] == "corrected"}
        self.assertEqual(corrected, {"CategorizeCondiments", "NavigateKitchen", "PickPlaceCounterToCabinet",
                                     "PickPlaceSinkToCounter", "RecycleBottlesByType", "StirVegetables",
                                     "WashFruitColander"})
        for task in corrected:
            self.assertTrue(tasks[task]["review"]["corrections"])
        # Two of the corrected texts, as the review found them: open shelving has no top panel, and the third middle
        # bottle's type is drawn at random rather than judged from its appearance.
        self.assertIn("on open shelving, which has no top panel", tasks["CategorizeCondiments"]["public_rules"][0])
        self.assertIn("chosen at random each episode and is not stated in the instruction",
                      tasks["RecycleBottlesByType"]["public_rules"][0])
        self.assertNotIn("appearance", " ".join(tasks["RecycleBottlesByType"]["public_rules"]))

    def test_the_rules_text_names_no_internals_episode_end_or_provenance(self):
        from test_robocasa_identity_render import PROFILE_FORBIDDEN
        document = catalog()
        provenance = [document["derived_from"]["commit"], document["derived_from"]["commit"][:7], "1.0.1",
                      "github.com", "rpent", "RLinf"]
        for task in self.tasks:
            with self.subTest(task=task):
                record = robocasa_public_task_rules(task)
                text = record["text"]
                self.assertEqual(internal_names(text, self.task_names), [])
                self.assertEqual([word for word in PROFILE_FORBIDDEN + EPISODE_END if word in text], [])
                self.assertEqual([item for item in provenance + record["source_lines"] if item in text], [])

    def test_the_scan_finds_each_kind_of_internal_name(self):
        planted = {"obj identifier": "the obj must touch", "fxtr identifier": "near the fxtr",
                   "MuJoCo state array": "its xpos", "body id": "the body_id of the mug",
                   "MuJoCo site": "the gripper's grip site", "simulator handle": "env.check_contact()",
                   "success predicate": "_check_success passes", "snake_case identifier": "gripper_obj_far holds",
                   "CamelCase identifier": "the ToasterOven door", "source file": "object_utils.py:587"}
        for kind, text in planted.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, [found for found, _ in internal_names(text)])
        self.assertEqual(internal_names("NavigateKitchen", self.task_names)[-1], ("task class name", "NavigateKitchen"))
        # Natural language passes: objects, the opposite side, simulated time, the environment, 0.7-0.9 m.
        self.assertEqual(internal_names("The object on the opposite side, after 0.25 s of simulated time in the "
                                        "environment, 0.7-0.9 m above the floor."), [])

    def test_a_task_without_an_entry_is_refused(self):
        for task in ("NotATarget50Task", "OpenDrawer ", None, ""):
            with self.subTest(task=task), self.assertRaisesRegex(
                    ValueError, "^robocasa_public_task_rules_unavailable:"):
                robocasa_public_task_rules(task)

    def test_invalid_entries_are_rejected(self):
        good = dict(public_rules=["Rule."], source=["robocasa/x.py:1-2 (what)"])
        cases = (dict(good, public_rules=[]), dict(good, public_rules=[""]), dict(good, public_rules=[None]),
                 dict(good, public_rules="Rule."), dict(good, public_rules=["Two\nlines."]), dict(good, source=[]),
                 dict(good, source=["elsewhere.py:1"]))
        for entry in cases:
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "catalog.json"
                path.write_text(json.dumps(dict(version=1, heading="Task success conditions:", derived_from={},
                                                tasks={"Fixture": entry})))
                with patch("auriga.cortex.context.public_task_rules.ROBOCASA_CATALOG_PATH", path), \
                        self.assertRaisesRegex(ValueError, "^invalid_public_task_rules_catalog:Fixture$"):
                    robocasa_public_task_rules("Fixture")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.json"
            path.write_text(json.dumps(dict(version=1, heading="Task success conditions:", derived_from={},
                                            tasks={"Fixture": good})))
            with patch("auriga.cortex.context.public_task_rules.ROBOCASA_CATALOG_PATH", path):
                self.assertEqual(robocasa_public_task_rules("Fixture")["text"], "Task success conditions:\n- Rule.")

    def test_the_catalog_ships_as_package_data(self):
        package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
        self.assertIn("robocasa_task_rules.json", package_data["auriga.cortex.context"])
        self.assertIn("auriga/cortex/context/robocasa_task_rules.json", (ROOT / "scripts/build_package.py").read_text())


# The tasks whose rules version 2 changes: each states a fixture-joint condition (the sink lever and spout, a burner
# knob, a cabinet, fridge, microwave, toaster-oven or dishwasher door, a drawer or rack slide, the toaster or kettle
# lever, the mixer head, the toaster-oven timer) or a state the fixture draws (the coffee stream).
V2_CHANGED = {"ArrangeTea", "CloseFridge", "CloseToasterOvenDoor", "GetToastedBread", "HeatKebabSandwich",
              "KettleBoiling", "LoadDishwasher", "OpenCabinet", "OpenDrawer", "OpenStandMixerHead", "PreSoakPan",
              "PrepareCoffee", "RinseSinkBasin", "SearingMeat", "SlideDishwasherRack", "SteamInMicrowave",
              "StirVegetables", "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet",
              "WaffleReheat", "WashFruitColander", "WashLettuce", "WeighIngredients"}
# Version 2 provenance a changed entry adds to the version 1 fields.
V2_ENTRY_FIELDS = {"v1_rules", "fixture_models", "second_pass"}
SINK_TASKS = ("TurnOnSinkFaucet", "PreSoakPan", "RinseSinkBasin", "WashFruitColander", "WashLettuce")
BURNER_TASKS = ("KettleBoiling", "SearingMeat", "StirVegetables", "TurnOffStove")


def catalog_v2():
    return json.loads(ROBOCASA_CATALOG_V2_PATH.read_text(encoding="utf-8"))


class CatalogV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]
        cls.task_names = tuple(json.loads(HORIZONS.read_text())["horizons"])
        cls.v1, cls.v2 = catalog(), catalog_v2()

    def text(self, task):
        return robocasa_public_task_rules(task, "v2")["text"]

    def test_every_target50_task_has_its_v2_rules_and_provenance(self):
        document = self.v2
        self.assertEqual(sorted(document["tasks"]), sorted(self.tasks))
        self.assertEqual((document["version"], document["heading"], document["runtime_source"]),
                         (2, "Task success conditions:", self.v1["runtime_source"]))
        source = dict(document["derived_from"])
        fixtures = source.pop("fixture_models")
        self.assertEqual(source, self.v1["derived_from"])                    # the same RoboCasa source and commit
        self.assertEqual(set(fixtures["categories"]),
                         {"sinks", "stoves", "stovetops", "microwaves", "toasters", "toaster_ovens", "dishwashers",
                          "fridges", "coffee_machines", "electric_kettles", "stand_mixers"})
        for category, value in fixtures["categories"].items():
            with self.subTest(category=category):
                self.assertGreaterEqual(value["models"], 24)
                self.assertRegex(value["model_files_sha256"], r"^[0-9a-f]{64}$")
        digest = hashlib.sha256(ROBOCASA_CATALOG_V2_PATH.read_bytes()).hexdigest()
        for task in self.tasks:
            with self.subTest(task=task):
                entry, record = document["tasks"][task], robocasa_public_task_rules(task, "v2")
                self.assertEqual(record["text"], "Task success conditions:\n"
                                 + "\n".join("- " + rule for rule in entry["public_rules"]))
                self.assertEqual((record["task"], record["catalog"], record["version"], record["status"],
                                  record["catalog_sha256"], record["public_rules"], record["source_lines"]),
                                 (task, "robocasa365", 2, "documented", digest, entry["public_rules"], entry["source"]))
                self.assertEqual(record["derived_from"], document["derived_from"])
                # Source code by file and line range; fixture models by category, every model of it.
                for line in entry["source"]:
                    self.assertRegex(line, r"^robocasa/[\w/]+\.(py|xml):\d+|^robocasa/models/assets/fixtures/\w+/\*/"
                                           r"model\.xml \(.+: \d+ models\)$")
                self.assertTrue(entry["thresholds"])
                self.assertIn(entry["review"]["verdict"], ("verified", "corrected"))

    def test_only_the_fixture_joint_and_drawn_state_rules_change(self):
        changes = self.v2["changes_from_v1"]
        self.assertEqual(set(changes["changed_tasks"]), V2_CHANGED)
        self.assertEqual(sorted(changes["unchanged_tasks"]), sorted(set(self.tasks) - V2_CHANGED))
        for task in self.tasks:
            with self.subTest(task=task):
                old, new = self.v1["tasks"][task], self.v2["tasks"][task]
                if task not in V2_CHANGED:
                    self.assertEqual(new, old)                               # every field of version 1, verbatim
                    self.assertEqual(self.text(task), robocasa_public_task_rules(task)["text"])
                    continue
                self.assertEqual(set(new) - set(old), V2_ENTRY_FIELDS)
                self.assertEqual(new["v1_rules"], old["public_rules"])
                self.assertNotEqual(new["public_rules"], old["public_rules"])
                self.assertEqual(new["review"], old["review"])
                self.assertEqual(new["thresholds"][:len(old["thresholds"])], old["thresholds"])
                self.assertEqual(new["source"][:len(old["source"])], old["source"])
                self.assertTrue(new["fixture_models"])
                # Every new sentence went through the second, refuting pass and its outcome is recorded.
                self.assertTrue(new["second_pass"])
                for check in new["second_pass"]:
                    self.assertTrue(check["claim"] and check["check"])
                    self.assertRegex(check["verdict"], r"^(holds|corrected)")
                # A rule version 2 keeps is the version 1 text; at most two rules are added.
                kept = [rule for rule in new["public_rules"] if rule in old["public_rules"]]
                self.assertEqual(kept, [rule for rule in old["public_rules"] if rule in new["public_rules"]])
                self.assertLessEqual(len(new["public_rules"]) - len(old["public_rules"]), 1)
        # Every top-level field but the version, its date and scope, the fixture provenance and the change record
        # is version 1's.
        same = {key: value for key, value in self.v2.items()
                if key not in ("version", "created_at", "scope", "derived_from", "changes_from_v1", "tasks")}
        self.assertEqual(same, {key: value for key, value in self.v1.items()
                                if key not in ("version", "created_at", "scope", "derived_from", "tasks")})

    def test_no_v2_rule_states_a_joint_value_the_actor_cannot_read(self):
        """Version 1 stated joint angles wrapped into [0, 2 pi) and fractions of a joint range; version 2 states the
        moving part, its axis relative to the fixture's front, its travel and the threshold as a fraction of it."""
        for task in self.tasks:
            with self.subTest(task=task):
                text = self.text(task)
                for phrase in ("wrapped into", "joint angle", "joint range", "hinge range", "of its range",
                               "handle angle", "knob angle", "2π − 0.35", "2 pi - 0.35"):
                    self.assertNotIn(phrase, text)
        for task in V2_CHANGED:
            with self.subTest(task=task):
                self.assertRegex(self.text(task), r"travel|stays visible")

    def test_the_sink_rules_name_the_lever_the_temperature_swing_and_the_water_column(self):
        for task in SINK_TASKS:
            with self.subTest(task=task):
                text = self.text(task)
                for phrase in ("single lever", "about the horizontal axis that runs from the front of the sink to the "
                               "back", "its top moving to the right as seen from the front", "0.5 rad (about 29°)",
                               "more than 0.40 rad (about 23°)", "more than 80% of", "Tilting it the other way never "
                               "turns the water on", "forward-and-back swing (about the left-to-right axis, up to 45° "
                               "each way) only sets the water temperature", "translucent light-blue",
                               "vanishes when the water is off"):
                    self.assertIn(phrase, text)
        # The column swings with the spout where the spout's position matters.
        for task in ("RinseSinkBasin", "WashFruitColander", "WashLettuce"):
            self.assertIn("swings with", self.text(task))
        rinse = self.text("RinseSinkBasin")
        self.assertIn("right when swung π/6 rad or more to the right as seen from the front", rinse)
        self.assertIn("left when swung π/6 rad or more to the left", rinse)

    def test_the_burner_rules_name_the_knob_direction_and_the_flame_marker(self):
        for task in BURNER_TASKS:
            with self.subTest(task=task):
                text = self.text(task)
                self.assertIn("Each knob turns one way only from off", text)
                self.assertRegex(text, r"180(°| deg) to 215(°| deg) \(3\.14 to 3\.75 rad\)")
                self.assertIn("on a stove with an oven below, the knobs face forward", text)
                self.assertIn("on a cooktop without an oven", text)
                self.assertIn("flame marker", text)
        self.assertIn("turned off clockwise", self.text("TurnOffStove"))
        for task in ("KettleBoiling", "SearingMeat", "StirVegetables"):
            self.assertIn("counterclockwise as seen from the front", self.text(task))
        # The stirring-count rule still counts rules 1 to 4: the knob rule is appended after the numbered rules.
        stir = self.v2["tasks"]["StirVegetables"]["public_rules"]
        self.assertTrue(stir[-1].startswith("A burner is lit while its knob is turned at least 0.35 rad"))
        self.assertIn("rules 1 to 4", stir[4])

    def test_the_door_lever_and_slide_rules_name_axis_travel_and_threshold(self):
        expected = {
            "ArrangeTea": ("vertical hinge on its outer side edge", "90 deg (1.57 rad)", "0.5% of that travel"),
            "OpenCabinet": ("vertical hinge on its outer side edge", "90 deg (1.57 rad)", "90% of its travel"),
            "WeighIngredients": ("vertical hinge on its outer side edge", "90° (1.57 rad)", "0.5% of that travel"),
            "CloseFridge": ("vertical hinge along one side edge", "90° (1.57 rad)", "0.5% of that travel"),
            "CloseToasterOvenDoor": ("hinged along its bottom edge", "79° to 90° (1.37 to 1.57 rad)",
                                     "0.5% of its travel"),
            "HeatKebabSandwich": ("hinged along its bottom edge", "clockwise as seen from the front",
                                  "by 10% to 70% of its travel", "past about 74% of its travel"),
            "LoadDishwasher": ("hinged along its bottom edge", "28° to 47° (0.49 to 0.82 rad)", "5% of its travel"),
            "SlideDishwasherRack": ("front-to-back axis", "0.2 to 0.4 m", "fraction of that slide travel"),
            "OpenDrawer": ("front-to-back axis", "0.55 times the drawer's front-to-back depth", "95%"),
            "OpenStandMixerHead": ("hinge at its rear", "58° to 90° (1.01 to 1.57 rad)", "99% of its travel"),
            "GetToastedBread": ("slides straight down", "about 3.7 to 7.6 cm", "90% of that travel"),
            "TurnOnElectricKettle": ("pressed down", "about 2 to 25 mm", "95% of its travel"),
            "SteamInMicrowave": ("vertical hinge on its left edge", "90° (1.57 rad)", "0.5%) of that travel"),
            "TurnOnMicrowave": ("vertical hinge on its left edge", "90° (1.57 rad)", "90% of its travel"),
            "WaffleReheat": ("vertical hinge on its left edge", "90° (1.57 rad)", "90% of its travel"),
        }
        for task, phrases in expected.items():
            with self.subTest(task=task):
                for phrase in phrases:
                    self.assertIn(phrase, self.text(task))
        # Where the fixture draws nothing for its on state, the rule says so; where it draws, the rule names it.
        for task in ("SteamInMicrowave", "TurnOnMicrowave", "WaffleReheat"):
            self.assertIn("Nothing visible changes when the microwave switches on or off", self.text(task))
        self.assertIn("Apart from the held lever the toaster shows no sign of being on", self.text("GetToastedBread"))
        self.assertIn("nothing else shows that it is on", self.text("TurnOnElectricKettle"))
        self.assertIn("a brown stream (two on twin-spout machines) appears above the cup position",
                      self.text("PrepareCoffee"))
        self.assertIn("Freezer doors and the fridge's drawers are not checked.", self.text("CloseFridge"))

    def test_travels_are_stated_at_the_kitchens_scale_and_the_timer_turn_counts_on_every_model(self):
        """A kitchen scales each fixture to its registry or layout size, and a single-axis slide's range with it, so a
        travel in metres is the scaled one (the toaster levers' model files say 4.5 to 7.5 cm, the kitchen 3.75 to 7.55);
        the toaster-oven timer rule names the turn that counts on all 50 models and the one model where no turn is
        needed and a turn past about 74% no longer counts."""
        method = self.v2["derived_from"]["fixture_models"]["method"]
        self.assertIn("multiplies the range of every slide joint along a single axis by the smallest of the three "
                      "scale factors (robocasa/models/objects/objects.py:108-121)", method)
        for task in ("GetToastedBread", "TurnOnElectricKettle", "SlideDishwasherRack"):
            with self.subTest(task=task):
                entry = self.v2["tasks"][task]
                self.assertIn("robocasa/models/objects/objects.py:108-121 (a slide joint along one axis: range x the "
                              "smallest scale factor)", entry["source"])
                self.assertTrue(any("In a kitchen" in fact for fact in entry["fixture_models"]))
        self.assertNotIn("4.5 to 7.5 cm", self.text("GetToastedBread"))
        self.assertNotIn("2 to 30 mm", self.text("TurnOnElectricKettle"))
        timer = self.text("HeatKebabSandwich")
        self.assertNotIn("must be turned clockwise", timer)
        self.assertNotIn("at least 10% of its travel", timer)
        self.assertIn("on that one the knob already counts where it starts", timer)

    def test_the_v2_text_names_no_internals_episode_end_or_provenance(self):
        from test_robocasa_identity_render import PROFILE_FORBIDDEN
        source = self.v2["derived_from"]
        provenance = [source["commit"], source["commit"][:7], "1.0.1", "github.com", "rpent", "RLinf", "huggingface",
                      "lightwheel", "model.xml", "box.com", "2026-11-22",
                      *(value["model_files_sha256"] for value in source["fixture_models"]["categories"].values()),
                      *source["fixture_models"]["categories"]]
        for task in self.tasks:
            with self.subTest(task=task):
                record = robocasa_public_task_rules(task, "v2")
                text = record["text"]
                self.assertEqual(internal_names(text, self.task_names), [])
                self.assertEqual([word for word in PROFILE_FORBIDDEN + EPISODE_END if word in text], [])
                self.assertEqual([item for item in provenance + record["source_lines"] if item in text], [])

    def test_the_catalog_setting_selects_the_file(self):
        for task in ("OpenDrawer", "TurnOnSinkFaucet"):
            with self.subTest(task=task):
                self.assertEqual(robocasa_public_task_rules(task), robocasa_public_task_rules(task, "v1"))
                self.assertEqual(robocasa_public_task_rules(task)["version"], 1)
                self.assertEqual(robocasa_public_task_rules(task, "v2")["version"], 2)
        with self.assertRaisesRegex(ValueError, "^unknown_robocasa_task_rules_catalog:v3$"):
            robocasa_public_task_rules("OpenDrawer", "v3")
        with self.assertRaisesRegex(ValueError, "^robocasa_public_task_rules_unavailable:NotATarget50Task"):
            robocasa_public_task_rules("NotATarget50Task", "v2")
        # Version 2 entries are validated like version 1's.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.json"
            path.write_text(json.dumps(dict(version=2, heading="Task success conditions:", derived_from={},
                                            tasks={"Fixture": dict(public_rules=["Two\nlines."], source=["robocasa/x"])})))
            with patch("auriga.cortex.context.public_task_rules.ROBOCASA_CATALOG_V2_PATH", path), \
                    self.assertRaisesRegex(ValueError, "^invalid_public_task_rules_catalog:Fixture$"):
                robocasa_public_task_rules("Fixture", "v2")

    def test_the_v2_catalog_ships_as_package_data(self):
        package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
        self.assertIn("robocasa_task_rules_v2.json", package_data["auriga.cortex.context"])
        self.assertIn("auriga/cortex/context/robocasa_task_rules_v2.json", (ROOT / "scripts/build_package.py").read_text())


if __name__ == "__main__":
    unittest.main()
