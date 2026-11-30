"""robocoliseum.submission_compliance (auriga/core/submission_compliance.py).

The official route-inference protocol keeps checker requirements, task evaluation, live score progress and step
budgets local to evaluation. These tests check that the mode rejects every option that would put them into the
model's context, that the shipped submission configurations load, and that the rendered start payload (task prompt,
developer instructions and tool definitions) of every Season II task name under those configurations contains none
of the texts that docs/design/robocoliseum-submission-compliance.md classifies as checker-derived. The
default-off byte identity is checked separately by scripts/s2_identity_render.py against the base revision.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from auriga.core.config import Config, ConfigError, _merge
from auriga.core.submission_compliance import FORBIDDEN_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load_render_script():
    spec = importlib.util.spec_from_file_location("s2_identity_render", ROOT / "scripts/s2_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RENDER = _load_render_script()

# A non-off value for every forbidden option (the compliance check runs before the options' own cross-checks).
ON_VALUES = {
    "stage_budget": "official_step_limits", "stage_step_limits": "[450,750]", "stage_clock": True,
    "wait_until_check": True, "gripper_until_still": True, "evaluator_semantics_notes": True,
    "evaluator_notes_g2_liftup": True, "evaluator_notes_season2": True, "evaluator_notes_season2_version": "v3",
    "evaluator_notes_season2_finemanip": True, "evaluator_notes_season2_finemanip_version": "v2",
    "evaluator_notes_pour_spawn": True, "task_mechanism_notes": True, "task_mechanism_notes_version": "v5",
    "hang_grasp_hint": True, "hang_thread_protocol": True, "pour_spawn_frame_note": True, "ink_overlap_note": True,
    "wuji_notes_version": "v2",
}


def base_document():
    return json.loads((CONFIGS / "robocoliseum-submission-s2.json").read_text())


def profiles():
    return json.loads((CONFIGS / "robocoliseum-submission-s2-profiles.json").read_text())["profiles"]


def season1_document():
    return json.loads((CONFIGS / "robocoliseum-submission-s1.json").read_text())


def profile_overrides(name, document=None):
    """The render overrides of one shipped profile: base robocoliseum section plus that profile's overlay (Season I:
    ``document``'s section alone), without the deployment bindings the render fixture supplies itself (paths, host,
    port, SAM)."""
    rc = (dict(document["robocoliseum"]) if document is not None
          else _merge(base_document()["robocoliseum"], profiles()[name]["robocoliseum"]))
    for key in ("host", "port", "sam_endpoint", "ik_solver_config", "control_binding"):
        rc.pop(key, None)
    return rc


def _texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _slices(text, width=60):
    """Distinctive slices of a forbidden text: its start and, for long texts, its middle."""
    text = " ".join(text.split())
    if len(text) < 20:
        return []
    result = [text[:width]]
    if len(text) > 3 * width:
        middle = len(text) // 2
        result.append(text[middle:middle + width])
    return result


def forbidden_substrings():
    """Substrings that must not occur in a compliant render (docs/design/robocoliseum-submission-compliance.md,
    class (c) rows): slices of every checker-, problem- or task-asset-derived note text, plus fixed phrases of the
    removed sentences and the step-budget and checker-cadence vocabulary."""
    from auriga.robot.backends.robocoliseum import (check_wait, dispatch_budget, evaluator_notes, s2_guidance,
                                                    stage_budget, stage_clock, task_mechanism_notes)
    from auriga.robot.backends.robocoliseum.embodiments import wbc, wuji
    texts = [evaluator_notes.HEADER, evaluator_notes.S2_HEADER, evaluator_notes.G2_LIFTUP[0],
             task_mechanism_notes.HEADER, task_mechanism_notes.V6_GENERAL, task_mechanism_notes.HANG_GRASP_HINT,
             task_mechanism_notes.HANG_THREAD_PROTOCOL, task_mechanism_notes.POUR_SPAWN_FRAME_NOTE,
             task_mechanism_notes.INK_OVERLAP_NOTE, task_mechanism_notes.POUR_PRIMITIVE_NOTE,
             dispatch_budget._SCORE_SENTENCE, wuji._EVALUATOR_GRIPPER, wbc._BASE_CHECKS, wbc.MECHANISM_HEADER,
             stage_budget.instructions("official_step_limits"), stage_budget.instructions("checks", "v4a"),
             stage_clock.instructions(None)]
    for table in (evaluator_notes.NOTES, evaluator_notes.S2_NOTES, evaluator_notes.V4A_TEXT, wbc.WBC_NOTES):
        texts += [value[0] if isinstance(value, tuple) else value for value in table.values()]
    for table in (task_mechanism_notes.NOTES, task_mechanism_notes.NOTES_V2, task_mechanism_notes.NOTES_V3,
                  task_mechanism_notes.NOTES_V4, task_mechanism_notes.NOTES_V5, task_mechanism_notes.NOTES_V6):
        texts += [value[0] for value in table.values()]
    texts += list(_texts(wbc.MECHANISM_NOTES)) + list(_texts(wbc.MECHANISM_NOTES_V6))
    texts += list(_texts(wuji._EVALUATOR)) + list(_texts(wuji._EVALUATOR_V2))
    result = {piece for text in texts if isinstance(text, str) for piece in _slices(text)}
    # The sentences replaced inside texts that stay on (exact phrases).
    result |= {old for old, _ in s2_guidance.COMPLIANT_EDITS}
    result |= {"The native task checker runs every 30 control rows", "the link the task checks use",
               "The episode ends after", "Scoring uses one dispatch budget", "every G2 manip problem that uses LiftUp",
               "advance native steps and task checks"}
    # Step-budget, stage-clock and checker-cadence vocabulary and the cited checker sources.
    result |= {"StepOut", "stage_step_limits", "Native step budget", "check_period_steps", "next_check_step",
               "stage_mark", "stage_clock", "task_check_interval_native_steps", "official task check",
               "consecutive checks", "consecutive evaluations", "problems.json", "llm_task", "scene.usda",
               "policy_budget", "completion bonus", "1.5 times the baseline"}
    assert check_wait.WAIT_DESCRIPTION.count("The native task checker runs every 30 control rows") == 1
    return sorted(result)


class OptionTests(unittest.TestCase):
    def test_every_forbidden_option_is_rejected_by_name(self):
        self.assertEqual(sorted(ON_VALUES), sorted(name for name, _ in FORBIDDEN_OPTIONS))
        for name, value in ON_VALUES.items():
            with self.subTest(option=name):
                with self.assertRaisesRegex(ConfigError, "submission_compliance_forbids:.*" + name):
                    Config.from_dict(_merge(base_document(), {"robocoliseum": {name: value}}))

    def test_all_violations_are_listed_together(self):
        with self.assertRaises(ConfigError) as caught:
            Config.from_dict(_merge(base_document(), {"robocoliseum": {
                "stage_budget": "official_step_limits", "stage_clock": True, "task_mechanism_notes": True}}))
        self.assertEqual(str(caught.exception),
                         "submission_compliance_forbids:stage_budget,stage_clock,task_mechanism_notes")

    def test_launcher_task_notes_are_rejected(self):
        with self.assertRaisesRegex(ConfigError, "submission_compliance_forbids:run.task_notes"):
            Config.from_dict(_merge(base_document(), {"run": {"task_notes": "x", "task_notes_source": "operator"}}))

    def test_sandbox_and_memories_are_required(self):
        with self.assertRaises(ConfigError) as caught:
            Config.from_dict(_merge(base_document(), {"features": {"sandbox_enabled": False},
                                                      "model": {"native_memories": True}}))
        self.assertEqual(str(caught.exception), "submission_compliance_requires:"
                         "features.sandbox_enabled=true,model.native_memories=false")
        for override in ({"features": {"sandbox_enabled": False}}, {"model": {"native_memories": True}}):
            with self.subTest(override=override), self.assertRaisesRegex(ConfigError, "submission_compliance_requires:"):
                Config.from_dict(_merge(base_document(), override))
        # Off, neither is required (the defaults are sandbox off, native memories on).
        Config.from_dict(_merge(base_document(), {"features": {"sandbox_enabled": False},
                                                  "model": {"native_memories": True},
                                                  "robocoliseum": {"submission_compliance": False}}))

    def test_keepalive_hold_is_bounded_by_the_hosted_answer_budget(self):
        from auriga.core.submission_compliance import HOSTED_ANSWER_BUDGET_S
        self.assertEqual(HOSTED_ANSWER_BUDGET_S, 85.)
        Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 85}}))
        with self.assertRaisesRegex(ConfigError, "submission_compliance_keepalive_hold_s_above:85"):
            Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 110}}))
        Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 110,
                                                                   "submission_compliance": False}}))
        for name, profile in profiles().items():
            rc = _merge(base_document()["robocoliseum"], profile["robocoliseum"])
            self.assertLessEqual(rc["keepalive_hold_s"], HOSTED_ANSWER_BUDGET_S, name)

    def test_archived_launcher_notes_are_refused_on_resume(self):
        from auriga.core.submission_compliance import archived_notes_violations
        self.assertEqual(archived_notes_violations(None), [])
        self.assertEqual(archived_notes_violations({"text": "generic", "config": {
            "default_enabled": True, "custom_text": None, "custom_source": None}}), [])
        self.assertEqual(archived_notes_violations({"text": "x", "config": {
            "custom_text": "x", "custom_source": "operator"}}), ["run.task_notes", "run.task_notes_source"])

    def test_switch_is_off_by_default(self):
        self.assertFalse(Config().robocoliseum.submission_compliance)
        self.assertFalse(Config.load(CONFIGS / "robocoliseum.json", environ={}).robocoliseum.submission_compliance)


class ShippedConfigTests(unittest.TestCase):
    def test_season_configs_load_with_compliance_on(self):
        for name in ("robocoliseum-submission-s1.json", "robocoliseum-submission-s2.json"):
            with self.subTest(config=name):
                config = Config.load(CONFIGS / name, environ={})
                self.assertTrue(config.robocoliseum.submission_compliance)
                self.assertEqual(config.robocoliseum.stage_budget, "off")
                self.assertIsNone(config.robocoliseum.stage_step_limits)

    def test_every_profile_loads_over_the_season2_base(self):
        names = set(profiles())
        self.assertEqual(names, {"g2_omnipicker", "g1_omnipicker", "arx", "agilex", "g2_crsb_90d",
                                 "g2_crsb_90d_wbc", "g2_crsb_90d_wbc_chassis", "g2_crsb_wuji", "g2_crsb_wuji_libuipc",
                                 "g2_crsb_wuji_newton", "g2_crsb_wuji_mujoco"})
        for name in sorted(names):
            with self.subTest(profile=name):
                document = _merge(base_document(), {"robocoliseum": profiles()[name]["robocoliseum"]})
                config = Config.from_dict(document, base=CONFIGS)
                self.assertTrue(config.robocoliseum.submission_compliance)


class RunnerTests(unittest.TestCase):
    """The runner never opens the case's problems.json for a compliant template."""

    def test_compliant_template_never_reads_official_limits(self):
        import test_robocoliseum_evaluation as fixtures
        from auriga.apps.robocoliseum.runner import policy_command
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = fixtures.make_case(root)
            case["condition"] = "auriga"
            run = root / "run"
            run.mkdir()
            control = root / "control.json"
            control.write_text('{"version":1}')
            sdk = root / "sdk"
            sdk.mkdir()
            (sdk / "g2_solver.yaml").write_text("solver: original\n")
            (sdk / "G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
            case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (control, sdk / "g2_solver.yaml", sdk / "G2_NO_GRIPPER.urdf")}
            case["policy"]["command"] = [sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}"]

            def launch(robocoliseum):
                template = root / "auriga-config.json"
                template.write_text(json.dumps({
                    "features": {"sandbox_enabled": True}, "model": {"native_memories": False},
                    "robocoliseum": dict(control_binding=str(control), ik_sdk=str(sdk), submission_compliance=True,
                                         **robocoliseum)}))
                case["policy"].update(config=str(template), config_snapshot=json.loads(template.read_text()),
                                      config_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
                return policy_command(case, run, {})

            reader = "auriga.apps.robocoliseum.stage_limits.read_official_step_limits"
            with mock.patch(reader, side_effect=AssertionError("problems.json read")) as read:
                launch({})
                written = json.loads((run / "policy-config.json").read_text())["robocoliseum"]
                self.assertTrue(written["submission_compliance"])
                self.assertEqual((written["stage_budget"], written["stage_step_limits"]), ("off", None))
                (run / "policy-config.json").unlink()
                with self.assertRaisesRegex(ConfigError, "submission_compliance_forbids:stage_budget"):
                    launch({"stage_budget": "official_step_limits"})
                read.assert_not_called()
            self.assertFalse((run / "policy-config.json").exists())


class TextVariantTests(unittest.TestCase):
    def test_variants_drop_only_the_checker_facts(self):
        from auriga.robot.backends.robocoliseum import check_wait, dispatch_budget, s2_guidance
        default = dispatch_budget.instructions(None, 110., "v2")
        compliant = dispatch_budget.instructions(None, 110., "v2", compliant=True)
        self.assertEqual(default.replace(dispatch_budget._SCORE_SENTENCE, ""), compliant)
        with self.assertRaisesRegex(ValueError, "submission_compliance_forbids_stage_step_limits"):
            dispatch_budget.instructions("[450]", compliant=True)
        for version in ("v1", "v2", "v3"):
            text = s2_guidance.instructions(version, compliant=True)
            self.assertNotIn("consecutive checks", text)
            self.assertNotIn("only checks the lift", text)
            self.assertIn("(1) Choose the wrist orientation", text)
        self.assertEqual(dispatch_budget.physics_note(), dispatch_budget.PHYSICS_NOTE)
        self.assertEqual(dispatch_budget.physics_note(compliant=True),
                         dispatch_budget.PHYSICS_NOTE.replace(" and task checks", ""))
        self.assertNotIn("task check", dispatch_budget.physics_note(compliant=True))
        self.assertNotIn("checker", check_wait.WAIT_DESCRIPTION_COMPLIANT)
        self.assertEqual(check_wait.WAIT_DESCRIPTION.replace(
            "The native task checker runs every 30 control rows; ", "").replace(" or trigger a check", "").replace(
            " or a later check", ""), check_wait.WAIT_DESCRIPTION_COMPLIANT)


def _family_profile(task):
    for prefix, name in (("g1_crsemb_", "g1_omnipicker"), ("g1op_crsemb_", "g1_omnipicker"),
                         ("arxone_crsemb_", "arx"), ("agilex_crsemb_", "agilex"),
                         ("g2crsb90d_finemanip_", "g2_crsb_90d"), ("g2crsb90dwbc_wbc_", "g2_crsb_90d_wbc_chassis"),
                         ("g2crsb90d_wbc_", "g2_crsb_90d_wbc_chassis")):
        if task.startswith(prefix):
            return name
    if task.startswith("g2crsbwuji_dexmanip_"):
        skill = task[len("g2crsbwuji_dexmanip_"):]
        return {"fold_cloth": "g2_crsb_wuji_libuipc", "cloth_hanger": "g2_crsb_wuji_libuipc",
                "drawstring_bag": "g2_crsb_wuji_libuipc", "wok_flip": "g2_crsb_wuji_newton",
                "rubik_cube_solve": "g2_crsb_wuji_mujoco"}.get(skill, "g2_crsb_wuji")
    return "g2_omnipicker"


def _robot_fixture(profile):
    """(request payload, stub kinematics, backend.robot_model_id) of a profile, from the robot tests' fixtures."""
    from test_robocoliseum_backend import Kinematics
    from test_robocoliseum_protocol import request
    if profile == "g2_omnipicker":
        return request(), Kinematics(), "G2_omnipicker"
    if profile in ("g2_crsb_90d", "g2_crsb_90d_wbc_chassis"):
        from test_robocoliseum_wbc import request_wbc
        return request_wbc(), Kinematics(), "G2_omnipicker"
    from auriga.robot.backends.robocoliseum.embodiments import spec
    if profile == "g1_omnipicker":
        from test_robocoliseum_emb_g1 import G1Kinematics, g1_request
        found = spec(profile)
        return g1_request(), G1Kinematics(found), found.robot_id
    if profile in ("arx", "agilex"):
        from test_robocoliseum_emb_arxagx import Stub6Kinematics, request12
        found = spec(profile)
        return request12(profile), Stub6Kinematics(found), found.robot_id
    from test_robocoliseum_emb_wuji import wuji_request
    return wuji_request(), Kinematics(), spec("g2_crsb_wuji").robot_id


def render_profile(task, profile, *, memory_records=False, document=None, features=None, rc=None, backend=None):
    """Prompt, developer instructions, tool definitions and the full robot_capabilities read of a benchmark session
    start (the Workbench start path of scripts/s2_identity_render.py) under the shipped Season II base (its features
    and model sections) plus ``profile``, with that robot's payload. ``memory_records`` puts a file into the
    per-episode grasp memory directory first. ``document`` replaces the Season II base (Season I configuration).
    ``features``, ``rc`` and ``backend`` are merged over the rendered sections (file-access modes)."""
    import asyncio
    import re
    from auriga.apps.gateway.workbench import Workbench
    from auriga.robot.backends.robocoliseum import RobotBackend
    from auriga.robot.backends.robocoliseum.protocol import Bridge

    class Reached(Exception):
        pass
    payload, kinematics, robot_model_id = _robot_fixture(profile)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        memory = root / "memory"
        if memory_records:
            memory.mkdir()
            (memory / "events.sqlite").write_bytes(b"earlier episode")
        overrides = profile_overrides(profile, document)
        document = document if document is not None else base_document()
        config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": robot_model_id,
                                               **(backend or {})},
            "run": {"task": task, "benchmark": True, "run_dir": str(root / "run")},
            "features": dict(document["features"], grasp_memory_dir=str(memory), **(features or {})),
            "model": document["model"], "robocoliseum": dict(overrides, **(rc or {}))})
        payload["params"]["prompt"] = "Complete the task."
        payload["params"]["segments"] = ["Pick up the object.", "Place it at the target."]  # public step texts
        bridge = Bridge()
        bridge.connect()
        backend = RobotBackend(config=config, run_dir=root / "robot", bridge=bridge, kinematics=kinematics)
        bridge.receive(payload)  # after the backend set the profile's ee_type and gripper wire
        try:
            workbench = Workbench(root / "run", robot=backend, config=config)
        except BaseException:
            backend.close()
            raise
        captured = {}

        def session_start(tools, instructions, *rest):
            captured.update(tools=tools, instructions=instructions)
            raise Reached()
        workbench.session.start = session_start
        try:
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
            record = [item for item in workbench.store.records("configuration") if "prompt" in item][0]
            capabilities = workbench.harness.actor_output.present(workbench.harness.invoke(
                "robot_capabilities", {"detail": "full"}, {"tool_call_id": "compliance-full"}, role="actor"))
            capabilities = "\n".join(item.get("text", "") for item in capabilities["contentItems"])
            raw_capabilities = deepcopy(workbench.harness.capabilities)
        finally:
            workbench.store.close()
            backend.close()
        scrub = lambda text: re.sub(re.escape(str(root)), "<root>", text)  # noqa: E731
        return dict(prompt=scrub(record["prompt"]), instructions=scrub(captured["instructions"]),
                    tools=json.loads(scrub(json.dumps(captured["tools"], sort_keys=True, default=repr))),
                    capabilities=scrub(capabilities), raw_capabilities=raw_capabilities,
                    file_access=workbench.submission_file_access)


# Native Wuji runtimes need a native robot tree (newton: local FK) or a native socket; their only profile-specific
# model text is the robot note, checked directly. Their tasks render under the Isaac Wuji profile.
NATIVE_WUJI = ("g2_crsb_wuji_libuipc", "g2_crsb_wuji_newton", "g2_crsb_wuji_mujoco")


class RenderTests(unittest.TestCase):
    """Every Season II task name of the identity gate renders without a forbidden substring under the shipped
    base configuration (G2 OmniPicker) and under the profile of its own robot."""

    @classmethod
    def setUpClass(cls):
        cls.forbidden = forbidden_substrings()
        cls.renders = {}
        for task in RENDER.TASKS:
            family = _family_profile(task)
            for profile in sorted({"g2_omnipicker", "g2_crsb_wuji" if family in NATIVE_WUJI else family}):
                cls.renders[(task, profile)] = render_profile(task, profile)

    def test_every_season2_task_name_of_the_gate(self):
        # 66 spellings: the 50 Season II tasks under their gate and Genie 3.6 preset names, the sending_food alias
        # and one Season I control.
        self.assertEqual(len(set(RENDER.TASKS)), 66)
        for prefix in ("g2op_crsemb_", "g1_crsemb_", "arxone_crsemb_", "agilex_crsemb_", "g2crsb90d_finemanip_",
                       "g2crsb90d_wbc_", "g2crsbwuji_dexmanip_"):
            self.assertTrue(any(task.startswith(prefix) for task in RENDER.TASKS), prefix)

    def test_no_forbidden_text_in_any_render(self):
        self.assertGreater(len(self.forbidden), 100)
        for (task, profile), render in sorted(self.renders.items()):
            payload = "\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                 json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)])
            payload = " ".join(payload.split())
            for text in self.forbidden:
                with self.subTest(task=task, profile=profile, text=text[:40]):
                    self.assertNotIn(text, payload)

    def test_forbidden_list_catches_the_non_compliant_final_configs(self):
        # Negative control: the local final configurations (identity-gate F arms) render many forbidden texts.
        for task, rc in (("g2op_crsemb_write_uppercase_letter_with_pen", dict(RENDER.F_CRSEMB, ink_overlap_note=True)),
                         ("g2crsb90d_finemanip_insert_coin_into_money_box", RENDER.F_FINEMANIP)):
            render = RENDER.render(task, dict(rc, stage_step_limits="[450,750]"))
            payload = " ".join("\n".join([render["prompt"], render["instructions"],
                                          json.dumps(render["tools"], sort_keys=True)]).split())
            hits = [text for text in self.forbidden if text in payload]
            self.assertGreater(len(hits), 20, task)
            for text in ("StepOut", "Official evaluator semantics", "The native task checker runs every 30",
                         "task_check_interval_native_steps", "The official score gives"):
                self.assertTrue(any(text in hit for hit in hits), (task, text))

    def test_no_step_limit_or_stage_clock_in_budget_line_or_tools(self):
        for (task, profile), render in self.renders.items():
            budget = render["prompt"].split("Current native execution budget: ", 1)[1].split("\n", 1)[0]
            self.assertNotIn("stage_budget", budget)
            self.assertIn('"native_steps_limit":null', budget)
            names = {tool.get("name") for tool in render["tools"] if isinstance(tool, dict)}
            self.assertNotIn("stage_mark", names, (task, profile))

    def test_native_wuji_robot_notes(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import note
        for profile in NATIVE_WUJI:
            document = _merge(base_document(), {"robocoliseum": profiles()[profile]["robocoliseum"]})
            text = " ".join(note(Config.from_dict(document, base=CONFIGS).robocoliseum).split())
            self.assertIn("native", text)
            for forbidden in self.forbidden:
                with self.subTest(profile=profile, text=forbidden[:40]):
                    self.assertNotIn(forbidden, text)

    def test_renders_use_the_shipped_features(self):
        render = self.renders[("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker")]
        # features.sandbox_enabled: the instructions name no host path to the source snapshot.
        self.assertNotIn("actor-source", render["instructions"])
        self.assertIn("robot_capabilities", render["capabilities"] + json.dumps(render["tools"]))
        for (task, profile), render in self.renders.items():
            with self.subTest(task=task, profile=profile):
                self.assertNotIn("task_check_interval_native_steps", render["raw_capabilities"])
                self.assertIsNone(render["raw_capabilities"]["requires_pause_physics_during_inference"])
                self.assertNotIn("task_check", render["capabilities"])

    def test_auxiliary_prompts(self):
        # The two auxiliary model calls: features.self_briefing (on in the shipped features) sends its fixed texts
        # plus the task text and rules already in the rendered prompt; the evidence agent (visual review, off in the
        # shipped features) its base instructions.
        from auriga.cortex.context import self_briefing
        from auriga.cortex.session import codex_evidence_agent
        self.assertIsNone(Config.from_dict(base_document()).features.visual_review_model)
        text = " ".join(" ".join([self_briefing.BASE_INSTRUCTIONS, self_briefing.DEVELOPER_INSTRUCTIONS,
                                  self_briefing.PROMPT, self_briefing.SECTION_HEADING,
                                  codex_evidence_agent.BASE_INSTRUCTIONS]).split())
        for forbidden in self.forbidden:
            self.assertNotIn(forbidden, text)

    def test_season1_configuration_renders(self):
        for task in ("g2op_manip_sorting_packages", "hold_pot", "pour_workpiece"):
            render = render_profile(task, "g2_omnipicker", document=season1_document())
            payload = " ".join("\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                           json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)]).split())
            for forbidden in self.forbidden:
                with self.subTest(task=task, text=forbidden[:40]):
                    self.assertNotIn(forbidden, payload)
            names = {tool.get("name") for tool in render["tools"] if isinstance(tool, dict)}
            self.assertIn("robot_wait", names, task)

    def test_fresh_grasp_memory_is_required(self):
        with self.assertRaisesRegex(ValueError, "submission_compliance_requires_fresh_grasp_memory"):
            render_profile("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker", memory_records=True)

    def test_allowed_texts_are_still_rendered(self):
        render = self.renders[("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker")]
        self.assertIn("Dispatch budget (chunk dispatch is on)", render["instructions"])
        self.assertIn("Manipulation preferences (Season II", render["instructions"])
        self.assertIn("Physics while you think", render["instructions"])
        self.assertIn("Step descriptions sent by the simulator", render["prompt"])
        wbc = self.renders[("g2crsb90d_wbc_open_the_door", "g2_crsb_90d_wbc_chassis")]
        self.assertIn("Mobile base (robot_base_move)", wbc["instructions"])


# Iteration 2 switches (default off), each on alone over the shipped base: the configuration loads under compliance,
# and the rendered start payload holds no forbidden text (F3 changes no start-payload byte: its nudge is checked on
# its own below). F1's route failover changes no model-visible byte.
ITER2_SWITCHES = {
    "f2_guidance_v4": dict(rc=dict(s2_manipulation_guidance_version="v4")),
    "f3_persist": dict(features=dict(persist_until_terminal="v1")),
    "f4_step_economy": dict(rc=dict(step_economy="v1")),
    "dex_first_segment_only": dict(rc=dict(first_segment_only=True)),
    "dex_mujoco_timeout": dict(rc=dict(timeout_s_per_row=2.5)),
    "dex_handling_guidance": dict(rc=dict(s2_handling_guidance="v1")),
    "dex_handling_guidance_v2": dict(rc=dict(s2_handling_guidance="v2")),
    "dex_cloth_guidance": dict(rc=dict(s2_cloth_guidance="v1")),
}
# Wuji-only switches (the profile check refuses them on other robots): rendered on the Wuji tasks only.
WUJI_SWITCHES = {"dex_pinch": dict(rc=dict(hand_synergy_preset="pinch"))}
WUJI_TASKS = (("g2crsbwuji_dexmanip_take_the_book", "g2_crsb_wuji"),
              ("g2crsbwuji_dexmanip_stack_bowls", "g2_crsb_wuji"),
              ("g2crsbwuji_dexmanip_fold_cloth", "g2_crsb_wuji"))
ITER2_TASKS = (("g2op_crsemb_write_uppercase_letter_with_pen", "g2_omnipicker"),
               ("arxone_crsemb_keyboard_keycap_swap", "arx"),
               ("g1_crsemb_open_short_trash_can_and_throw_garbage", "g1_omnipicker"),
               ("g2crsb90d_finemanip_install_bearing_shaft_seat5mm", "g2_crsb_90d"),
               ("g2crsb90d_wbc_open_the_roller_shutter", "g2_crsb_90d_wbc_chassis"),
               ("g2crsbwuji_dexmanip_take_the_scissors", "g2_crsb_wuji"))


class Iter2SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forbidden = forbidden_substrings()

    def test_each_switch_loads_under_compliance(self):
        for name, switch in ITER2_SWITCHES.items():
            document = _merge(base_document(), {"robocoliseum": switch.get("rc", {}),
                                                "features": switch.get("features", {})})
            with self.subTest(switch=name):
                config = Config.from_dict(document, base=CONFIGS)
                self.assertTrue(config.robocoliseum.submission_compliance)
        document = _merge(base_document(), {"model": {"route_failover": {
            "routes": ["micu:MICU_API_BASE_URL:MICU_GPT_API_KEY"], "primary": "muze"}}})
        self.assertEqual(Config.from_dict(document, base=CONFIGS).model.route_failover.parsed()[0]["name"], "micu")

    def test_each_switch_renders_no_forbidden_text(self):
        for name, switch in ITER2_SWITCHES.items():
            for task, profile in ITER2_TASKS:
                render = render_profile(task, profile, rc=switch.get("rc"), features=switch.get("features"))
                payload = " ".join("\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                               json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)]).split())
                for text in self.forbidden:
                    with self.subTest(switch=name, task=task, text=text[:40]):
                        self.assertNotIn(text, payload)

    def test_wuji_switches_load_and_render_no_forbidden_text(self):
        for name, switch in WUJI_SWITCHES.items():
            for task, profile in WUJI_TASKS:
                with self.subTest(switch=name, task=task):
                    render = render_profile(task, profile, rc=switch["rc"])
                    payload = " ".join("\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                                   json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)]).split())
                    self.assertIn("[0.01, +0.085, 0.145]", payload)
                    self.assertNotIn("For a power grasp", payload)
                    for text in self.forbidden:
                        self.assertNotIn(text, payload)
        from auriga.robot.backends.robocoliseum.embodiments.wuji import note
        for profile in NATIVE_WUJI:
            document = _merge(base_document(), {"robocoliseum": dict(profiles()[profile]["robocoliseum"],
                                                                     hand_synergy_preset="pinch")})
            text = " ".join(note(Config.from_dict(document, base=CONFIGS).robocoliseum).split())
            self.assertIn("pinch point", text)
            for forbidden in self.forbidden:
                with self.subTest(profile=profile, text=forbidden[:40]):
                    self.assertNotIn(forbidden, text)

    def test_persist_nudge_holds_no_forbidden_text(self):
        # F3's nudge is not in the start payload (the render test above cannot see it): it is appended to a
        # continuation prompt (apps/evaluation/episode.wait_benchmark), so the continuation it produces is checked here.
        from auriga.apps.evaluation.episode import G2_CONTINUATION
        from auriga.cortex.supervision.actor_stall import PERSIST_NUDGE
        continuation = G2_CONTINUATION + "\n" + PERSIST_NUDGE
        self.assertTrue(self.forbidden)
        for text in self.forbidden:
            with self.subTest(text=text[:40]):
                self.assertNotIn(text, PERSIST_NUDGE)
                self.assertNotIn(text, continuation)

    def test_switch_texts_are_rendered(self):
        from auriga.robot.backends.robocoliseum import s2_guidance, step_economy
        render = render_profile(*ITER2_TASKS[0], rc=dict(s2_manipulation_guidance_version="v4", step_economy="v1"))
        self.assertIn(" ".join(s2_guidance.V4_ADDED.split()), " ".join(render["instructions"].split()))
        self.assertIn(step_economy.TEXT, render["instructions"])
        from auriga.robot.backends.robocoliseum import first_segment
        render = render_profile("g2crsbwuji_dexmanip_take_the_scissors", "g2_crsb_wuji", rc=dict(first_segment_only=True))
        self.assertIn(first_segment.TEXT, render["prompt"])
        self.assertLess(render["prompt"].index("Step descriptions sent by the simulator"),
                        render["prompt"].index(first_segment.TEXT))
        off = render_profile("g2crsbwuji_dexmanip_take_the_scissors", "g2_crsb_wuji")
        self.assertNotIn(first_segment.TEXT, off["prompt"])
        from auriga.robot.backends.robocoliseum import dex_guidance
        render = render_profile("g2crsbwuji_dexmanip_take_the_book", "g2_crsb_wuji",
                                rc=dict(s2_handling_guidance="v1", s2_cloth_guidance="v1"))
        self.assertIn(dex_guidance.HANDLING_V1, render["instructions"])
        self.assertIn(dex_guidance.CLOTH_V1, render["instructions"])
        self.assertNotIn("Handling preferences", off["instructions"])
        self.assertNotIn("Cloth preferences", off["instructions"])


if __name__ == "__main__":
    unittest.main()
