"""External mechanical control files must be pinned before any launch."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from auriga.apps.robocoliseum.native import main as native_main, validate_inference_scheduler_environment
from auriga.apps.robocoliseum.protocol import CONDITIONS, validate_case
from auriga.apps.robocoliseum.runner import run_case
from test_robocoliseum_evaluation import make_case


class ControlPinTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = make_case(self.root)
        self.case["condition"] = "auriga"
        self.case["budgets"] = deepcopy(CONDITIONS["auriga"])
        for section in (self.case["native"], self.case["policy"]):
            Path(section["root"]).mkdir()
            section["python"] = sys.executable
        self.case["native"]["assets_root"] = str(self.root)
        self.control = self.root / "control.json"
        self.control.write_text('{"version":1}')
        self.solver = self.root / "goal.yaml"
        self.solver.write_text("goal: explicit\n")
        self.urdf = self.root / "G2_NO_GRIPPER.urdf"
        self.urdf.write_text("<robot/>\n")
        self.template = self.root / "config.json"
        self.config = {"robocoliseum": {"control_binding": str(self.control), "ik_sdk": str(self.root),
                                      "ik_solver_config": str(self.solver)}}
        self.template.write_text(json.dumps(self.config))
        self.case["policy"].update(command=[sys.executable, "-m", "auriga.apps.gateway"], config=str(self.template),
            config_snapshot=deepcopy(self.config), config_sha256=hashlib.sha256(self.template.read_bytes()).hexdigest())
        self.case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in (self.control, self.solver, self.urdf)}

    def test_model_route_is_auriga_only_and_requires_environment_names(self):
        case = deepcopy(self.case)
        case["policy"]["model_route"] = "environment"
        self.assertEqual(validate_case(case, check_paths=False)["policy"]["model_route"], "environment")
        for change, error in ((lambda c: c["policy"].update(model_route="relay"), "model_route"),
                              (lambda c: c.update(condition="pyrualean", budgets=deepcopy(CONDITIONS["pyrualean"])), "model_route"),
                              (lambda c: c["policy"].update(api_key_env="lower-case"), "api_key_env")):
            bad = deepcopy(case); change(bad)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                validate_case(bad, check_paths=False)

    def test_missing_changed_or_unpinned_control_fails_before_popen(self):
        for kind in ("missing", "changed", "unpinned"):
            with self.subTest(kind=kind):
                case = deepcopy(self.case)
                original = self.control.read_bytes()
                if kind == "missing": self.control.unlink()
                if kind == "changed": self.control.write_text("new unapproved mechanical limits")
                if kind == "unpinned": case["deployment_files"].pop(str(self.control))
                case_file = self.root / "case.json"
                case_file.write_text(json.dumps(case))
                with patch("auriga.apps.robocoliseum.runner.subprocess.Popen") as launch:
                    with self.assertRaisesRegex(ValueError, "control_file"):
                        run_case(case_file, 4)
                    launch.assert_not_called()
                self.assertFalse(Path(case["run_dir"]).exists())
                self.control.write_bytes(original)

    def test_null_control_binding_fails_launch_validation(self):
        self.case["policy"]["config_snapshot"]["robocoliseum"]["control_binding"] = None
        with self.assertRaisesRegex(ValueError, "control_binding_required"):
            validate_case(self.case)

    def test_solver_configuration_and_urdf_are_also_pinned(self):
        for path in (self.solver, self.urdf):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_text("drift")
                with self.assertRaisesRegex(ValueError, "control_file_changed"):
                    validate_case(self.case)
                path.write_bytes(original)

    def test_archived_read_does_not_require_retired_external_files(self):
        self.control.unlink()
        self.solver.unlink()
        self.urdf.unlink()
        self.assertEqual(validate_case(self.case, check_paths=False)["case_id"], self.case["case_id"])
        with self.assertRaisesRegex(ValueError, "control_file_missing"):
            validate_case(self.case, check_paths=True)


class InferenceSchedulerDeploymentTests(unittest.TestCase):
    def test_paused_owner_records_explicit_zero_and_rejects_idle_gate(self):
        case = {"native": {"idle_kit_during_inference": 0}}
        self.assertEqual(validate_inference_scheduler_environment(case, {})["GENIESIM_IDLE_KIT_DURING_INFERENCE"], "0")
        self.assertEqual(validate_inference_scheduler_environment(case, {"GENIESIM_IDLE_KIT_DURING_INFERENCE": "0"})["idle_kit_during_inference"], 0)
        with self.assertRaisesRegex(ValueError, "incompatible_with_idle_kit"):
            validate_inference_scheduler_environment(case, {"GENIESIM_IDLE_KIT_DURING_INFERENCE": "1"})

    def test_incompatible_environment_fails_before_loading_native_application(self):
        with tempfile.TemporaryDirectory() as directory:
            case = {"native": {"root": directory, "idle_kit_during_inference": 0}, "run_dir": directory}
            with patch("auriga.apps.robocoliseum.native.load_case", return_value=case), \
                    patch.dict("os.environ", {"GENIESIM_IDLE_KIT_DURING_INFERENCE": "1"}), \
                    patch("auriga.apps.robocoliseum.native.runpy.run_path") as run:
                with self.assertRaisesRegex(ValueError, "incompatible_with_idle_kit"):
                    native_main(["--case", "unused.json", "--endpoint", "127.0.0.1:8999"])
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
