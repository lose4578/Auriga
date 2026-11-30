"""Preparation freezes 24 independent attempts without launching services."""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from auriga.apps.robocoliseum.prepare import build_cases, prepare
from auriga.apps.robocoliseum.protocol import CONDITIONS, PACKAGE, TASKS, read_native_case
from auriga.apps.library.experiment_comparisons import ExperimentGroups
from auriga.apps.library.experiments import Catalog


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        original = self.root / "native-original"
        for index, (track, task) in enumerate(TASKS):
            paths = {
                PACKAGE / f"config/{task}.yaml": f"benchmark:\n  task_name: eval_task_{index}\n  sub_task_name: native_task_{index}\n",
                PACKAGE / f"benchmark/config/llm_task/native_task_{index}/0/instructions.json": json.dumps({"instructions": [{"id": 19, "instruction": f"original {index}"}]}),
                PACKAGE / f"benchmark/config/eval_tasks/eval_task_{index}.json": json.dumps({"task": f"native_result_task_{index}"}),
            }
            for relative, text in paths.items():
                path = original / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        self.protocol = {"version": 1, "native_revision": "frozen", "cases": [read_native_case(original, task, track) for track, task in TASKS]}
        template = self.root / "auriga.json"
        self.control = self.root / "control.json"
        self.control.write_text('{"version":1}')
        self.sdk = self.root / "sdk"
        self.sdk.mkdir()
        (self.sdk/"g2_solver.yaml").write_text("solver: original\n")
        (self.sdk/"G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
        template.write_text(json.dumps({"robocoliseum": {"control_binding": str(self.control), "ik_sdk": str(self.sdk)}}))
        self.external = self.root / "native-wrapper"
        self.external.write_text("frozen wrapper")
        self.bindings = []
        for condition in CONDITIONS:
            for _, task in TASKS:
                root = self.root / "worktrees" / (condition + task)
                native, harness = root / "genie", root / "auriga"
                shutil.copytree(original, native)
                harness.mkdir()
                policy = {"root": str(harness if condition == "auriga" else native), "python": sys.executable,
                          "port": 19000 + len(self.bindings), "endpoint_env": "API_BASE_URL", "api_key_env": "OPENAI_API_KEY"}
                if condition == "auriga":
                    policy.update(config=str(template), command=[sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}"])
                self.bindings.append({"condition": condition, "task": task, "cwd": str(harness),
                    "deployment_files": {str(self.external): hashlib.sha256(self.external.read_bytes()).hexdigest()},
                    "native": {"root": str(native), "python": sys.executable, "assets_root": str(self.root),
                               "pause_physics_during_inference": True}, "policy": policy})
        self.snapshot = patch("auriga.apps.robocoliseum.prepare.snapshot_source",
            side_effect=lambda root: ({"root": str(root), "revision": "frozen", "patch_sha256": "empty", "files": {}}, b""))
        self.snapshot.start()
        self.addCleanup(self.snapshot.stop)

    def test_manifest_registration_preserves_existing_groups_and_null_budgets(self):
        protocol_file, bindings_file = self.root / "protocol.json", self.root / "bindings.json"
        protocol_file.write_text(json.dumps(self.protocol))
        bindings_file.write_text(json.dumps(self.bindings))
        archive = self.root / "archive"
        registry = archive / "service/experiment-groups.json"
        registry.parent.mkdir(parents=True)
        registry.write_text(json.dumps({"version": 1, "groups": [{"manifest": "existing.json", "condition": "old"}]}))
        output = archive / "benchmark/new-attempt"
        with patch("auriga.apps.robocoliseum.prepare.bind_sources", return_value={}), patch("subprocess.Popen") as launch:
            receipt = prepare(protocol_file, bindings_file, output, registry)
            launch.assert_not_called()
        self.assertEqual(receipt["case_count"], 24)
        self.assertFalse(receipt["launched"])
        groups = json.loads(registry.read_text())["groups"]
        self.assertEqual(groups[0], {"manifest": "existing.json", "condition": "old"})
        self.assertEqual(len(groups), 4)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual((manifest["max_parallel"], manifest["max_cases_per_gpu"]), (4, 1))
        self.assertEqual(len({row["run_dir"] for row in manifest["cases"]}), 24)
        self.assertEqual({key: sum(row["experiment_condition"] == key for row in manifest["protocol_cases"])
                          for key in CONDITIONS}, {key: 8 for key in CONDITIONS})
        self.assertIsNone(manifest["conditions"]["auriga"]["episode_wall_limit_s"])
        self.assertIsNone(manifest["conditions"]["agent2act"]["model_response_limit"])
        self.assertEqual(manifest["conditions"]["pyrualean"]["episode_wall_limit_s"], 1800)
        case = json.loads(Path(manifest["cases"][0]["robocoliseum_case"]).read_text())
        self.assertIn("config_snapshot", case["policy"])
        self.assertEqual(case["native"]["idle_kit_during_inference"], 0)
        self.assertEqual(set(case["deployment_files"]), {str(self.external), str(self.control),
            str(self.sdk/"g2_solver.yaml"), str(self.sdk/"G2_NO_GRIPPER.urdf")})
        catalog = Catalog(archive)
        catalog.scan()
        view = ExperimentGroups(archive).snapshot(catalog)
        groups = [group for group in view["groups"] if group["manifest"] == "benchmark/new-attempt/manifest.json"]
        self.assertEqual({group["condition"]: group["protocol_case_count"] for group in groups},
                         {name: 8 for name in CONDITIONS})
        self.assertFalse(any(error.get("error") == "comparison_invalid_protocol" for error in view["errors"]))

    def test_duplicate_native_worktrees_and_missing_condition_rejected(self):
        bindings = deepcopy(self.bindings)
        bindings[1]["native"] = deepcopy(bindings[0]["native"])
        with self.assertRaisesRegex(ValueError, "independent_worktrees"):
            build_cases(self.protocol, bindings, self.root / "output")
        with self.assertRaisesRegex(ValueError, "three_conditions_times_eight"):
            build_cases(self.protocol, self.bindings[:-1], self.root / "output")

    def test_preparation_refuses_missing_control_file_and_existing_pin_drift(self):
        self.control.unlink()
        with self.assertRaisesRegex(ValueError, "control_file_missing"):
            build_cases(self.protocol, self.bindings, self.root / "output")
        self.control.write_text("changed")
        self.bindings[0]["deployment_files"][str(self.control)] = "0"*64
        with self.assertRaisesRegex(ValueError, "control_file_changed"):
            build_cases(self.protocol, self.bindings, self.root / "output")


if __name__ == "__main__":
    unittest.main()
