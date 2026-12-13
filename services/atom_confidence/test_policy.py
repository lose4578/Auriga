"""Checkpoint changes must bind collector, replay and serving to one expert."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import policy, prepare, serve, train


class PolicyConfigTests(unittest.TestCase):
    def test_prepare_pins_100k_and_exports_the_loaded_model(self):
        native = Mock(relative_action_frame="body")
        native.policy_meta.return_value = dict(refiner_enabled=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "118_100000"
            weights.mkdir()
            (weights / "model.safetensors").write_bytes(b"100k-model-fixture")
            yaml = root / "serving.yml"
            yaml.write_text("collector config")
            out = root / "prepared"
            with patch.object(prepare, "load_atom_policy", return_value=native) as load, \
                    patch.object(prepare, "export_policy_expert", return_value=dict(format="fixture")) as export:
                prepare.main(["--checkpoint-path", str(weights), "--train-config-path", str(yaml),
                              "--out", str(out), "--device", "cpu"])
                load.assert_called_once_with(out / "atom.json", "cpu", expected_policy_id=policy.POLICY_ID)
                export.assert_called_once_with(native, policy_id=policy.POLICY_ID)
            config = json.loads((out / "atom.json").read_text())
            self.assertEqual(config["checkpoint_uri"], policy.CHECKPOINT_URI)
            self.assertEqual(config["policy"]["checkpoint_path"], str(weights.resolve()))
            self.assertEqual(config["checkpoint_sha256"], policy.file_sha256(weights / "model.safetensors"))
            self.assertIn("50k-continue100k/118_100000", policy.CHECKPOINT_PATH)
            self.assertTrue(policy.CHECKPOINT_PATH.startswith("/oss/jinjing/"))
            expert = torch.load(out / "frozen_expert.pt", weights_only=True)
            self.assertEqual(expert["checkpoint_sha256"], config["checkpoint_sha256"])
            with self.assertRaises(FileExistsError):
                prepare.main(["--checkpoint-path", str(weights), "--train-config-path", str(yaml), "--out", str(out)])

    def test_loader_resolves_paths_and_refuses_wrong_policy_or_weights_before_native_import(self):
        atom = ModuleType("wall_x.serving.robodojo.atom_policy")
        native_config = ModuleType("wall_x.serving.robodojo.policy")
        native = Mock()
        atom.AtomMemoryRoboDojoPolicy = Mock(return_value=native)
        atom.AtomMemoryConfig = Mock()
        native_config.RoboDojoPolicyConfig = Mock(side_effect=lambda **kw: kw)
        native_config.build_infer_config = Mock(return_value=SimpleNamespace(data_config=SimpleNamespace(
            epilogue_processor_type="atom_memory", epilogue_params={})))
        modules = {atom.__name__: atom, native_config.__name__: native_config}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors").write_bytes(b"100k-fixture")
            config = dict(policy_id=policy.POLICY_ID, checkpoint_sha256=policy.file_sha256(root / "model.safetensors"),
                          policy=dict(checkpoint_path=".", train_config_path="serving.yml", replan_steps=16))
            path = root / "atom.json"
            path.write_text(json.dumps(config))
            with patch.dict(sys.modules, modules):
                self.assertIs(policy.load_atom_policy(path, "cpu", expected_policy_id=policy.POLICY_ID), native)
            options = native_config.RoboDojoPolicyConfig.call_args.kwargs
            self.assertEqual(options["checkpoint_path"], str(root.resolve()))
            self.assertEqual(options["train_config_path"], str((root / "serving.yml").resolve()))
            atom.AtomMemoryRoboDojoPolicy.reset_mock()
            with self.assertRaisesRegex(ValueError, "policy_id"):
                policy.load_atom_policy(path, "cpu", expected_policy_id="70k-old-policy")
            (root / "model.safetensors").write_bytes(b"different-checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                policy.load_atom_policy(path, "cpu", expected_policy_id=policy.POLICY_ID)
            atom.AtomMemoryRoboDojoPolicy.assert_not_called()

    def test_beijing_storage_and_no_shanghai_fallback(self):
        with patch.object(Path, "is_mount", return_value=True), patch.object(Path, "is_dir", return_value=True):
            self.assertEqual(train.oss_checkpoint_root(), Path("/oss/myx/MODELS/confidence"))
        with patch.object(Path, "is_mount", return_value=False), self.assertRaisesRegex(RuntimeError, "Beijing"):
            train.oss_checkpoint_root()

    def test_training_refuses_old_export_before_reading_old_manifest(self):
        from .test_mc import MCJudgeTests
        fixture = MCJudgeTests()
        fixture.setUp()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(fixture.expert, root / "old-expert.pt")
            (root / "atom.json").write_text(json.dumps(dict(policy_id=policy.POLICY_ID)))
            with patch.object(train, "oss_checkpoint_root", return_value=root), \
                    patch.object(train, "read_manifest") as read, self.assertRaisesRegex(ValueError, "active Atom"):
                train.train(manifest=root / "old-data.jsonl", expert_file=root / "old-expert.pt", out="run",
                            atom_config=root / "atom.json", device="cpu", epochs=5, batch_size=32,
                            lr=.001, rank=16, alpha=32, seed=0)
            read.assert_not_called()

    def test_online_entry_checks_export_before_loading_atom_and_uses_shared_config(self):
        from unittest.mock import AsyncMock
        native_serve = ModuleType("wall_x.serving.robodojo.serve")
        server = SimpleNamespace(serve_forever=AsyncMock())
        native_serve.PolicyServer = Mock(return_value=server)
        native_serve.PolicyServerConfig = Mock(side_effect=lambda **kw: kw)
        expert = dict(policy_id=policy.POLICY_ID, file_sha256="100k-export")
        native = Mock()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "atom.json"
            config.write_text(json.dumps(dict(policy_id=policy.POLICY_ID)))
            judge = root / "best.pt"
            args = ["--atom-config", str(config), "--expert-file", str(root / "expert.pt"),
                    "--judge-file", str(judge), "--device", "cpu"]
            with (patch.object(serve, "load_expert", return_value=expert) as load_export,
                  patch.object(serve, "load_judge") as load_judge,
                  patch.object(serve.AtomKVForward, "from_config", return_value=SimpleNamespace(policy=native)) as load_atom,
                  patch.dict(sys.modules, {native_serve.__name__: native_serve})):
                torch.save(dict(expert_sha256="70k-export"), judge)
                with self.assertRaisesRegex(ValueError, "different exports"):
                    serve.main(args)
                load_atom.assert_not_called()
                load_judge.assert_not_called()
                torch.save(dict(expert_sha256="100k-export"), judge)
                serve.main(args)
                load_export.assert_called_with(root / "expert.pt", "cpu", expected_policy_id=policy.POLICY_ID)
                load_atom.assert_called_once_with(config, expert, "cpu")
                load_judge.assert_called_once_with(judge, expert, "cpu", judge_model=None)
                self.assertIs(native_serve.PolicyServer.call_args.args[0].policy, native)
                server.serve_forever.assert_awaited_once()

    def test_gateway_preset_uses_l2_only_and_does_not_reuse_old_thresholds(self):
        from auriga.core.config import Config
        path = Path(__file__).resolve().parents[2] / "configs/atom-100k-judge.json"
        config = Config.load(path, environ={})
        self.assertEqual(config.wall_oss.atom_mc_prompt, "l2_only")
        self.assertEqual(config.wall_oss.atom_mc_min_probability, 0.)
        self.assertFalse(config.wall_oss.atom_mc_task_thresholds)

    def test_online_service_refuses_unscored_and_wrong_protocol_requests(self):
        native = Mock()
        service = serve.JudgedAtomPolicy(native, Mock(), {})
        request = dict(atom_l2_mc_v1=dict(remaining_steps=16))
        service.update_obs(request)
        with patch.object(serve, "infer_with_judge", return_value=dict(q_l2=.7)) as score:
            self.assertEqual(service.get_action(), dict(q_l2=.7))
            self.assertIs(score.call_args.args[1], request)
        service.update_obs(request)
        for bad in ({}, dict(atom_l2_mc_v1=dict(prompt="as_sent", remaining_steps=16))):
            with self.assertRaises(ValueError):
                service.update_obs(bad)
            with self.assertRaisesRegex(ValueError, "missing current"):
                service.get_action()
        native.get_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
