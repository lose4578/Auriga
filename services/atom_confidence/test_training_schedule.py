"""Regression checks for optimizer-step scheduling and validation checkpoints."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import train as training


class ScalarJudge(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.config = {}

    def forward(self, expert, sample):
        if not self.training:
            raise AssertionError("training did not restore train mode after validation")
        return self.weight


class TrainingScheduleTest(unittest.TestCase):
    def test_checkpoint_paths_stay_under_mounted_oss(self):
        with patch.object(Path, "is_mount", return_value=False), self.assertRaisesRegex(RuntimeError, "mounted"):
            training.checkpoint_run_dir(None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "MODELS" / "confidence"
            with patch.object(training, "oss_checkpoint_root", return_value=root):
                default = training.checkpoint_run_dir(None)
                self.assertEqual(default.parent, root)
                self.assertTrue(default.name.startswith("mc-"))
                for out in (Path("custom"), root / "custom"):
                    self.assertEqual(training.checkpoint_run_dir(out), root / "custom")
                for out in (root, root.parent / "other", Path("../other")):
                    with self.subTest(out=out), self.assertRaisesRegex(ValueError, "--out"):
                        training.checkpoint_run_dir(out)

    def test_cli_defaults_and_short_warmup(self):
        with patch.object(training, "train") as run:
            training.main(["--manifest", "data", "--expert-file", "expert"])
        options = run.call_args.kwargs
        self.assertIsNone(options["out"])
        self.assertEqual(options["judge_model"], "mc")
        self.assertEqual((options["batch_size"], options["epochs"], options["lr"]), (32, 5, 1e-3))
        self.assertAlmostEqual(training.learning_rate_at(1, 1, 1e-3), 2e-5)
        self.assertAlmostEqual(training.learning_rate_at(50, 50, 1e-3), 1e-3)
        self.assertAlmostEqual(training.learning_rate_at(100, 150, 1e-3), 5.25e-4)
        self.assertAlmostEqual(training.learning_rate_at(150, 150, 1e-3), 5e-5)

    def test_validation_snapshots_and_best_accuracy_overrides_bce(self):
        entry = training.Decision(Path("sample.pt"), "train", "task", "prompt", 0, True)
        val = [entry._replace(episode_id="val")]
        splits = dict(train=[entry] * 2001, val=val)
        expert = dict(policy_id="test", layer_ids=[1], refiner=False, file_sha256="fixture-digest")
        sample = dict(candidate=torch.ones(1, 1))
        lr_used = []
        optimizer_step = torch.optim.AdamW.step

        def track_step(optimizer):
            lr_used.append(optimizer.param_groups[0]["lr"])
            return optimizer_step(optimizer)

        # Epoch ends also validate. The best accuracy has worse BCE than later checks.
        steps = [1000, 1001, 2000, 2002, 3000, 3003, 4000, 4004, 5000, 5005]
        scores = iter(zip([.5, .6, .9, .9, .7, .6, .5, .4, .3, .2],
                          [.4, .3, .8, .1, .09, .08, .07, .06, .05, .01]))

        def validate(judge, expert, entries, reader):
            self.assertIs(entries, val)
            self.assertFalse(judge.training)
            accuracy, bce = next(scores)
            return dict(val_accuracy_at_0_5=accuracy, val_bce=bce)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            log = io.StringIO()
            with (patch.object(training, "oss_checkpoint_root", return_value=Path(tmp)),
                  patch.object(training, "load_expert", return_value=expert),
                  patch.object(training, "read_manifest", return_value=splits),
                  patch.object(training, "read_sample", new=lambda *args: sample),
                  patch.object(training, "build_judge", return_value=ScalarJudge()),
                  patch.object(training, "validate", new=validate),
                  patch.object(torch.optim.AdamW, "step", new=track_step),
                  redirect_stdout(log)):
                best_path = training.train(manifest=Path("manifest"), expert_file=Path("expert"), out=Path("run"),
                                           device="cpu", epochs=5, batch_size=2, lr=1e-3, rank=2, alpha=4, seed=0)

            history = [json.loads(line) for line in log.getvalue().splitlines()]
            self.assertEqual([row["global_step"] for row in history], steps)
            self.assertEqual(sum(row["train_decisions"] for row in history), 5 * 2001)
            self.assertEqual(len(lr_used), 5005)
            self.assertAlmostEqual(lr_used[0], 2e-5)
            self.assertEqual(lr_used.index(max(lr_used)), 49)
            self.assertAlmostEqual(lr_used[49], 1e-3)
            self.assertAlmostEqual(lr_used[-1], 5e-5)
            self.assertEqual({p.name for p in out.iterdir()}, {"latest.pt", "best.pt", "step_5000.pt"})
            for path, step, bce in ((best_path, 2000, 0.8), (out / "step_5000.pt", 5000, 0.05),
                                    (out / "latest.pt", 5005, 0.01)):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual((checkpoint["global_step"], checkpoint["metrics"]["val_bce"]), (step, bce))
                self.assertEqual(checkpoint["lr"], lr_used[step - 1])
                self.assertEqual(checkpoint["expert_sha256"], "fixture-digest")
                self.assertEqual(checkpoint["selection_metric"], "val_accuracy_at_0_5")
                self.assertEqual(checkpoint["selection_mode"], "max")

    def test_small_run_validates_all_five_epochs(self):
        from unittest.mock import Mock
        entries = [training.Decision(Path("sample.pt"), "ep", "task", "prompt", 0, label)
                   for label in (False, True)]
        logits = Mock(side_effect=[torch.tensor(0.), torch.tensor(-1.)])
        metrics = training.validate(logits, {}, entries, reader=lambda *args: {})
        self.assertEqual(metrics["val_accuracy_at_0_5"], 0.)
        self.assertEqual((metrics["val_false_positive"], metrics["val_false_negative"]), (1, 1))
        expert = dict(policy_id="test", layer_ids=[1], refiner=False, file_sha256="fixture")
        with (
            TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
            patch.object(training, "oss_checkpoint_root", return_value=Path(tmp)),
            patch.object(training, "load_expert", return_value=expert),
            patch.object(training, "read_manifest", return_value=dict(train=entries, val=entries)),
            patch.object(training, "read_sample", return_value=dict(candidate=torch.ones(1, 1))),
            patch.object(training, "build_judge", side_effect=lambda *a, **k: ScalarJudge()),
            patch.object(training, "validate", return_value=dict(val_accuracy_at_0_5=.5)) as validate,
        ):
            training.train(manifest=Path("m"), expert_file=Path("e"), out=Path("run"), device="cpu",
                           epochs=5, batch_size=32, lr=.001, rank=2, alpha=4, seed=0)
            self.assertEqual(validate.call_count, 5)
