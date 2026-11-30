"""The official sequential trial protocol of RoboCasa365 (robocasa.trial_protocol=official_sequential) on the CPU.

Covered: the condition files and the configuration's refusal rules; the worker command line and environment the host
builds (and the independent protocol's unchanged); the worker's refusals before anything is built (settings, reseed,
hash seed, stack, predecessor snapshot); the snapshot's round trip with real numpy and Python random states; the
official kitchen's construction on fake gymnasium/robosuite modules (the one construction override, numpy seeded right
before gym.make, reset #0 then the trial's reset, the restore between them) and a chain of trials reproducing the
official loop's sequence on a fake kitchen whose steps consume env.rng; the hold steps after the actor stopped (to the
horizon, a success while holding, nothing to do after a terminal), the snapshot written at the terminal and the
best-effort ones; the Harness's observer end of a trial (the verdict only after the hold steps, model admission closed
before the first one, no action records); the Workbench (nothing model-visible changes, the manifest records the
trial); the gateway's order (the trial ends before the evaluation); scoring and the relaunch rule after hold steps.
No simulator, model or GPU.
"""
import asyncio
from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocasa import backend as backend_module, environment, termination, trial, worker
from auriga.robot.backends.robocasa.environment import RENDER_GUARD
from auriga.robot.backends.robocasa.stages import StageRunner
from robocasa_fixture import V1_INPUTS, FixtureExecutor, InProcessRobot, TrialFixtureKitchen, fixture_adapter, robot_snapshot
from test_config import ROBOCASA_BACKEND, robocasa_file
from test_robocasa_worker import arguments

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 10
OFFICIAL_SWITCHES = dict(success_check="every_step", horizon="official", cameras="official_v1",
                         state_record="observation_v1", episode_identity="instruction_only", object_table=True)
# A stack on which the restored state is the official loop's (what trial.check_official_stack accepts).
OFFICIAL_STACK = {"python": "3.10.12", "numpy": "2.2.5", "mujoco": "3.3.1", "robosuite": "1.5.2", "robocasa": "1.0.1",
                  "gymnasium": "1.2.0", "robocasa_version_source": "module",
                  "robocasa_distributions": {"vendor-kitchens": "1.0.1"}, "robocasa_package_sha256": "p" * 64,
                  "counter_py_sha256": "c" * 64, "counter_geom_order": "insertion",
                  "pythonhashseed": "0", "omp_num_threads": "1", "mkl_num_threads": "1", "openblas_num_threads": "1",
                  "assets_root": "/assets", "assets_listing_sha256": "a" * 64, "worker_source_sha256": "w" * 64,
                  "robocasa_sources": dict(trial.OFFICIAL_SOURCES)}
TRIAL_ENVIRON = {"PYTHONHASHSEED": "0"}


def flatten(document, prefix=""):
    flat = {}
    for key, value in document.items():
        flat.update(flatten(value, prefix + key + ".") if isinstance(value, dict) else {prefix + key: value})
    return flat


def official_args(directory, trial_index=0, snapshot=None, sha256=None, **switches):
    values = dict(OFFICIAL_SWITCHES, trial_protocol="official_sequential", trial_index=trial_index,
                  trial_snapshot_in=None if snapshot is None else str(snapshot), trial_snapshot_in_sha256=sha256)
    values.update(switches)
    return arguments(directory, **values)


def program(steps):
    return dict(type="BackendPrimitiveAction", primitive="robot_stages",
                args=dict(stages=[{"kind": "wait", "steps": steps}]), timeout_s=60)


def bootstrap(args, kitchen, environ=TRIAL_ENVIRON):
    """RoboCasaAdapter.__init__ on a fixture kitchen in its order: settings, the trial's preparation (reseed and hash
    seed refusals, stack, predecessor snapshot), the restore between construction and reset, then attach."""
    adapter = worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)
    adapter._configure(args)
    adapter.render_guard = RENDER_GUARD
    snapshot = adapter._prepare_trial(environ, hash_randomization=0)
    if snapshot is not None:
        kitchen.restore(snapshot["states"], adapter.trial_snapshot_in_sha256)
    executor = FixtureExecutor(kitchen)
    adapter._attach(kitchen, executor, StageRunner(executor))
    return adapter


class TrialCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for patch in (mock.patch("auriga.robot.backends.robocasa.motion.robot_snapshot", robot_snapshot),
                      mock.patch.object(termination, "pinned_horizons", lambda: {"OpenDrawer": HORIZON}),
                      mock.patch.object(worker.RoboCasaAdapter, "horizon_registry", staticmethod(lambda task: HORIZON)),
                      mock.patch.object(trial, "stack_identity", lambda environ=None, assets_root=None: dict(OFFICIAL_STACK))):
            patch.start()
            self.addCleanup(patch.stop)

    def kitchen(self, **client):
        return TrialFixtureKitchen(dict(V1_INPUTS, size=16), **client)

    def adapter(self, directory="worker", kitchen=None, trial_index=0, **options):
        return bootstrap(official_args(self.root / directory, trial_index=trial_index, **options),
                         kitchen or self.kitchen())


class ConditionFileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_official_condition_is_the_development_condition_with_the_protocol_settings(self):
        from auriga.core.config import robocasa_compliance_violations
        official, dev = robocasa_file("robocasa-official.json", self.root), robocasa_file("robocasa-dev.json", self.root)
        left, right = flatten(official.to_dict()), flatten(dev.to_dict())
        self.assertEqual({key for key in left.keys() | right.keys() if left.get(key) != right.get(key)},
                         {"robocasa.split", "robocasa.trial_protocol"})
        self.assertEqual((official.robocasa.split, official.robocasa.horizon, official.robocasa.trial_protocol),
                         ("pretrain", "official", "official_sequential"))
        self.assertEqual(robocasa_compliance_violations(official), [])
        self.assertEqual(Config.from_dict(official.to_dict()), official)
        # The seed is a case value (run.seed of the official group's cases), never a condition file's.
        self.assertEqual(json.loads((ROOT / "configs/robocasa-official.json").read_text())["run"], {})

    def test_sequential_development_condition_differs_from_the_official_one_in_the_split(self):
        official = robocasa_file("robocasa-official.json", self.root)
        development = robocasa_file("robocasa-sequential-dev.json", self.root)
        left, right = flatten(development.to_dict()), flatten(official.to_dict())
        self.assertEqual({key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}, {"robocasa.split"})
        self.assertEqual(development.robocasa.split, "target")
        # And from the development condition in the trial protocol alone.
        left, right = flatten(development.to_dict()), flatten(robocasa_file("robocasa-dev.json", self.root).to_dict())
        self.assertEqual({key for key in left.keys() | right.keys() if left.get(key) != right.get(key)},
                         {"robocasa.trial_protocol"})

    def test_the_independent_protocol_is_the_default_of_every_earlier_condition(self):
        self.assertEqual(Config.from_dict({"backend": ROBOCASA_BACKEND}).robocasa.trial_protocol, "independent")
        self.assertNotIn("robocasa", Config.from_dict({"backend": ROBOCASA_BACKEND}).to_dict())
        for name in ("robocasa-v1-parity.json", "robocasa.json", "robocasa-rules.json"):
            with self.subTest(condition=name):
                self.assertEqual(robocasa_file(name, self.root).robocasa.trial_protocol, "independent")
        with self.assertRaisesRegex(ConfigError, "invalid_config_choice:RoboCasaConfig.trial_protocol"):
            Config.from_dict({"backend": ROBOCASA_BACKEND, "robocasa": {"trial_protocol": "chained"}})

    def test_official_sequential_requires_the_profile_the_per_step_check_and_the_official_horizon(self):
        rules = robocasa_file("robocasa-rules.json", self.root)
        with self.assertRaisesRegex(ConfigError, "^robocasa_official_sequential_requires:horizon=official$"):
            rules.with_overrides({"robocasa": {"trial_protocol": "official_sequential"}})
        with self.assertRaisesRegex(ConfigError, "^robocasa_official_sequential_requires:compliance=policy_observations_v2,"
                                                 "success_check=every_step,horizon=official$"):
            Config.from_dict({"backend": ROBOCASA_BACKEND, "robocasa": {"trial_protocol": "official_sequential"}})

    def test_launch_rules_of_the_trial_run_fields(self):
        official = robocasa_file("robocasa-official.json", self.root).with_overrides(
            {"features": {"grasp_memory_dir": str(self.root / "memory")}, "run": {"benchmark": True, "task": "OpenDrawer"}})
        snapshot, digest = str(self.root / "t2" / "private/robot/trial_rng_snapshot.json"), "d" * 64
        cases = [({}, "robocasa_official_sequential_requires_trial_index"),
                 ({"trial_index": 0, "inherited_artifact": snapshot, "inherited_artifact_sha256": digest},
                  "robocasa_trial_0_takes_no_predecessor_snapshot"),
                 ({"trial_index": 3}, "robocasa_trial_snapshot_missing: trial 3 needs"),
                 ({"trial_index": 3, "inherited_artifact": snapshot, "inherited_artifact_sha256": "D" * 64},
                  "invalid_inherited_artifact_sha256"),
                 ({"trial_index": 3, "inherited_artifact_sha256": digest}, "invalid_inherited_artifact_sha256"),
                 ({"trial_index": 0, "benchmark": False}, "robocasa_official_sequential_requires_benchmark_run")]
        for run, error in cases:
            with self.subTest(run=run), self.assertRaisesRegex(ConfigError, error):
                official.with_overrides({"run": run}).validate_launch()
        official.with_overrides({"run": {"trial_index": 0}}).validate_launch()
        official.with_overrides({"run": {"trial_index": 3, "inherited_artifact": snapshot,
                                         "inherited_artifact_sha256": digest}}).validate_launch()
        # Outside the protocol the fields are refused, never ignored: the independent conditions and RoboDojo.
        rules = robocasa_file("robocasa-rules.json", self.root).with_overrides(
            {"features": {"grasp_memory_dir": str(self.root / "memory")}, "run": {"benchmark": True, "task": "OpenDrawer"}})
        for config in (rules, Config.from_dict({"run": {"benchmark": True}, "features": {"observation_profile": "rgb_proprio_v1"}})):
            with self.assertRaisesRegex(ConfigError, "run_trial_fields_require_robocasa_trial_protocol_official_sequential: "
                                                     "trial_index"):
                config.with_overrides({"run": {"trial_index": 0}}).validate_launch()
        # The fields exist in every snapshot at null, so the queue omits them for checkouts that predate them.
        from auriga.apps.evaluation.queue import project_config_for_runtimes
        schemas = [{"Config": {"run", "features", "robocasa", "backend", "model", "queue"},
                    "RunConfig": {"task", "seed", "benchmark", "layout_id"}}]
        omissions = []
        document = {"run": {"task": "OpenDrawer", "trial_index": None, "inherited_artifact": None,
                            "inherited_artifact_sha256": None}}
        self.assertEqual(project_config_for_runtimes(document, schemas, omissions), {"run": {"task": "OpenDrawer"}})
        self.assertEqual([item["key"] for item in omissions],
                         ["run.trial_index", "run.inherited_artifact", "run.inherited_artifact_sha256"])
        with self.assertRaisesRegex(ValueError, "unified_config_incompatible:run.trial_index"):
            project_config_for_runtimes({"run": {"trial_index": 2}}, schemas)


class BackendCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def backend(self, name, **run):
        config = robocasa_file(name, self.root).with_overrides({"run": dict(task="OpenDrawer", seed=7, **run)})
        return backend_module.RobotBackend(config=config, run_dir=self.root / "worker", gpu_id=None)

    def test_independent_command_lines_carry_no_trial_flag(self):
        for name in ("robocasa-v1-parity.json", "robocasa.json", "robocasa-rules.json"):
            with self.subTest(condition=name):
                command = self.backend(name).command()
                self.assertFalse([item for item in command if item.startswith("--trial")])
                self.assertFalse(self.backend(name).sequential_trial)

    def test_official_sequential_passes_the_trial_flags_and_the_worker_environment(self):
        command = self.backend("robocasa-official.json", trial_index=0).command()
        self.assertEqual(command[-4:], ["--trial-protocol", "official_sequential", "--trial-index", "0"])
        snapshot = str(self.root / "previous" / "private/robot/trial_rng_snapshot.json")
        backend = self.backend("robocasa-official.json", trial_index=4, inherited_artifact=snapshot,
                               inherited_artifact_sha256="e" * 64)
        self.assertEqual(backend.command()[-8:], ["--trial-protocol", "official_sequential", "--trial-index", "4",
                                                  "--trial-snapshot-in", snapshot, "--trial-snapshot-in-sha256", "e" * 64])
        # The worker parses exactly these flags.
        parsed = worker.parse_args(backend.command()[backend.command().index("-m") + 2:])
        self.assertEqual((parsed.trial_protocol, parsed.trial_index, parsed.trial_snapshot_in,
                          parsed.trial_snapshot_in_sha256), ("official_sequential", 4, snapshot, "e" * 64))
        environments = {}
        for name, current in (("official", backend), ("independent", self.backend("robocasa-rules.json"))):
            with mock.patch.object(current, "start_process", side_effect=lambda command, cwd, environment, _name=name:
                                   environments.setdefault(_name, environment)), \
                    mock.patch.dict("os.environ", {}, clear=False) as environ:
                environ.pop("PYTHONHASHSEED", None)
                current.start()
        self.assertEqual({key: environments["official"][key] for key in trial.TRIAL_ENVIRONMENT}, trial.TRIAL_ENVIRONMENT)
        self.assertNotIn("PYTHONHASHSEED", environments["independent"])

    def test_the_backend_refuses_a_trial_without_its_index_or_its_predecessor(self):
        with self.assertRaisesRegex(ValueError, "robocasa_official_sequential_requires_trial_index"):
            self.backend("robocasa-official.json")
        with self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_missing: trial 2"):
            self.backend("robocasa-official.json", trial_index=2)
        with self.assertRaisesRegex(ValueError, "robocasa_trial_finish_requires_official_sequential"):
            self.backend("robocasa-rules.json").finish_trial("actor_finished")
        self.assertEqual(backend_module.RobotBackend.chain_artifacts, ("private/robot/trial_rng_snapshot.json",))

    def test_finish_trial_needs_a_ready_worker_and_its_deadline_follows_the_horizon(self):
        from auriga.robot.backends.factory import trial_finish_timeout_s
        backend = self.backend("robocasa-official.json", trial_index=0)
        with self.assertRaisesRegex(ValueError, "robocasa_trial_finish_requires_a_ready_worker"):
            backend.finish_trial("session_start_failed")                       # no worker: nothing to hold
        self.assertEqual((backend.finish_trial_timeout_s(4350), backend.finish_trial_timeout_s(None)),
                         (backend_module.REPLY_GRACE_S + 0.25 * 4350, backend_module.REPLY_GRACE_S))
        # The fact the evaluation queue reads without a backend instance; a backend without trials declares none.
        self.assertEqual((trial_finish_timeout_s("robocasa", 900), trial_finish_timeout_s("robodojo", 900),
                          trial_finish_timeout_s("unregistered", 900)), (backend_module.REPLY_GRACE_S + 225.0, 0.0, 0.0))
        backend.process, backend.capabilities = object(), {"action_budget": {"native_step_limit": 40}}
        with mock.patch.object(backend, "_request", return_value={"trial": {}}) as request:
            backend.finish_trial("actor_finished")
        request.assert_called_once_with("finish_trial", {"cause": "actor_finished"},
                                        timeout=backend_module.REPLY_GRACE_S + 10.0)


class WorkerRefusalTests(TrialCase):
    def test_settings_the_protocol_cannot_honour_are_refused_before_anything_is_built(self):
        directory = self.root / "worker"
        cases = [(arguments(directory, trial_index=0), "robocasa_trial_arguments_require_official_sequential"),
                 (official_args(directory, success_check="action_end", horizon="none"),
                  "robocasa_official_sequential_requires_every_step_success_check_and_official_horizon"),
                 (official_args(directory, horizon="none"),
                  "robocasa_official_sequential_requires_every_step_success_check_and_official_horizon"),
                 (official_args(directory, cameras="rpent_v1", state_record="none", object_table=False),
                  "robocasa_official_sequential_requires_official_v1_cameras"),
                 (official_args(directory, trial_index=None), "robocasa_official_sequential_requires_trial_index:None"),
                 (official_args(directory, trial_index=-1), "robocasa_official_sequential_requires_trial_index:-1"),
                 (official_args(directory, trial_index=0, snapshot=directory / "x.json", sha256="0" * 64),
                  "robocasa_trial_0_takes_no_predecessor_snapshot"),
                 (official_args(directory, trial_index=2), "robocasa_trial_snapshot_missing: trial 2"),
                 (arguments(directory, trial_protocol="other"), "invalid_robocasa_worker_setting:trial_protocol:other")]
        for args, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)._configure(args)
        # A worker command line of an older host (no trial arguments at all) is the independent protocol.
        adapter = worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)
        adapter._configure(arguments(directory))
        self.assertEqual((adapter.trial_protocol, adapter.trial_index), ("independent", None))

    def test_reseed_hash_seed_and_stack_are_refused_before_the_kitchen_is_built(self):
        adapter = worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)
        adapter._configure(official_args(self.root / "worker"))
        with self.assertRaisesRegex(ValueError, "robocasa_official_sequential_refuses_RLDX_RESET_SEED"):
            adapter._prepare_trial({"PYTHONHASHSEED": "0", "RLDX_RESET_SEED": "3"}, hash_randomization=0)
        with self.assertRaisesRegex(ValueError, "robocasa_official_sequential_requires_PYTHONHASHSEED_0"):
            adapter._prepare_trial({}, hash_randomization=0)
        with self.assertRaisesRegex(ValueError, "robocasa_official_sequential_requires_PYTHONHASHSEED_0"):
            adapter._prepare_trial(TRIAL_ENVIRON, hash_randomization=1)          # the interpreter's own hash seed
        edited = dict(trial.OFFICIAL_SOURCES, **{"robocasa/utils/env_utils.py": "e" * 64})
        for field, value, error in (("mujoco", "3.9.0", "mujoco:3.9.0 \\(requires 3.3.1\\)"),
                                    ("numpy", "2.2.6", "numpy:2.2.6"),
                                    ("robocasa", "1.1.0", "robocasa:1.1.0 \\(requires 1.0.1\\)"),
                                    ("robocasa_sources", edited, "robocasa/utils/env_utils.py:e{64}"),
                                    ("robocasa_sources", None, "robocasa/wrappers/gym_wrapper.py:None"),
                                    ("counter_geom_order", "heap_address", "counter_geom_order:heap_address"),
                                    ("pythonhashseed", None, "pythonhashseed:None")):
            with self.subTest(field=field), mock.patch.object(
                    trial, "stack_identity", lambda environ=None, assets_root=None: dict(OFFICIAL_STACK, **{field: value})), \
                    self.assertRaisesRegex(ValueError, "^robocasa_official_stack_mismatch:" + error):
                adapter._prepare_trial(TRIAL_ENVIRON, hash_randomization=0)
        self.assertIsNone(adapter._prepare_trial(TRIAL_ENVIRON, hash_randomization=0))   # trial 0: construction alone
        self.assertEqual(adapter.trial_stack, OFFICIAL_STACK)


class StackIdentityTests(unittest.TestCase):
    def test_the_construction_files_are_hashed_without_importing_robocasa_and_match_the_group(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        package = Path(temporary.name) / "site" / "robocasa"
        (package / "wrappers").mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('imported')\n")
        (package / "wrappers" / "gym_wrapper.py").write_bytes(b"wrapper")
        with mock.patch("importlib.util.find_spec", return_value=SimpleNamespace(submodule_search_locations=[str(package)])):
            sources = trial.sources_identity()["robocasa_sources"]
        self.assertEqual(sources, {"robocasa/wrappers/gym_wrapper.py": hashlib.sha256(b"wrapper").hexdigest(),
                                   "robocasa/utils/env_utils.py": None})
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertEqual(set(trial.sources_identity()["robocasa_sources"].values()), {None})
        # The pins are the official group's recorded RoboCasa 1.0.1 release and construction files.
        group = json.loads((ROOT / "benchmarks/robocasa365-target50-official/group.json").read_text())
        recorded = group["sources"]["robocasa"]
        self.assertEqual({name: recorded["files"][name] for name in trial.OFFICIAL_SOURCES}, trial.OFFICIAL_SOURCES)
        self.assertEqual(recorded["version"], trial.OFFICIAL_PINS["robocasa"])
        trial.check_official_stack(OFFICIAL_STACK)


class RoboCasaIdentityTests(unittest.TestCase):
    """trial.robocasa_identity on fake modules: RoboCasa installed as an editable checkout under another distribution
    name (no 'robocasa' distribution) reads its version from the module, records the distributions that provide it
    and a digest of the package's Python sources; the official check accepts that stack and pins no digest."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.package = Path(temporary.name) / "checkout" / "robocasa"
        for relative, data in (("__init__.py", b"__version__ = '1.0.1'\n"), ("models/fixtures/counter.py", b"counter"),
                               ("wrappers/gym_wrapper.py", b"wrapper"), ("models/assets/kitchen.xml", b"<mujoco/>"),
                               ("__pycache__/counter.cpython-310.pyc", b"bytecode")):
            path = self.package / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def expected_digest(self):
        digest = hashlib.sha256()
        for relative in ("robocasa/__init__.py", "robocasa/models/fixtures/counter.py", "robocasa/wrappers/gym_wrapper.py"):
            digest.update(relative.encode() + b"\0" + (self.package.parent / relative).read_bytes() + b"\0")
        return digest.hexdigest()

    def identity(self, distributions=None, versions=None, module_version="1.0.1"):
        """robocasa_identity with ``distributions`` (packages_distributions()), installed distribution ``versions``
        ({name: version}) and an importable robocasa module of ``module_version`` (None: no __version__)."""
        import importlib.metadata
        module = ModuleType("robocasa")
        if module_version is not None:
            module.__version__ = module_version
        versions = versions or {}

        def version(name):
            if name not in versions:
                raise importlib.metadata.PackageNotFoundError(name)
            return versions[name]
        spec = SimpleNamespace(submodule_search_locations=[str(self.package)])
        with mock.patch("importlib.metadata.version", side_effect=version), \
                mock.patch("importlib.metadata.packages_distributions", return_value=distributions or {}), \
                mock.patch("importlib.util.find_spec", return_value=spec), mock.patch.dict(sys.modules, robocasa=module):
            return trial.robocasa_identity()

    def test_a_package_installed_under_another_distribution_name_reports_the_module_version(self):
        identity = self.identity({"robocasa": ["vendor-kitchens"], "robosuite": ["robosuite"]}, {"vendor-kitchens": "1.0.1"})
        self.assertEqual(identity, {"robocasa": "1.0.1", "robocasa_version_source": "module",
                                    "robocasa_distributions": {"vendor-kitchens": "1.0.1"},
                                    "robocasa_package_sha256": self.expected_digest()})
        # The official check reads that version: the stack passes, whatever digest it records (none is pinned).
        for digest in (identity["robocasa_package_sha256"], "f" * 64, None):
            with self.subTest(digest=digest):
                trial.check_official_stack(dict(OFFICIAL_STACK, **dict(identity, robocasa_package_sha256=digest)))

    def test_a_robocasa_distribution_gives_the_version_and_a_missing_one_is_refused(self):
        identity = self.identity({"robocasa": ["robocasa"]}, {"robocasa": "1.0.1"}, module_version="9.9.9")
        self.assertEqual((identity["robocasa"], identity["robocasa_version_source"], identity["robocasa_distributions"]),
                         ("1.0.1", "distribution", {"robocasa": "1.0.1"}))
        # No distribution and no module version: unknown, and the official check refuses it as before.
        identity = self.identity(module_version=None)
        self.assertEqual((identity["robocasa"], identity["robocasa_version_source"], identity["robocasa_distributions"]),
                         (None, None, {}))
        with self.assertRaisesRegex(ValueError, "^robocasa_official_stack_mismatch:robocasa:None \\(requires 1.0.1\\)"):
            trial.check_official_stack(dict(OFFICIAL_STACK, **identity))
        with self.assertRaisesRegex(ValueError, "^robocasa_official_stack_mismatch:robocasa:1.1.0"):
            trial.check_official_stack(dict(OFFICIAL_STACK, **self.identity(module_version="1.1.0")))

    def test_the_package_digest_covers_every_python_source_and_nothing_else(self):
        spec = SimpleNamespace(submodule_search_locations=[str(self.package)])
        with mock.patch("importlib.util.find_spec", return_value=spec):
            digest = trial.package_sha256("robocasa")
            self.assertEqual(digest, self.expected_digest())
            (self.package / "models/assets/kitchen.xml").write_bytes(b"<mujoco model='edited'/>")
            (self.package / "__pycache__/counter.cpython-310.pyc").write_bytes(b"other bytecode")
            outside = self.package.parent / "linked"
            (outside / "extra").mkdir(parents=True)
            (outside / "extra" / "module.py").write_bytes(b"not followed")
            (self.package / "linked").symlink_to(outside, target_is_directory=True)
            self.assertEqual(trial.package_sha256("robocasa"), digest)                 # assets, bytecode, symlinked dirs
            (self.package / "models/fixtures/counter.py").write_bytes(b"list(dict.fromkeys(valid_geoms))")
            self.assertNotEqual(trial.package_sha256("robocasa"), digest)
            (self.package / "models/fixtures/counter.py").write_bytes(b"counter")
            (self.package / "utils").mkdir()
            (self.package / "utils" / "env_utils.py").write_bytes(b"")
            self.assertNotEqual(trial.package_sha256("robocasa"), digest)              # a new file counts
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIsNone(trial.package_sha256("robocasa"))

    def test_stack_identity_records_it_and_a_successor_on_another_package_is_refused(self):
        with mock.patch.object(trial, "robocasa_identity", return_value={
                "robocasa": "1.0.1", "robocasa_version_source": "module",
                "robocasa_distributions": {"vendor-kitchens": "1.0.1"}, "robocasa_package_sha256": "p" * 64}), \
                mock.patch.object(trial, "_version", side_effect=lambda package: None):
            stack = trial.stack_identity({"PYTHONHASHSEED": "0"}, assets_root="")
        self.assertEqual((stack["robocasa"], stack["robocasa_version_source"], stack["robocasa_distributions"],
                          stack["robocasa_package_sha256"]), ("1.0.1", "module", {"vendor-kitchens": "1.0.1"}, "p" * 64))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        snapshot = dict(schema=trial.SCHEMA, protocol=trial.PROTOCOL, task="OpenDrawer", split="pretrain", seed=7,
                        trial_index=0, kind="episode_end", states=trial.capture_states(np.random.default_rng(7)),
                        stack=dict(OFFICIAL_STACK))
        digest = trial.write_snapshot(directory, snapshot)
        options = dict(task="OpenDrawer", split="pretrain", seed=7, trial_index=1)
        trial.verify_predecessor(directory / trial.SNAPSHOT_FILE, digest, stack=dict(OFFICIAL_STACK), **options)
        with self.assertRaisesRegex(ValueError, "^robocasa_trial_snapshot_stack_mismatch:robocasa_package_sha256:"):
            trial.verify_predecessor(directory / trial.SNAPSHOT_FILE, digest,
                                     stack=dict(OFFICIAL_STACK, robocasa_package_sha256="q" * 64), **options)


class SnapshotRoundTripTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        state = np.random.get_state(), random.getstate()
        self.addCleanup(lambda: (np.random.set_state(state[0]), random.setstate(state[1])))

    def test_the_three_random_states_survive_the_file_and_restore_in_place(self):
        rng = np.random.default_rng(7)
        np.random.seed(7)
        random.seed(11)
        rng.random(5), np.random.uniform(size=3), random.random()
        encoded = trial.capture_states(rng)
        expected = (rng.random(4).tolist(), np.random.uniform(size=4).tolist(), np.random.normal(),
                    [random.random() for _ in range(3)])
        snapshot = dict(schema=trial.SCHEMA, protocol=trial.PROTOCOL, states=encoded)
        digest = trial.write_snapshot(self.root, snapshot)
        loaded, read_digest = trial.read_snapshot(self.root / trial.SNAPSHOT_FILE)
        self.assertEqual(digest, read_digest)
        import hashlib
        self.assertEqual(digest, hashlib.sha256((self.root / trial.SNAPSHOT_FILE).read_bytes()).hexdigest())
        self.assertIsInstance(loaded["states"]["env_rng"]["state"]["state"], str)       # 128-bit integers as decimal text
        other = np.random.default_rng(1)
        np.random.seed(1)
        random.seed(2)
        trial.restore_states(other, loaded["states"])
        self.assertEqual((other.random(4).tolist(), np.random.uniform(size=4).tolist(), np.random.normal(),
                          [random.random() for _ in range(3)]), expected)
        # In place: the Generator object every component holds stays the same one.
        holder = SimpleNamespace(rng=other)
        trial.restore_states(other, loaded["states"])
        self.assertIs(holder.rng, other)
        self.assertEqual(other.random(4).tolist(), expected[0])

    def test_unsupported_and_malformed_states_are_refused(self):
        with self.assertRaisesRegex(ValueError, "robocasa_trial_rng_unsupported:env_rng"):
            trial.encode_states({"bit_generator": "MT19937", "state": {}}, np.random.get_state(legacy=False),
                                random.getstate())
        with self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_invalid:rng_states"):
            trial.decode_states({"env_rng": {}, "numpy_global": {}, "python_random": []})
        (self.root / "bad.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_invalid:schema"):
            trial.read_snapshot(self.root / "bad.json")
        with self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_missing"):
            trial.read_snapshot(self.root / "absent.json")


class FakeRobosuiteEnv:
    """A robosuite kitchen stand-in: ``rng`` from its seed, a scene drawn at every reset from env.rng and the numpy
    global state (as RoboCasa's resets draw), steps that draw from env.rng, a reset counter."""

    action_dim = 12

    def __init__(self, kwargs):
        self.kwargs, self.rng, self.resets, self.steps, self.scene = kwargs, np.random.default_rng(kwargs["seed"]), 0, 0, None

    def reset(self):
        self.resets += 1
        self.scene = (round(float(self.rng.random()), 12), round(float(np.random.uniform()), 12))
        return self._get_observations()

    def _get_observations(self):
        return {"robot0_gripper_qpos": np.array([0.04, -0.04]), "scene": self.scene}

    def step(self, action):
        self.steps += 1
        self.rng.random()
        return self._get_observations(), 0.0, False, {}

    def get_ep_meta(self):
        return {"lang": "Open the drawer."}

    def close(self):
        pass


def fake_simulator_modules(record):
    """Fake ``gymnasium`` and ``robosuite`` modules: gymnasium.make builds a RoboCasaGymEnv stand-in that calls
    create_env's ``robosuite.make(**env_kwargs)`` (camera observations on, as create_env sets them) and resets once."""
    robosuite = ModuleType("robosuite")

    def make(**kwargs):
        record["make_kwargs"] = kwargs
        return FakeRobosuiteEnv(kwargs)
    robosuite.make = make

    class GymEnv:
        def __init__(self, task, split, seed, enable_render=True):
            record["numpy_state_at_make"] = np.random.get_state(legacy=False)
            record["gym_kwargs"] = dict(split=split, seed=seed, enable_render=enable_render)
            self.env = robosuite.make(env_name=task, robots="PandaOmron", camera_names=list(environment.OFFICIAL_CAMERAS),
                                      camera_widths=256, camera_heights=256, has_renderer=False,
                                      has_offscreen_renderer=True, ignore_done=True, use_object_obs=True,
                                      use_camera_obs=True, camera_depths=False, seed=seed, obj_instance_split=split,
                                      layout_ids=-2, style_ids=-2, translucent_robot=False, randomize_cameras=False,
                                      controller_configs={"type": "fixture"})
            self.env.reset()                                    # RoboCasaGymEnv.__init__: reset #0
            self.unwrapped = self

        def reset(self):
            self.env.reset()
            return {"annotation.human.task_description": self.env.get_ep_meta()["lang"]}, {"success": False}

        def close(self):
            record["closed"] = True
    gymnasium = ModuleType("gymnasium")
    gymnasium.make = lambda name, split, seed, **kwargs: GymEnv(name.split("/", 1)[1], split, seed, **kwargs)
    return gymnasium, robosuite


class OfficialKitchenTests(unittest.TestCase):
    def setUp(self):
        state = np.random.get_state(), random.getstate()
        self.addCleanup(lambda: (np.random.set_state(state[0]), random.setstate(state[1])))

    def open(self, record, task="OpenDrawer", seed=7):
        gymnasium, robosuite = fake_simulator_modules(record)
        original = robosuite.make
        kitchen = environment.OfficialKitchen.open(task, "pretrain", seed, gymnasium=gymnasium, robosuite=robosuite)
        record["restored_make"] = robosuite.make is original
        return kitchen

    def test_construction_changes_only_use_camera_obs_and_seeds_numpy_right_before_gym_make(self):
        record = {}
        kitchen = self.open(record)
        built = record["make_kwargs"]
        self.assertIs(built["use_camera_obs"], False)
        recorded = kitchen.construction["create_env_kwargs"]
        self.assertIs(recorded["use_camera_obs"], True)                        # what create_env built
        self.assertEqual({key for key in built if built[key] != recorded.get(key)
                          and key != "controller_configs"}, {"use_camera_obs"})
        self.assertIn("controller_configs_sha256", recorded)
        self.assertEqual(kitchen.construction["overrides"], {"use_camera_obs": False})
        self.assertEqual(record["gym_kwargs"], {"split": "pretrain", "seed": 7, "enable_render": False})
        self.assertTrue(record["restored_make"])
        np.random.seed(7)
        expected = np.random.get_state(legacy=False)
        self.assertEqual(record["numpy_state_at_make"]["state"]["key"].tolist(), expected["state"]["key"].tolist())
        self.assertEqual(record["numpy_state_at_make"]["state"]["pos"], expected["state"]["pos"])

    def test_the_trial_reset_follows_the_constructor_reset_and_the_restore_sits_between(self):
        kitchen = self.open({})
        inner = kitchen.facade.env
        self.assertEqual((inner.resets, kitchen.resets_in_process), (1, 1))     # reset #0 of the gym constructor
        donor = np.random.default_rng(99)
        states = trial.encode_states(donor.bit_generator.state, np.random.get_state(legacy=False), random.getstate())
        kitchen.restore(states, "f" * 64)
        self.assertEqual(kitchen.restored, "f" * 64)
        kitchen.reset(Path("."), world_maps=False)
        self.assertEqual((inner.resets, kitchen.resets_in_process), (2, 2))
        self.assertEqual(kitchen.pre_reset_states["env_rng"], states["env_rng"])
        self.assertEqual(kitchen.instruction, "Open the drawer.")
        self.assertEqual(kitchen.env.current_raw_obs["scene"], inner.scene)
        with self.assertRaisesRegex(ValueError, "robocasa_trial_restore_after_reset"):
            kitchen.restore(states)
        with self.assertRaisesRegex(ValueError, "robocasa_official_kitchen_has_no_legacy_world_maps"):
            kitchen.reset(Path("."), world_maps=True)
        with self.assertRaisesRegex(ValueError, "robocasa_action_dimension:3 != 12"):
            kitchen.env.step(np.zeros(3))
        kitchen.close()

    def test_a_chain_of_fresh_kitchens_reproduces_the_official_loops_sequence(self):
        """The official loop (one process: seed, make with reset #0, then reset and steps per trial) against one fresh
        kitchen per trial that restores its predecessor's state after the last step, on a fake kitchen whose steps
        consume env.rng: the same scenes, also with different step counts per trial."""
        steps = [0, 5, 3, 7]
        record = {}
        gymnasium, robosuite = fake_simulator_modules(record)
        np.random.seed(7)
        env = gymnasium.make("robocasa/OpenDrawer", split="pretrain", seed=7)
        official = []
        for count in steps:
            env.reset()
            official.append(env.env.scene)
            for _ in range(count):
                env.env.step(np.zeros(12))
        chain, states = [], None
        for count in steps:
            np.random.seed(12345)                               # a fresh process: an unrelated global state
            kitchen = self.open({})
            if states is not None:
                kitchen.restore(states)
            kitchen.reset(Path("."), world_maps=False)
            chain.append(kitchen.facade.env.scene)
            for _ in range(count):
                kitchen.env.step(np.zeros(12))
            states = kitchen.rng_states()
        self.assertEqual(chain, official)
        # Without the restore every fresh kitchen would draw trial 0's scene again.
        self.assertEqual(len(set(official)), len(official))


class PaddingTests(TrialCase):
    def execute(self, adapter, steps):
        return adapter.execute(program(steps), lambda update: None, threading.Event())

    def test_the_hold_action_runs_to_the_horizon_and_the_snapshot_follows_the_last_step(self):
        kitchen = self.kitchen()
        adapter = self.adapter(kitchen=kitchen)
        self.assertEqual(self.execute(adapter, 3)["executed_native_steps"], 3)
        progress = []
        reply = adapter.finish_trial(progress.append, cause="actor_finished")
        terminal = reply["episode_terminal"]
        self.assertEqual((terminal["ended"], terminal["reason"], terminal["success"], terminal["native_action_count"]),
                         (True, "native_step_limit", False, HORIZON))
        padding = reply["trial"]["padding"]
        self.assertEqual({key: padding[key] for key in ("cause", "start_step", "steps", "executed", "success")},
                         {"cause": "actor_finished", "start_step": 3, "steps": HORIZON - 3, "executed": True,
                          "success": False})
        self.assertEqual(padding["action"]["values"], adapter.motion.hold_action().tolist())
        self.assertEqual(progress[0], {"phase": "padding", "executed_steps": 0})
        self.assertEqual(len(kitchen.draws), HORIZON)                        # every step drew, none after the end
        snapshot, digest = trial.read_snapshot(self.root / "worker" / trial.SNAPSHOT_FILE)
        self.assertEqual({key: snapshot[key] for key in ("kind", "ended", "reason", "native_steps", "actor_steps",
                                                         "padding_steps", "trial_index", "official_reset_ordinal")},
                         {"kind": "episode_end", "ended": True, "reason": "native_step_limit", "native_steps": HORIZON,
                          "actor_steps": 3, "padding_steps": HORIZON - 3, "trial_index": 0, "official_reset_ordinal": 1})
        self.assertEqual(snapshot["states"], kitchen.rng_states())             # the state right after the last step
        self.assertEqual(reply["trial"]["snapshot_out"]["sha256"], digest)
        self.assertTrue((self.root / "worker" / termination.VERDICT_FILE).is_file())
        self.assertEqual(adapter.finish_trial(cause="again"), dict(reply, trial=reply["trial"]))   # idempotent
        self.assertEqual(adapter.evaluate()["task_success"], False)

    def test_a_success_while_holding_is_the_trials_success(self):
        kitchen = self.kitchen(success_after_steps=6)
        adapter = self.adapter(kitchen=kitchen)
        self.execute(adapter, 3)
        reply = adapter.finish_trial(cause="model_request_limit")
        self.assertEqual((reply["episode_terminal"]["reason"], reply["episode_terminal"]["first_success_step"]),
                         ("native_success", 6))
        self.assertEqual((reply["trial"]["padding"]["success"], reply["trial"]["padding"]["steps"],
                          reply["trial"]["padding"]["first_success_step"]), (True, 3, 6))
        self.assertTrue(adapter.evaluate()["task_success"])
        self.assertEqual(kitchen.env.steps, 6)

    def test_nothing_is_held_after_a_terminal_the_actor_reached(self):
        kitchen = self.kitchen(success_after_steps=2)
        adapter = self.adapter(kitchen=kitchen)
        self.execute(adapter, 5)
        reply = adapter.finish_trial(cause="native_episode_ended")
        self.assertEqual((reply["trial"]["padding"]["executed"], reply["trial"]["padding"]["steps"],
                          reply["trial"]["padding"]["action"]), (False, 0, None))
        self.assertEqual((kitchen.env.steps, reply["trial"]["snapshot_out"]["kind"]), (2, "episode_end"))

    def test_best_effort_snapshots_never_replace_the_terminal_one(self):
        adapter = self.adapter("unended")
        self.execute(adapter, 2)
        adapter.close()
        snapshot, _ = trial.read_snapshot(self.root / "unended" / trial.SNAPSHOT_FILE)
        self.assertEqual((snapshot["kind"], snapshot["ended"], snapshot["native_steps"]), ("unended_close", False, 2))
        adapter.owner_lost()
        self.assertEqual(trial.read_snapshot(self.root / "unended" / trial.SNAPSHOT_FILE)[0]["kind"], "unended_close")
        ended = self.adapter("ended")
        ended.finish_trial(cause="actor_finished")
        ended.owner_lost()
        ended.close()
        self.assertEqual(trial.read_snapshot(self.root / "ended" / trial.SNAPSHOT_FILE)[0]["kind"], "episode_end")
        lost = self.adapter("lost")
        self.execute(lost, 1)
        lost.owner_lost()                                     # the worker protocol's hook on a closed input pipe
        self.assertEqual(trial.read_snapshot(self.root / "lost" / trial.SNAPSHOT_FILE)[0]["kind"], "owner_lost")

    def test_the_independent_protocol_refuses_finish_and_writes_no_snapshot(self):
        independent = fixture_adapter(arguments(self.root / "independent", **OFFICIAL_SWITCHES), self.kitchen())
        with self.assertRaisesRegex(ValueError, "robocasa_trial_finish_requires_official_sequential"):
            independent.finish_trial(cause="actor_finished")
        independent.close()
        self.assertFalse((self.root / "independent" / trial.SNAPSHOT_FILE).exists())
        self.assertNotIn("trial", independent.observer_snapshot())

    def test_nothing_of_the_trial_reaches_capabilities_observations_or_receipts(self):
        first = self.adapter("first")
        first.finish_trial(cause="actor_finished")
        snapshot, digest = trial.read_snapshot(self.root / "first" / trial.SNAPSHOT_FILE)
        adapter = self.adapter(trial_index=1, snapshot=self.root / "first" / trial.SNAPSHOT_FILE, sha256=digest)
        visible = json.dumps([adapter.capabilities(), adapter.observe(), self.execute(adapter, 2), adapter.state_summary()])
        for word in ("trial", "snapshot", "padding", "ordinal", "inherited", digest):
            self.assertNotIn(word, visible)
        self.assertEqual(adapter.observer_snapshot()["trial"]["trial_index"], 1)


class TrialChainTests(TrialCase):
    def test_trial_k_starts_from_the_state_trial_k_minus_one_left_after_its_last_step(self):
        first_kitchen = self.kitchen()
        first = self.adapter("t0", kitchen=first_kitchen)
        first.execute(program(4), lambda update: None, threading.Event())
        first.finish_trial(cause="actor_finished")
        out = self.root / "t0" / trial.SNAPSHOT_FILE
        snapshot, digest = trial.read_snapshot(out)
        second_kitchen = self.kitchen()                            # a fresh process: env.rng back at its seed
        self.assertNotEqual(second_kitchen.rng_states()["env_rng"], snapshot["states"]["env_rng"])
        second = self.adapter("t1", kitchen=second_kitchen, trial_index=1, snapshot=out, sha256=digest)
        self.assertEqual(second_kitchen.rng_states(), snapshot["states"])
        self.assertEqual((self.root / "t1" / trial.SNAPSHOT_IN_FILE).read_bytes(), out.read_bytes())
        record = second.observer_snapshot()["trial"]
        self.assertEqual((record["snapshot_in_sha256"], record["snapshot_in_kind"], record["official_reset_ordinal"]),
                         (digest, "episode_end", 2))
        # A mismatching predecessor is refused before anything is built, never replaced by a fresh seed.
        for options, error in (({"sha256": "0" * 64}, "robocasa_trial_snapshot_digest_mismatch"),
                               ({"trial_index": 2}, "robocasa_trial_snapshot_mismatch:trial_index:0"),
                               ({"task": "CloseFridge"}, "robocasa_trial_snapshot_mismatch:task")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, error):
                self.adapter("refused-" + error[-12:], trial_index=options.get("trial_index", 1), snapshot=out,
                             sha256=options.get("sha256", digest), **({"task": options["task"]} if "task" in options else {}))
        with mock.patch.object(trial, "stack_identity",
                               lambda environ=None, assets_root=None: dict(OFFICIAL_STACK, assets_listing_sha256="b" * 64)), \
                self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_stack_mismatch:assets_listing_sha256"):
            self.adapter("refused-stack", trial_index=1, snapshot=out, sha256=digest)
        with self.assertRaisesRegex(ValueError, "robocasa_trial_snapshot_missing"):
            self.adapter("refused-missing", trial_index=1, snapshot=self.root / "absent.json", sha256=digest)


LAUNCH = ("import sys; sys.path.insert(0, {tests!r}); from robocasa_fixture import serve_fixture; "
          "serve_fixture(sys.argv[1:])").format(tests=str(ROOT / "tests"))


class WorkerProcessTrialTests(unittest.TestCase):
    """A sequential trial's worker as a subprocess behind the real RobotBackend (the fixture kitchen in the real worker
    protocol): finish_trial over the wire, and the best-effort snapshots when the owner's pipe closes or the host
    sends SIGTERM."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def interpreters(self):
        """This interpreter, and the RoboCasa interpreter's Python 3.10 when one is available."""
        from test_robocasa_backend import python310
        candidate, reason = python310()
        return [sys.executable] + ([candidate] if reason is None else [])

    def started(self, python=sys.executable):
        config = robocasa_file("robocasa-official.json", self.root).with_overrides(
            {"backend": {"root": str(self.root), "python": python},
             "run": {"task": "OpenDrawer", "seed": 7, "trial_index": 0}})
        backend = backend_module.RobotBackend(config=config, run_dir=self.root / "worker", gpu_id=None)
        self.addCleanup(backend.close)
        real = subprocess.Popen

        def launch(command, **kwargs):
            index = command.index("-m")
            return real(command[:index] + ["-c", LAUNCH] + command[index + 2:], **kwargs)
        with mock.patch("auriga.robot.backends.robodojo.robot_process.subprocess.Popen", side_effect=launch), \
                mock.patch.dict(os.environ, {"AURIGA_ROBOCASA_FIXTURE_HORIZON": "6"}):
            capabilities = backend.start()
        self.assertEqual(capabilities["action_budget"]["native_step_limit"], 6)
        return backend

    def snapshot(self):
        return trial.read_snapshot(self.root / "worker" / trial.SNAPSHOT_FILE)[0]

    def test_finish_trial_over_the_wire(self):
        for python in self.interpreters():
            with self.subTest(python=python):
                backend = self.started(python)
                self.assertEqual(backend.execute(program(2))["executed_native_steps"], 2)
                activity = backend.last_activity_at
                reply = backend.finish_trial("actor_finished")
                self.assertEqual((reply["episode_terminal"]["reason"], reply["episode_terminal"]["native_action_count"],
                                  reply["trial"]["padding"]["steps"]), ("native_step_limit", 6, 4))
                self.assertGreater(backend.last_activity_at, activity)       # padding progress counts as activity
                self.assertEqual(self.snapshot()["kind"], "episode_end")
                self.assertTrue(backend.close()["native_close_acknowledged"])
                (self.root / "worker" / trial.SNAPSHOT_FILE).unlink()

    def test_a_closed_owner_pipe_and_a_sigterm_leave_a_best_effort_snapshot(self):
        backend = self.started()
        backend.execute(program(1))
        backend.process.stdin.close()                                         # the owner is gone
        backend.process.wait(timeout=20)
        self.assertEqual((self.snapshot()["kind"], self.snapshot()["native_steps"]), ("owner_lost", 1))
        (self.root / "worker" / trial.SNAPSHOT_FILE).unlink()
        backend = self.started()
        backend.execute(program(1))
        backend.process.terminate()                                           # the host's forced stop
        self.assertEqual(backend.process.wait(timeout=20), -15)
        self.assertEqual((self.snapshot()["kind"], self.snapshot()["native_steps"]), ("signal", 1))


class FakeRelay:
    """ModelRequestProxy.close_admission stand-in that records the native step count when it closed."""

    def __init__(self, adapter):
        self.adapter, self.closed_at, self.admission_refusals = adapter, [], 0

    def close_admission(self, reason):
        self.closed_at.append((reason, self.adapter.native_steps))
        return dict(reason=self.closed_at[0][0], cancelled_calls=0)


class HarnessFinishTests(TrialCase):
    def test_the_verdict_follows_the_hold_steps_and_admission_closes_before_the_first(self):
        from auriga.core.storage.store import Store
        from auriga.runtime.harness import Harness
        from test_robocasa_backend import stage_action
        config = robocasa_file("robocasa-official.json", self.root).with_overrides(
            {"run": {"task": "OpenDrawer", "seed": 7, "trial_index": 0}})
        with mock.patch.object(trial, "stack_identity", lambda environ=None, assets_root=None: dict(OFFICIAL_STACK)):
            robot = InProcessRobot(self.root / "robot", config, kitchen=self.kitchen())
        self.addCleanup(robot.close)
        store = Store(self.root / "run", dict(run_id="c0123456789ab", episode_id="ep", env_instance_id="env",
                                              env_generation=1))
        self.addCleanup(store.close)
        harness = Harness(store, robot, config=config)
        relay = harness.model_proxy = FakeRelay(robot.adapter)
        harness.start()
        receipt = harness.execute(stage_action(harness, "stages-1", [{"kind": "wait", "steps": 4}]))["receipt"]
        self.assertEqual(receipt["executed_native_steps"], 4)
        self.assertIsNone(store.read_state("runtime", "native_verdict"))      # no verdict before the trial ends
        requests = len(store.records("action_request"))
        record = harness.finish_trial("actor_finished")
        self.assertEqual(relay.closed_at[0], ("trial_finish", 4))             # closed before any hold step
        verdict = store.read_state("runtime", "native_verdict")
        self.assertEqual((verdict["success"], verdict["reason"], verdict["native_action_count"]),
                         (False, "native_step_limit", HORIZON))
        self.assertEqual((harness.episode_terminal["native_action_count"], harness.episode_done.is_set(),
                          harness.accepting), (HORIZON, True, False))
        self.assertEqual(len(store.records("action_request")), requests)       # the hold steps are no action
        self.assertEqual((record["padding"]["steps"], record["cause"], record["trial_index"]),
                         (HORIZON - 4, "actor_finished", 0))
        self.assertEqual(store.read_state("runtime", "trial_protocol"), record)
        event, = store.events_by_type(("environment.trial_finished",))
        self.assertEqual(event["source"], "private_evaluator")
        _, content = store.resolve_artifact(event["payload"]["result_ref"], allowed_scopes=("observer",))
        self.assertEqual(json.loads(content), record)
        # The episode summary carries the trial and is scored by the terminal reached while holding.
        from auriga.apps.evaluation.episode import episode_summary
        session = SimpleNamespace(thread_id="thread", turn_result={"status": "completed"}, model="m", provider="p",
                                  price_card=None, backend_kind="codex")
        summary = episode_summary(store, store.identity, session, harness, benchmark=True, final_status="completed",
                                  started_at=time.monotonic())
        self.assertEqual((summary["trial_protocol"]["padding"]["steps"], summary["primary_outcome"]),
                         (HORIZON - 4, "scored_failure"))


class WorkbenchTrialTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, name, root, robocasa=None, **run):
        from auriga.apps.gateway.workbench import Workbench
        from support.fake_agent import FakeAgentSession
        document = json.loads((ROOT / "configs" / name).read_text())
        document["backend"].update(root=str(root), python=sys.executable)
        document["robocasa"].update(robocasa or {})
        document.setdefault("run", {}).update(task="OpenDrawer", seed=7, benchmark=True, **run)
        document["features"].update(grasp_memory_dir=str(root / "memory"), terminal=False)
        source = root / "config.json"
        source.write_text(json.dumps(document))
        with mock.patch("auriga.core.config.LOCAL_CONFIG_PATH", root / "no-local-config.json"):
            config = Config.load(source, environ={}, overrides={"model": {"codex_home": str(root / "codex-home")}})
        robot = InProcessRobot(root / "robot", config, kitchen=TrialFixtureKitchen(dict(V1_INPUTS, size=16)))
        self.addCleanup(robot.close)
        created = []

        def create(config, run_dir, store, tool_handler, *, price_card=None, task_planning=None):
            session = FakeAgentSession(run_dir, store, tool_handler, price_card=price_card)
            native_start = session.start

            def start(tools, instructions, resume_thread_id=None):
                session.instructions = instructions
                return native_start(tools, instructions, resume_thread_id)
            session.start = start
            created.append(session)
            return session
        with mock.patch("auriga.apps.gateway.workbench.create_session", side_effect=create):
            workbench = Workbench(root / "run", robot=robot, config=config)
        self.addAsyncCleanup(workbench.close)
        await workbench.start("", benchmark=True)
        session, = created
        prompt = next(call for call in session.calls if call[0] == "run_turn")[1]
        manifest = json.loads((workbench.root / "manifest.json").read_text())
        return workbench, session, prompt, manifest

    async def test_the_protocol_adds_nothing_the_actor_reads_and_the_manifest_records_the_trial(self):
        from auriga.robot.backends.robocasa.termination import pinned_horizons
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        payloads = {}
        with mock.patch.object(worker.RoboCasaAdapter, "horizon_registry", staticmethod(lambda task: pinned_horizons()[task])), \
                mock.patch("auriga.robot.backends.robocasa.motion.robot_snapshot", robot_snapshot):
            # The official condition, the same file with independent episodes (the protocol the only difference),
            # and the development condition it is built on (split target, independent episodes).
            for label, name, robocasa, run in (
                    ("official", "robocasa-official.json", {}, {"trial_index": 0}),
                    ("independent", "robocasa-official.json", {"trial_protocol": "independent"}, {}),
                    ("dev", "robocasa-dev.json", {}, {})):
                (root / label).mkdir()
                workbench, session, prompt, manifest = await self.start(name, root / label, robocasa, **run)
                payloads[label] = (prompt, session.instructions, json.dumps(workbench.actor_tools()),
                                   json.dumps(workbench.harness.capabilities, sort_keys=True), manifest)
                self.assertEqual(workbench.sequential_trial, label == "official")
        official, independent, dev = payloads["official"], payloads["independent"], payloads["dev"]
        for part in official[:4]:
            for word in ("trial", "snapshot", "pretrain", "padding", "sequential"):
                self.assertNotIn(word, part)
        # The task prompt, the developer instructions, the tool catalogue and the capabilities, byte for byte: the
        # official condition shows the actor exactly what the development condition shows.
        self.assertEqual(official[:4], independent[:4])
        self.assertEqual(official[:4], dev[:4])
        manifest = official[4]
        self.assertEqual((manifest["trial_index"], manifest["trial_protocol"]["protocol"],
                          manifest["trial_protocol"]["inherited_artifact"]), (0, "official_sequential", None))
        for other in (independent[4], dev[4]):
            self.assertNotIn("trial_index", other)
            self.assertNotIn("trial_protocol", other)


class GatewayOrderTests(unittest.IsolatedAsyncioTestCase):
    """The gateway's end of a sequential trial (server.serve on a fake Workbench and a real Store): the hold steps run
    before the evaluation after a normal end of the actor's part, and after every exit that raised (a terminal model
    transport failure, a disconnected actor, a failed start), at most once; a robot the startup timeout terminated is
    not held. The independent protocol's error exit is unchanged."""

    IDENTITY = dict(run_id="fixture", episode_id="episode", env_instance_id="env", env_generation=1)

    async def serve(self, *, wait=True, start=None, sequential=True, failing=False, robot_failure=None,
                    wait_stop_reason="actor_finished", session_state="completed", turn_result=None,
                    evaluation_error=None):
        """serve() of one benchmark run: ``wait`` is what wait_benchmark returns or raises, ``start`` what
        start_with_shutdown raises (None: it returns). Returns ``(order, summary, raised, events)``: the stops, ends
        and evaluations in order, the run's summary.json, the exception serve raised and the Store events."""
        from aiohttp import web
        from auriga.apps.gateway.server import serve
        from auriga.core.storage.store import Store
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        identity = dict(self.IDENTITY)
        store = Store(root, identity)
        order, events = [], []
        record_event = store.event

        def event(kind, payload, *args, **kwargs):
            events.append((kind, payload))
            return record_event(kind, payload, *args, **kwargs)
        store.event = event
        turn_done = threading.Event()
        turn_done.set()
        session = SimpleNamespace(thread_id="thread", state=session_state, turn_done=turn_done,
                                  turn_result=turn_result or {"status": "completed"}, model="fixture",
                                  provider="fixture", price_card=None,
                                  model_proxy=SimpleNamespace(limit_notified=False))
        harness = SimpleNamespace(action_count=1, active_action=None, episode_done=threading.Event(),
                                  episode_terminal=None, native_action_count=3, started_at=time.monotonic(),
                                  wait_stop_reason=wait_stop_reason, robot=SimpleNamespace(failure=robot_failure))

        def finish(cause):
            order.append(("finish", cause))
            if failing:
                raise RuntimeError("robot status unknown: worker response deadline; do not replay action")
            # Harness.finish_trial under the profile: the terminal reached while holding, its verdict, the record.
            harness.episode_terminal = dict(ended=True, success=True, reason="native_success",
                                            native_action_count=6, native_step_limit=10, first_success_step=6)
            store.set_state("runtime", "native_episode", harness.episode_terminal)
            store.set_state("runtime", "native_verdict", dict(success=True, reason="native_success",
                                                              native_action_count=6, score_scale="binary"))
            store.set_state("runtime", "trial_protocol", dict(trial_index=0, cause=cause, padding=dict(
                executed=True, cause=cause, start_step=3, steps=3, success=True, first_success_step=6)))

        def evaluate():
            order.append(("evaluate", bool(harness.episode_terminal)))
            if evaluation_error is not None:
                raise evaluation_error
            evaluation = {**identity, "result": {"task_success": True, "normalized_score": 1.0, "valid_episode": True}}
            reference = store.put_artifact(json.dumps(evaluation).encode(), "evaluation", "application/json", "observer")
            store.event("observer.evaluated", {"result_ref": reference})
            return evaluation

        async def stop(request_id):
            order.append(("stop", request_id))
            return {"request_id": request_id, "status": "stopped"}

        def close():
            store.close()
            return {"steps": {}, "errors": [], "robot": {"native_close_acknowledged": True, "forced_termination": None,
                                                         "process_exit_confirmed": True, "reader_exit_confirmed": True,
                                                         "returncode": 0}}
        workbench = SimpleNamespace(store=store, identity=identity, session=session, status="running", harness=harness,
                                    app=web.Application, snapshot=lambda: {"status": "running"},
                                    start=mock.AsyncMock(), stop=mock.AsyncMock(side_effect=stop),
                                    close=mock.AsyncMock(side_effect=close), current_unknown_actions=lambda: [],
                                    control_lock=asyncio.Lock(), has_active_programs=lambda: False,
                                    sequential_trial=sequential, observer_finish_trial=mock.Mock(side_effect=finish),
                                    observer_evaluate=mock.Mock(side_effect=evaluate),
                                    observer_video=mock.Mock(return_value={}))
        args = SimpleNamespace(run_dir=str(root), resume=False, replay=False, price_card=None, category="benchmark",
                               task="OpenDrawer", title="fixture", tag=[], gpu=0, max_actions=None,
                               observation_profile="rgb_proprio_v1", seed=7, layout_id=0, port=0, prompt=None,
                               task_notes=None, task_notes_source=None, wall_budget_s=None, exit_after_turn=False,
                               benchmark=True)
        waiting = mock.AsyncMock(side_effect=wait) if isinstance(wait, BaseException) else mock.AsyncMock(return_value=wait)
        raised = None
        with mock.patch("auriga.apps.gateway.server.Workbench", return_value=workbench), \
                mock.patch("auriga.apps.gateway.server.wait_benchmark", waiting), \
                mock.patch("auriga.apps.gateway.server.start_with_shutdown",
                           mock.AsyncMock(**({"side_effect": start} if start is not None else {}))), \
                redirect_stdout(io.StringIO()):
            try:
                await serve(args)
            except Exception as error:
                raised = error
        return order, json.loads((root / "summary.json").read_text()), raised, events

    async def test_the_trial_ends_before_the_evaluation_and_a_failure_is_infrastructure(self):
        order, summary, raised, _ = await self.serve()
        self.assertIsNone(raised)
        self.assertEqual(order, [("finish", "actor_finished"), ("evaluate", True)])
        self.assertEqual((summary["status"], summary["primary_outcome"]), ("completed", "scored_success"))
        order, summary, raised, _ = await self.serve(failing=True)
        self.assertEqual(order, [("finish", "actor_finished")])                  # no evaluation without a terminal
        self.assertEqual(summary["infrastructure_error"], "trial_finish_failed: RuntimeError")
        self.assertEqual(summary["primary_outcome"], "unscored_infrastructure")

    async def test_an_actor_wait_that_raises_still_holds_the_trial_to_its_terminal(self):
        """A terminal model transport failure (wait_turn records the stop reason, then raises) and a disconnected actor
        (no reason recorded): the stop, the hold steps and the evaluation, as after every other stop of the actor; the
        error stays the run's infrastructure error and the trial is scored by its terminal."""
        transport = RuntimeError("model_transport_terminal_error:" + json.dumps({"error_type": "stream_dropped"}))
        for error, reason, state in ((transport, "model_transport_terminal_error", "failed"),
                                     (RuntimeError("benchmark_actor_disconnected"), None, "disconnected")):
            code = str(error).split(":", 1)[0]
            with self.subTest(code=code):
                order, summary, raised, events = await self.serve(
                    wait=error, wait_stop_reason=reason, session_state=state,
                    turn_result={"status": "failed", "error": {"message": "stream ended"}})
                self.assertIsNone(raised)                                          # the run ends normally
                self.assertEqual(order, [("stop", code), ("finish", code), ("evaluate", True)])
                self.assertEqual((summary["status"], summary["primary_outcome"], summary["termination_reason"]),
                                 ("completed", "scored_success", code))
                self.assertEqual(summary["infrastructure_error"], str(error))
                self.assertEqual(summary["trial_protocol"]["padding"]["cause"], code)
                self.assertIn(("run.infrastructure_failed", {"reason": str(error), "trial_finish": "pending"}), events)

    async def test_the_independent_protocol_keeps_its_error_exit(self):
        error = RuntimeError("model_transport_terminal_error:{}")
        order, summary, raised, _ = await self.serve(wait=error, sequential=False,
                                                    wait_stop_reason="model_transport_terminal_error")
        self.assertIs(raised, error)
        self.assertEqual(order, [])
        self.assertEqual((summary["status"], summary["primary_outcome"]), ("failed", "unscored_infrastructure"))
        self.assertNotIn("trial_protocol", summary)

    async def test_other_errors_still_hold_the_trial_once_unless_the_robot_failed(self):
        # A failed start with a ready robot: the stop is confirmed, the trial is held, its verdict scores it.
        order, summary, raised, _ = await self.serve(start=RuntimeError("session_start_failed: app-server exited"),
                                                    wait_stop_reason=None)              # no wait ran
        self.assertEqual(str(raised), "session_start_failed: app-server exited")
        self.assertEqual(order, [("stop", "session_start_failed"), ("finish", "session_start_failed")])
        self.assertEqual((summary["status"], summary["primary_outcome"], summary["score_basis"]),
                         ("failed", "scored_success", "native_terminal_verdict"))
        self.assertEqual(summary["trial_protocol"]["padding"]["cause"], "session_start_failed")
        # The startup timeout terminated the robot: nothing is held, the trial is unscored.
        order, summary, raised, events = await self.serve(start=asyncio.TimeoutError(), wait_stop_reason=None,
                                                          robot_failure="robot worker disconnected (exit=-15)")
        self.assertEqual(str(raised), "official_startup_timeout")
        self.assertEqual(order, [("stop", "official_startup_timeout")] * 2)
        self.assertIn(("observer.trial_finish_skipped", {"reason": "robot_failed"}), events)
        self.assertEqual(summary["primary_outcome"], "unscored_infrastructure")
        self.assertNotIn("trial_protocol", summary)
        # An error after the trial ended (here the evaluation) never holds it a second time.
        order, summary, raised, _ = await self.serve(evaluation_error=OSError("disk full"))
        self.assertIsInstance(raised, OSError)
        self.assertEqual(order, [("finish", "actor_finished"), ("evaluate", True)])
        self.assertEqual((summary["status"], summary["primary_outcome"]), ("failed", "scored_success"))


class TrialCauseTests(unittest.TestCase):
    def test_the_recorded_cause_names_the_stop_behind_a_failed_turn(self):
        from auriga.apps.gateway.server import error_code, sequential_trial_cause
        self.assertEqual([error_code(value) for value in (
            RuntimeError("model_transport_terminal_error:{\"a\": 1}"), RuntimeError("benchmark_actor_disconnected"),
            RuntimeError("Something: else"), KeyError("x"), RuntimeError(""))],
            ["model_transport_terminal_error", "benchmark_actor_disconnected", "RuntimeError", "KeyError",
             "RuntimeError"])
        shutdown = threading.Event()

        def cause(error=None, finished=False, reason=None, violation=None, **session):
            values = dict(turn_result={"status": "failed"}, model_proxy=SimpleNamespace(limit_notified=False))
            values.update(session)
            workbench = SimpleNamespace(harness=SimpleNamespace(wait_stop_reason=reason, boundary_violation=violation),
                                        session=SimpleNamespace(**values))
            return sequential_trial_cause(workbench, shutdown, finished, error)
        self.assertEqual(cause(), "agent_turn_failed")
        # The summary records the budget stop only later (server.serve's final block): the cause names it already.
        self.assertEqual(cause(model_proxy=SimpleNamespace(limit_notified=True)), "model_request_limit")
        self.assertEqual(cause(model_limit_reached=SimpleNamespace(is_set=lambda: True)), "model_request_limit")
        self.assertEqual(cause(model_proxy=SimpleNamespace(limit_notified=False, transport_blocked=True)),
                         "model_transport_terminal_error")
        self.assertEqual(cause(error=RuntimeError("benchmark_actor_disconnected")), "benchmark_actor_disconnected")
        self.assertEqual(cause(reason="runtime_inactivity_timeout"), "runtime_inactivity_timeout")
        self.assertEqual(cause(turn_result={"status": "completed"}, finished=True), "actor_turn_ended")
        self.assertEqual(cause(violation={"location": "x"}, reason="actor_finished"), "actor_boundary_violation")
        shutdown.set()
        self.assertEqual(cause(reason="actor_finished"), "shutdown-signal")


class ScoringAfterHoldStepsTests(unittest.TestCase):
    def summary(self, cause, **extra):
        from auriga.apps.library.scoring import classify_episode_result
        terminal = dict(ended=True, success=True, reason="native_success", native_action_count=9, native_step_limit=10)
        value = dict(benchmark=True, task_success=True, normalized_score=1.0, valid_episode=True, native_episode=terminal,
                     cleanup_status="completed", trial_protocol={"padding": {"executed": True, "cause": cause, "steps": 5,
                                                                             "success": True}}, **extra)
        return classify_episode_result(value, "completed")

    def test_a_padded_trial_is_scored_unless_its_stop_voids_the_episode(self):
        for cause in ("actor_finished", "model_request_limit", "agent_turn_failed", "runtime_inactivity_timeout",
                      "model_transport_terminal_error", "benchmark_actor_disconnected", "session_start_failed"):
            with self.subTest(cause=cause):
                self.assertEqual(self.summary(cause)["primary_outcome"], "scored_success")
        self.assertEqual(self.summary("agent_turn_failed", infrastructure_error="codex_turn_failed: x")["primary_outcome"],
                         "scored_success")
        # A provider failure that raised out of the actor's wait keeps its error and is scored by the held terminal.
        self.assertEqual(self.summary("model_transport_terminal_error",
                                      infrastructure_error="model_transport_terminal_error:{}")["primary_outcome"],
                         "scored_success")
        self.assertEqual(self.summary("actor_boundary_violation")["primary_outcome"], "unscored_infrastructure")
        self.assertEqual(self.summary("shutdown-signal")["primary_outcome"], "unscored_interrupted")

    def test_hold_steps_count_as_native_steps_for_the_relaunch_rule(self):
        from auriga.apps.evaluation.retry import native_steps_executed
        padded = dict(action_count=0, native_episode=dict(ended=True, native_action_count=10),
                      trial_protocol={"padding": {"executed": True, "steps": 10}})
        self.assertEqual(native_steps_executed(padded), 10)
        self.assertEqual(native_steps_executed(dict(action_count=0)), 0)
        self.assertEqual(native_steps_executed(dict(padded, trial_protocol={"padding": {"executed": False, "steps": 0}})),
                         0)


if __name__ == "__main__":
    unittest.main()
