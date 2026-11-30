"""robocoliseum.submission_host_guard / submission_allow_unsandboxed_actor (auriga/core/submission_host_guard.py).

Under submission_compliance the actor's host file access is closed by the sandbox, by the launch-time host guard
(refuses while anything a policy host does not need is reachable: benchmark evaluator/task files, asset releases,
earlier runs and conversations, credentials, Auriga sources that are not a verified submission export), or
explicitly waived for local score estimation. These tests build host layouts in temporary directories (the guard's
discovery root and /proc are pointed at them) and check the config rules, every guard group and each bypass the
2026-11-21 review found, the Workbench record and refusal, the credential sealing, that a compliant render never
imports the private modules, and the tree and native-root exports.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tokenize
import unittest
from unittest import mock

from auriga.core.config import Config, ConfigError, _merge
from auriga.core import credential_environment
from auriga.core import submission_host_guard as guard
from test_robocoliseum_submission_compliance import base_document, render_profile

ROOT = Path(__file__).resolve().parents[1]
PKG = guard.PACKAGE
AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
GENIE = os.environ.get("AURIGA_GENIE36_ROOT")


def unsandboxed(**rc):
    return _merge(base_document(), {"features": {"sandbox_enabled": False}, "robocoliseum": rc})


def touch(path, text="x"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def stripped_genie(root):
    """A native root with only what a policy host needs (task-name presets, robot configuration, IK-SDK)."""
    touch(root / PKG / "config/g2op_crsemb_hang_cups_on_cup_tree.yaml",
          "task_name: hang_cups_on_cup_tree\nsub_task_name: hang_cups_on_cup_tree\n")
    touch(root / PKG / "app/robot_cfg/G2_omnipicker.json", "{}")
    touch(root / PKG / "utils/IK-SDK/G2_NO_GRIPPER.urdf", "<robot/>")
    return root


def full_genie(root):
    stripped_genie(root)
    touch(root / PKG / "benchmark/config/llm_task/hang/0/problems.json", "{}")
    touch(root / PKG / "benchmark/config/eval_tasks/hang.json", "{}")
    touch(root / PKG / "plugins/ader/action/common_actions.py", "")
    touch(root / PKG / "evaluator/checker.py", "")
    touch(root / ".git/HEAD", "ref")
    return root


def asset_release(root):
    touch(root / "objects/benchmark/plug/phone_plug_attractor.py", "")
    touch(root / "behavior_lifecycle.py", "")
    return root


def pruned_tree(root):
    """A verified stand-in for a scripts/rc2_submission_tree.py export."""
    touch(root / "auriga/__init__.py", "")
    seal_tree(root)
    return root


def seal_tree(root):
    (Path(root) / guard.TREE_RECORD).write_text(json.dumps(guard.tree_record(root, source_revision="test")))
    return root


def config_for(native, memory, run_dir, **rc):
    return Config.from_dict(_merge(unsandboxed(submission_host_guard=True, **rc), {
        "backend": {"root": str(native)}, "features": {"grasp_memory_dir": str(memory)},
        "run": {"run_dir": str(run_dir)}}))


class Layout:
    """A temporary host: the guard's only discovery root, with $HOME, a stripped native root, a verified Auriga
    export, this episode's run and memory directories and an empty fake /proc."""

    def __init__(self, tmp):
        self.root = Path(tmp)
        self.home = self.root / "home"
        self.native = stripped_genie(self.home / "deploy/genie-public")
        self.tree = pruned_tree(self.home / "deploy/auriga")
        self.memory = self.home / "runs/episode/memory"
        self.run_dir = self.home / "runs/episode/policy"
        self.proc = self.root / "proc"
        self.proc.mkdir()

    @property
    def environ(self):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.dict(os.environ, {"HOME": str(self.home)}))
        stack.enter_context(mock.patch.object(guard, "DISCOVERY_ROOTS", (str(self.root),)))
        stack.enter_context(mock.patch.object(guard, "PROC_ROOT", self.proc))
        stack.enter_context(mock.patch.object(credential_environment, "seal", lambda: []))
        return stack

    def config(self, **rc):
        return config_for(self.native, self.memory, self.run_dir, **rc)

    def scan(self, **rc):
        with self.environ:
            return guard.scan(self.config(**rc), harness_root=self.tree)

    def reasons(self, **rc):
        return {(item["path"], item["reason"]) for item in self.scan(**rc)["findings"]}


@contextlib.contextmanager
def modes(*pairs):
    """chmod each (path, mode) for the block, then back to 0755 (directories) or 0644."""
    try:
        for path, mode in pairs:
            Path(path).chmod(mode)
        yield
    finally:
        for path, _ in reversed(pairs):
            Path(path).chmod(0o755 if Path(path).is_dir() else 0o644)


class ConfigTests(unittest.TestCase):
    def test_modes_and_their_record(self):
        self.assertEqual(guard.file_access_mode(Config.from_dict(base_document())), "sandbox")
        self.assertEqual(guard.file_access_mode(Config.from_dict(unsandboxed(submission_host_guard=True))), "host_guard")
        waived = Config.from_dict(unsandboxed(submission_allow_unsandboxed_actor=True))
        self.assertEqual(guard.file_access_mode(waived), "unsandboxed_waiver")
        self.assertEqual(guard.launch_record(waived), {"mode": "unsandboxed_waiver",
                                                       "waiver": "robocoliseum.submission_allow_unsandboxed_actor"})
        self.assertIsNone(guard.launch_record(Config()))

    def test_without_an_alternative_the_sandbox_is_still_required(self):
        with self.assertRaisesRegex(ConfigError, "submission_compliance_requires:features.sandbox_enabled=true$"):
            Config.from_dict(unsandboxed())

    def test_at_most_one_way_and_never_beside_the_sandbox(self):
        with self.assertRaisesRegex(ConfigError, "submission_file_access_exclusive:robocoliseum.submission_host_guard,"
                                    "robocoliseum.submission_allow_unsandboxed_actor$"):
            Config.from_dict(unsandboxed(submission_host_guard=True, submission_allow_unsandboxed_actor=True))
        for name in ("submission_host_guard", "submission_allow_unsandboxed_actor"):
            with self.subTest(option=name), self.assertRaisesRegex(
                    ConfigError, "submission_file_access_exclusive:features.sandbox_enabled,robocoliseum." + name):
                Config.from_dict(_merge(base_document(), {"robocoliseum": {name: True}}))

    def test_options_need_compliance_and_absolute_paths(self):
        for rc in ({"submission_host_guard": True}, {"submission_allow_unsandboxed_actor": True},
                   {"submission_host_guard_paths": ["/x"]}, {"submission_host_guard_runs_root": "/x"}):
            with self.subTest(rc=rc), self.assertRaisesRegex(
                    ConfigError, "submission_file_access_options_require_submission_compliance"):
                Config.from_dict({"robocoliseum": rc})
        with self.assertRaisesRegex(ConfigError, "submission_host_guard_paths_require_submission_host_guard"):
            Config.from_dict(unsandboxed(submission_allow_unsandboxed_actor=True, submission_host_guard_paths=["/x"]))
        with self.assertRaisesRegex(ConfigError, "submission_host_guard_runs_root_requires_submission_host_guard"):
            Config.from_dict(unsandboxed(submission_allow_unsandboxed_actor=True, submission_host_guard_runs_root="/x"))
        with self.assertRaisesRegex(ConfigError, "submission_host_guard_paths_must_be_absolute"):
            Config.from_dict(unsandboxed(submission_host_guard=True, submission_host_guard_paths=["rel/x"]))
        with self.assertRaisesRegex(ConfigError, "submission_host_guard_runs_root_must_be_absolute"):
            Config.from_dict(unsandboxed(submission_host_guard=True, submission_host_guard_runs_root="rel/x"))
        loaded = Config.from_dict(unsandboxed(submission_host_guard=True, submission_host_guard_paths=["/x", "~/y"]))
        self.assertEqual(loaded.robocoliseum.submission_host_guard_paths, ("/x", "~/y"))

    def test_defaults_are_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.submission_host_guard, rc.submission_host_guard_paths, rc.submission_host_guard_runs_root,
                          rc.submission_allow_unsandboxed_actor), (False, (), None, False))


class GuardTests(unittest.TestCase):
    def test_a_clean_layout_passes_and_records_its_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            record = layout.scan()
            self.assertTrue(record["passed"], record["findings"])
            self.assertEqual((record["mode"], record["finding_count"]), ("host_guard", 0))
            self.assertEqual(record["roots"], [str(layout.root)])
            self.assertEqual(record["harness_tree"], {"source_revision": "test", "files": 1})
            self.assertGreater(record["directories_visited"], 3)

    def test_readable_benchmark_trees_anywhere_are_refused_by_their_allow_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            full = full_genie(layout.home / "exp/project/references/genie_sim_v36")
            assets = asset_release(layout.home / "exp/project/assets-v36")
            record = layout.scan()
            self.assertFalse(record["passed"])
            found = {item["path"]: item["reason"] for item in record["findings"]}
            for relative in (".git", PKG / "benchmark", PKG / "plugins", PKG / "evaluator"):
                self.assertEqual(found[str(full / relative)], "not_needed_by_a_policy_host")
            self.assertEqual(found[str(assets)], "genie_asset_release")
            self.assertIn(str(full), record["genie_checkouts"])
            with self.assertRaisesRegex(ValueError, r"submission_host_guard_refused:5:"):
                with layout.environ:
                    guard.enforce(layout.config(), harness_root=layout.tree)

    def test_an_allow_list_not_a_block_list_for_other_checkouts(self):
        # Review item 5: a checkout holding only the checker cadence source and the init states passed.
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            other = layout.home / "exp/partial"
            touch(other / PKG / "benchmark/envs/pi_env.py", "")
            touch(other / PKG / "benchmark/config/robot_init_states/g2.py", "")
            found = layout.reasons()
            self.assertIn((str(other / PKG / "benchmark"), "not_needed_by_a_policy_host"), found)

    @unittest.skipIf(AS_ROOT, "file modes do not bind root")
    def test_unreadable_trees_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            full = full_genie(layout.home / "exp/project/references/genie_sim_v36")
            assets = asset_release(layout.home / "exp/project/assets-v36")
            with modes((full, 0), (assets, 0)):
                record = layout.scan()
            self.assertTrue(record["passed"], record["findings"])

    @unittest.skipIf(AS_ROOT, "file modes do not bind root")
    def test_execute_only_directories_are_refused(self):
        # Review item 1: mode 0311 hid a tree from listing while its known paths stayed readable.
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            other = full_genie(layout.home / "exp/references/genie_sim_v36")
            with modes((other, 0o311)):
                self.assertIn((str(other), "unlistable_reachable_directory"), layout.reasons())
            hidden_parent = layout.home / "exp2"
            full_genie(hidden_parent / "genie")
            with modes((hidden_parent, 0o311)):
                self.assertIn((str(hidden_parent), "unlistable_reachable_directory"), layout.reasons())
            layout.native = full_genie(layout.home / "exp3/genie_full")
            with modes((layout.native, 0o311)):
                record = layout.scan()
                self.assertFalse(record["passed"])
                self.assertIn((str(layout.native), "unlistable_reachable_directory"),
                              {(item["path"], item["reason"]) for item in record["findings"]})
                self.assertTrue(os.access(layout.native / PKG / "evaluator/checker.py", os.R_OK))  # what it hid

    def test_the_native_root_may_hold_only_the_public_robot_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            touch(layout.native / PKG / "benchmark/config/llm_task/hang/0/problems.json")
            touch(layout.native / PKG / "app/robot_cfg/problems.json")
            touch(layout.native / PKG / "config/notes.txt")
            touch(layout.native / "README.md")
            found = {(item["group"], item["path"]) for item in layout.scan()["findings"]}
            self.assertEqual(found, {("native_root", str(layout.native / PKG / "benchmark")),
                                     ("native_root", str(layout.native / PKG / "app/robot_cfg/problems.json")),
                                     ("native_root", str(layout.native / PKG / "config/notes.txt")),
                                     ("native_root", str(layout.native / "README.md"))})

    def test_preset_yaml_may_carry_only_task_names(self):
        # Review item 4: the preset yaml files carry max_steps, scoring_framework, stop_on_success ...
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            preset = touch(layout.native / PKG / "config/g2crsbwuji_dexmanip_fold_cloth.yaml",
                           "benchmark:\n  task_name: fold_cloth\n  max_steps: 2400\n  scoring_framework: x\n")
            self.assertEqual(layout.reasons(), {(str(preset), "preset_yaml_with_more_than_task_names")})
            preset.write_text("\n".join(guard.preset_lines(preset.read_text())) + "\n")
            self.assertEqual(preset.read_text(), "task_name: fold_cloth\n")
            self.assertTrue(layout.scan()["passed"])

    def test_a_full_checkout_as_native_root_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            layout.native = full_genie(layout.home / "exp/genie_full")
            found = {item["path"] for item in layout.scan()["findings"]}
            self.assertIn(str(layout.native / ".git"), found)
            self.assertIn(str(layout.native / PKG / "benchmark"), found)
            self.assertIn(str(layout.native / PKG / "evaluator"), found)

    def test_discovery_does_not_depend_on_home_hidden_names_links_depth_or_layout(self):
        # Review item 2: $HOME, hidden directories, symbolic links, site-packages, the flat layout, depth > 5.
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            layout = Layout(tmp)
            cache = full_genie(layout.home / ".cache/genie")
            target = full_genie(Path(outside) / "genie_elsewhere")
            (layout.home / "linked").symlink_to(target, target_is_directory=True)
            installed = layout.home / "env/lib/python3.12/site-packages/geniesim_benchmark"
            touch(installed / "evaluator/checker.py", "")
            flat = layout.home / "flat/geniesim_benchmark"
            touch(flat / "benchmark/config/llm_task/x/0/problems.json", "{}")
            deep = full_genie(layout.home / "a/b/c/d/e/f/g/h/genie")
            with mock.patch.dict(os.environ, {"HOME": str(layout.root / "decoy")}):
                found = {item["path"] for item in layout.scan()["findings"]}
            for path in (cache / ".git", layout.home / "linked" / ".git", installed / "evaluator", flat / "benchmark",
                         deep / ".git"):
                self.assertIn(str(path), found)

    def test_included_trees_below_system_trees_are_walked(self):
        # /usr is skipped whole; /usr/local, /var/tmp and /dev/shm below it are still walked (found in the
        # hosted docker image: a problems.json under /usr/local, /var/tmp or /dev/shm passed the guard).
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            system = {name: str(layout.root / name) for name in ("usr", "var", "dev")}
            included = (system["usr"] + "/local", system["var"] + "/tmp", system["dev"] + "/shm")
            for path in included + (system["usr"] + "/share",):
                touch(Path(path) / "x/problems.json", "{}")
            with mock.patch.object(guard, "SYSTEM_TREES", tuple(system.values())), \
                    mock.patch.object(guard, "SYSTEM_INCLUDED", included):
                found = {item["path"] for item in layout.scan()["findings"]}
            for path in included:
                self.assertIn(path + "/x/problems.json", found)
            self.assertNotIn(system["usr"] + "/share/x/problems.json", found)

    def test_editable_install_targets_are_walked(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            layout = Layout(tmp)
            source = Path(outside) / "source"
            touch(source / "auriga/robot/backends/robocoliseum/evaluator_notes.py", "")
            site = layout.home / "env/lib/python3.12/site-packages"
            touch(site / "__editable___auriga_harness_0_2_0_finder.py",
                  f"MAPPING = {{'auriga': '{source / 'auriga'}'}}\n")
            self.assertIn((str(source), "auriga_tree_that_is_not_a_verified_export"), layout.reasons())

    def test_earlier_runs_conversations_archives_and_credentials_are_refused(self):
        # Review items 3 and 7: earlier runs, Codex/Claude histories, archives, credential files and environments.
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            old = layout.home / "exp/runs/rc2-smoke/case"
            evaluation = touch(old / "evaluation.json", "{}")
            store = touch(old / "policy/events.sqlite", "")
            codex = touch(layout.home / ".codex/sessions/2026/rollout-1.jsonl", "").parents[2]
            claude = touch(layout.home / ".claude/projects/p/x.jsonl", "").parents[2]
            archive = touch(layout.home / "archive-20261117/batch.tar.zst", "")
            login = touch(layout.home / ".simubotix-challenge.env", "CHALLENGE_TOKEN=secret-value")
            ssh = touch(layout.home / ".ssh/id_ed25519", "key").parent
            pid = layout.proc / "4242"
            pid.mkdir()
            (pid / "environ").write_bytes(b"PATH=/bin\0OPENAI_API_KEY=secret-value\0HF_TOKEN=secret-value\0")
            record = layout.scan()
            found = {(item["path"], item["reason"]) for item in record["findings"]}
            for expected in ((str(evaluation), "earlier_run_record"), (str(store), "earlier_run_record"),
                             (str(codex), "agent_conversation_home"), (str(claude), "agent_conversation_home"),
                             (str(archive), "unverifiable_archive"), (str(login), "credential_file"),
                             (str(ssh), "credential_file"),
                             (str(pid / "environ"), "readable_credential_environment:HF_TOKEN,OPENAI_API_KEY")):
                self.assertIn(expected, found)
            self.assertNotIn("secret-value", json.dumps(record))

    def test_the_hosted_runs_root_allows_only_this_episode_and_the_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            runs = layout.home / "hosted-runs"
            touch(runs / "agents/auriga_0.log", "")
            touch(runs / "auriga_0/agent.json", "{}")
            earlier = runs / "auriga_0/0001-x-case-1"
            touch(earlier / "hosted-session.json", "{}")
            touch(earlier / "policy-config.json", "{}")
            touch(earlier / "memory/blob", "")
            own = runs / "auriga_0/0002-y-case-2"
            layout.run_dir, layout.memory = own / "policy", own / "memory"
            touch(layout.run_dir / "manifest.json", "{}")
            with layout.environ:
                record = guard.scan(layout.config(submission_host_guard_runs_root=str(runs)),
                                    harness_root=layout.tree, own_paths=[own])
            found = {(item["path"], item["reason"]) for item in record["findings"]}
            self.assertEqual(found, {(str(earlier / "policy-config.json"), "earlier_or_concurrent_session"),
                                     (str(earlier / "memory"), "earlier_or_concurrent_session")})
            if not AS_ROOT:
                with modes((earlier / "policy-config.json", 0), (earlier / "memory", 0)), layout.environ:
                    record = guard.scan(layout.config(submission_host_guard_runs_root=str(runs)),
                                        harness_root=layout.tree, own_paths=[own])
                self.assertTrue(record["passed"], record["findings"])

    def test_configured_paths_memory_and_other_auriga_trees(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            layout = Layout(tmp)
            archive = Path(outside) / "archive"  # outside the discovery root: only found when configured
            archive.mkdir()
            persistent = touch(layout.home / ".local/share/auriga/grasp-memory/blob").parent
            other = layout.home / "exp/worktrees/main"
            touch(other / "auriga/robot/backends/robocoliseum/evaluator_notes.py")
            exported = pruned_tree(layout.home / "exp/worktrees/export")
            touch(exported / "auriga/robot/backends/robocoliseum/__init__.py", "")
            seal_tree(exported)  # another verified export is no finding
            found = layout.reasons(submission_host_guard_paths=[str(archive)])
            self.assertEqual(found, {(str(archive), "configured_private_path"),
                                     (str(persistent), "persistent_grasp_memory"),
                                     (str(other), "auriga_tree_that_is_not_a_verified_export")})

    def test_the_harness_tree_must_be_an_unmodified_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            layout.tree = ROOT
            record = layout.scan()
            harness = {(item["path"], item["reason"]) for item in record["findings"] if item["group"] == "harness"}
            self.assertIn((str(ROOT), "harness_tree_is_not_a_submission_export"), harness)
            for relative in ("docs", "tests", "auriga/robot/backends/robocoliseum/evaluator_notes.py",
                             "auriga/robot/backends/robocoliseum/check_wait.py"):
                self.assertIn((str(ROOT / relative), "checker_derived_harness_source"), harness)
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            touch(layout.tree / "auriga/__init__.py", "# modified\n")
            touch(layout.tree / "notes.md", "added")
            found = layout.reasons()
            self.assertEqual(found, {(str(layout.tree), "modified:auriga/__init__.py"),
                                     (str(layout.tree), "not_exported:notes.md")})

    def test_incomplete_discovery_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            for index in range(5):
                (layout.home / f"d{index}").mkdir()
            with mock.patch.object(guard, "DISCOVERY_MAX_DIRS", 3):
                record = layout.scan()
            self.assertIn("discovery_incomplete", {item["reason"] for item in record["findings"]})
            self.assertFalse(record["passed"])


class CredentialEnvironmentTests(unittest.TestCase):
    def test_seal_moves_credentials_out_of_the_environment_and_protects_the_process(self):
        calls = []
        with mock.patch.dict(os.environ, {"MODEL_API_KEY": "k", "JOB_TOKEN": "t", "PATH": "/bin"}, clear=True), \
                mock.patch.object(credential_environment, "_SEALED", {}), \
                mock.patch.object(credential_environment, "_prctl", lambda *args: calls.append(args) or 0):
            self.assertEqual(credential_environment.seal(), ["JOB_TOKEN", "MODEL_API_KEY"])
            self.assertEqual(dict(os.environ), {"PATH": "/bin"})
            self.assertEqual(credential_environment.get("MODEL_API_KEY"), "k")
            self.assertEqual(credential_environment.environment()["JOB_TOKEN"], "t")
        self.assertIn((credential_environment.PR_SET_DUMPABLE, 0), calls)

    @unittest.skipUnless(sys.platform.startswith("linux"), "prctl")
    def test_a_protected_process_hides_its_environment_from_other_processes(self):
        probe = ("import os, sys, time\n"
                 "from auriga.core.credential_environment import protect_process\n"
                 "assert protect_process()\n"
                 "print('ready', flush=True)\n"
                 "time.sleep(30)\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT), PROBE_API_KEY="secret-value")
        child = subprocess.Popen([sys.executable, "-c", probe], env=env, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            with self.assertRaises(PermissionError):
                Path(f"/proc/{child.pid}/environ").read_bytes()
        finally:
            child.kill()
            child.wait()


class WorkbenchTests(unittest.TestCase):
    TASK, PROFILE = "g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker"

    def test_the_sandbox_and_the_waiver_are_recorded(self):
        self.assertEqual(render_profile(self.TASK, self.PROFILE)["file_access"], {"mode": "sandbox"})
        waived = render_profile(self.TASK, self.PROFILE, features={"sandbox_enabled": False},
                                rc={"submission_allow_unsandboxed_actor": True})
        self.assertEqual(waived["file_access"]["mode"], "unsandboxed_waiver")

    # The Workbench guard checks the tree this process imports; here it is pointed at the layout's export so the
    # test host's own files stay out (this checkout's private files: GuardTests above).
    def test_the_host_guard_refuses_before_the_actor_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            full_genie(layout.home / "exp/references/genie_sim_v36")
            with layout.environ, mock.patch.object(guard, "running_tree", lambda: layout.tree), \
                    self.assertRaisesRegex(ValueError, "submission_host_guard_refused:4:"):
                render_profile(self.TASK, self.PROFILE, features={"sandbox_enabled": False},
                               rc={"submission_host_guard": True}, backend={"root": str(layout.native)})
            with layout.environ, self.assertRaisesRegex(ValueError, "submission_host_guard_refused:"):
                render_profile(self.TASK, self.PROFILE, features={"sandbox_enabled": False},
                               rc={"submission_host_guard": True}, backend={"root": str(layout.native)})

    def test_a_passing_host_guard_is_recorded_after_sealing_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            with layout.environ, mock.patch.object(guard, "running_tree", lambda: layout.tree), \
                    mock.patch.object(credential_environment, "seal", lambda: ["MODEL_API_KEY"]):
                render = render_profile(self.TASK, self.PROFILE, features={"sandbox_enabled": False},
                                        rc={"submission_host_guard": True}, backend={"root": str(layout.native)})
            record = render["file_access"]
            self.assertEqual((record["mode"], record["passed"]), ("host_guard", True), record["findings"])
            self.assertEqual((record["harness_root"], record["sealed_environment"]), (str(layout.tree), ["MODEL_API_KEY"]))


# Renders one task per Season II robot with every HARNESS_PRIVATE module unimportable (the exported tree's state).
BLOCKED_RENDER = r"""
import importlib.abc, json, sys
from auriga.core.submission_host_guard import HARNESS_PRIVATE
blocked = {item[:-3].replace("/", ".") for item in HARNESS_PRIVATE if item.endswith(".py") and item.startswith("auriga/")}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in blocked:
            raise ImportError("blocked private module " + name)
sys.meta_path.insert(0, Block())
from test_robocoliseum_submission_compliance import render_profile
cases = json.loads(sys.argv[1])
renders = [render_profile(task, profile) for task, profile in cases]
leaked = sorted(name for name in blocked if name in sys.modules)
print(json.dumps({"rendered": len(cases), "leaked": leaked}))
"""
# Renders the same cases and prints them (the exported tree against this checkout).
PLAIN_RENDER = r"""
import json, sys
from test_robocoliseum_submission_compliance import render_profile
import auriga
print(json.dumps({"auriga": auriga.__file__, "renders": [render_profile(t, p) for t, p in json.loads(sys.argv[1])]},
                 sort_keys=True, default=str))
"""


class PrunedTreeTests(unittest.TestCase):
    CASES = [("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker"), ("g1_crsemb_pour_50ml_into_graduated_cylinder",
             "g1_omnipicker"), ("arxone_crsemb_keyboard_keycap_swap", "arx"), ("agilex_crsemb_scrape_chicken_bone_into_bin",
             "agilex"), ("g2crsb90d_finemanip_insert_coin_into_money_box", "g2_crsb_90d"),
             ("g2crsb90d_wbc_open_the_door", "g2_crsb_90d_wbc_chassis"), ("g2crsbwuji_dexmanip_stack_bowls", "g2_crsb_wuji"),
             ("g2crsbwuji_dexmanip_fold_cloth", "g2_crsb_wuji")]

    def test_a_compliant_render_never_imports_the_private_modules(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT)]))
        done = subprocess.run([sys.executable, "-c", BLOCKED_RENDER, json.dumps(self.CASES)], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]), {"rendered": len(self.CASES), "leaked": []})

    def test_stripping_keeps_code_and_line_numbers(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from rc2_submission_tree import strip_source
        text = ('"""Module doc with é."""\nimport os  # comment\n\n\ndef f():\n    """Doc\n    two lines."""\n'
                '    return "# not a comment"  # trailing\n\n\nclass C:\n    """Only a docstring."""\n')
        out = strip_source(text)
        self.assertEqual(out.count("\n"), text.count("\n"))
        self.assertNotIn("comment\n", out.replace('"# not a comment"', ""))
        self.assertIn('return "# not a comment"', out)
        self.assertNotIn("Doc", out)
        namespace = {}
        exec(compile(out, "x", "exec"), namespace)
        self.assertEqual((namespace["f"](), namespace["f"].__doc__), ("# not a comment", ""))

    def test_the_export_keeps_the_robocoliseum_actor_snapshot_unstripped(self):
        # The sources exported unchanged are the snapshot a sandboxed RoboColiseum actor sees: the Season II
        # (ff2208d) tree, i.e. SOURCE_FILES plus the backend's actor_harness_source_files.
        sys.path.insert(0, str(ROOT / "scripts"))
        from rc2_submission_tree import _guard
        reference = json.loads((ROOT / "tests/fixtures/actor_source_trees.json").read_text())
        exported_guard, snapshot = _guard()
        self.assertIs(exported_guard, guard)
        self.assertEqual(sorted(snapshot), reference["robocoliseum"])

    @unittest.skipUnless((ROOT / ".git").exists() and shutil.which("git"), "needs a git checkout")
    def test_the_export_is_verified_stripped_and_renders_like_this_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tree"
            done = subprocess.run([sys.executable, str(ROOT / "scripts/rc2_submission_tree.py"), "--out", str(out)],
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            record, problems = guard.verify_tree(out)
            self.assertEqual(problems, [])
            self.assertIn("docs", record["removed"])
            for relative in guard.HARNESS_PRIVATE:
                self.assertFalse((out / relative).exists(), relative)
            self.assertTrue((out / "scripts/robocoliseum_hosted.sh").is_file())
            # Every episode's model proxy imports the vendored RoboProbe client from the tree (digest-checked):
            # an export without it fails at session start (found running the hosted image against a real model).
            probe = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, '.'); "
                                    "from auriga.apps.reference.reference_api import upstream; upstream().joint"],
                                   cwd=out, capture_output=True, text=True, timeout=120)
            self.assertEqual(probe.returncode, 0, probe.stderr[-2000:])
            self.assertFalse((out / "tests").exists() or (out / "README.md").exists())
            from auriga.cortex.session.actor_source import published_files
            # Unchanged: the snapshot a sandboxed RoboColiseum actor sees (SOURCE_FILES and its backend's own files).
            snapshot = {"auriga/" + name for name in published_files("robocoliseum")}
            revision = record["source_revision"]

            def original(relative):  # the exported revision's file (the export reads git, not the work tree)
                return subprocess.run(["git", "-C", str(ROOT), "show", f"{revision}:{relative}"], check=True,
                                      capture_output=True, text=True).stdout

            for path in sorted(out.rglob("*.py")):
                relative = path.relative_to(out).as_posix()
                text = path.read_text()
                if relative in snapshot or relative.startswith("third_party/roboprobe/"):
                    self.assertEqual(text, original(relative), relative)
                    continue
                comments = [token for token in tokenize.generate_tokens(io.StringIO(text).readline)
                            if token.type == tokenize.COMMENT]
                self.assertEqual(comments, [], relative)
                self.assertEqual(text.count("\n"), original(relative).count("\n"), relative)
            dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "auriga", "tests",
                                    "configs", "third_party"], capture_output=True, text=True).stdout.strip()
            if dirty:
                self.skipTest("uncommitted changes: the export (of HEAD) and this work tree render different code")
            renders = []
            for tree in (out, ROOT):
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree), str(ROOT / "tests")]))
                done = subprocess.run([sys.executable, "-c", PLAIN_RENDER, json.dumps(self.CASES)], cwd=str(tree),
                                      env=env, capture_output=True, text=True, timeout=600)
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                result = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertTrue(result["auriga"].startswith(str(tree)), result["auriga"])
                renders.append(result["renders"])
            self.assertEqual(renders[0], renders[1])  # the compliant start payloads are the same text

    @unittest.skipUnless(GENIE, "AURIGA_GENIE36_ROOT (a Genie Sim 3.6 checkout) is required")
    def test_the_native_root_export_routes_like_the_checkout_and_passes_the_guard(self):
        from auriga.apps.robocoliseum_hosted.routing import TaskIndex
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(tmp)
            shutil.rmtree(layout.native)
            done = guard.export_native_root(GENIE, layout.native)
            self.assertGreater(done["presets"], 100)
            self.assertEqual(TaskIndex.from_native_root(layout.native).entries,
                             TaskIndex.from_native_root(GENIE).entries)
            record = layout.scan()
            self.assertTrue(record["passed"], record["findings"])
            for path in (layout.native / PKG / "config").glob("*.yaml"):
                self.assertTrue(guard.preset_text_allowed(path.read_text()), path)


if __name__ == "__main__":
    unittest.main()
