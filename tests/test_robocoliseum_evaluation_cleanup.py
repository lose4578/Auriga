"""Docker workers cannot be declared stopped from wrapper process exit alone."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from auriga.apps.robocoliseum.cleanup import native_cleanup_projection
from auriga.apps.robocoliseum.native import install_close_audit, write_json
from auriga.apps.robocoliseum.protocol import identity
from auriga.apps.robocoliseum.runner import reconcile_native_container
import test_robocoliseum_evaluation as fixtures


class CleanupProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = fixtures.make_case(self.root)
        self.run = Path(self.case["run_dir"])
        self.private = self.run / "private/native-container"
        self.private.mkdir(parents=True)
        self.wrapper = {"started": True, "process_exited": True, "pid": 999, "forced": False, "exit_code": 0}
        self.owner = {"version": 1, "case_id": self.case["case_id"], "condition": self.case["condition"],
            "run_dir": str(self.run), "container_id": "a"*64,
            "name": "auriga-rc-" + hashlib.sha256(str(self.run).encode()).hexdigest()[:24],
            "host_pid": 123, "host_start_ticks": 456}
        self.container = {"case_id": self.case["case_id"], "condition": self.case["condition"],
            "run_dir": str(self.run), "container_id": "a"*64, "Status": "exited", "Running": False,
            "ExitCode": 0, "OOMKilled": False, "FinishedAt": "2026-11-06T12:00:00Z",
            "state_inspected": True, "container_removed": True, "forced_termination": False}
        self.close = {"case_id": self.case["case_id"], "condition": self.case["condition"],
            "identity": identity(self.case), "container_id": "a"*64, "native_close_acknowledged": True, "close_returned": True}
        self.app = {"identity": identity(self.case), "application_returned": True, "exit_code": 0,
                    "case_id": self.case["case_id"], "condition": self.case["condition"], "container_id": "a"*64}

    def save(self):
        for path, value in ((self.private/"identity.json", self.owner), (self.private/"cleanup.json", self.container),
                            (self.run/"native-close.json", self.close), (self.run/"native-application-exit.json", self.app)):
            write_json(path, value)

    def result(self):
        return native_cleanup_projection(self.case, self.run, self.wrapper)

    def test_exited_wrapper_without_container_receipt_remains_quarantined(self):
        result = self.result()
        self.assertFalse(result["process_exit_confirmed"])
        self.assertNotIn("pid", result)
        self.assertIsNone(result["native_close_acknowledged"])

    def test_real_owned_container_and_close_receipts_confirm_cleanup(self):
        self.save()
        result = self.result()
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["process_exit_confirmed"])
        self.assertTrue(result["native_close_acknowledged"])
        self.assertEqual((result["pid"], result["start_ticks"]), (123, 456))

    def test_running_container_never_uses_wrapper_pid_as_exit_evidence(self):
        self.container.update(Running=True, Status="running", FinishedAt="0001-01-01T00:00:00Z")
        self.owner.pop("host_pid")
        self.owner.pop("host_start_ticks")
        self.save()
        result = self.result()
        self.assertFalse(result["process_exit_confirmed"])
        self.assertNotIn("pid", result)

    def test_foreign_container_or_case_cannot_confirm_current_worker(self):
        for key, value in (("container_id", "b"*64), ("case_id", "foreign"), ("condition", "other")):
            old = self.container[key]
            self.container[key] = value
            self.save()
            self.assertFalse(self.result()["process_exit_confirmed"])
            self.container[key] = old

    def test_stopped_container_without_native_close_is_not_normal_close(self):
        self.save()
        (self.run/"native-close.json").unlink()
        result = self.result()
        self.assertTrue(result["process_exit_confirmed"])
        self.assertIsNone(result["native_close_acknowledged"])
        self.assertEqual(result["status"], "unknown")

    def test_close_receipt_for_another_container_cannot_acknowledge_current_close(self):
        self.close["container_id"] = "b"*64
        self.save()
        result = self.result()
        self.assertTrue(result["process_exit_confirmed"])
        self.assertIsNone(result["native_close_acknowledged"])

    def test_forced_container_exit_preserves_stop_but_not_close_success(self):
        self.container.update(forced_termination=True, ExitCode=137)
        self.save()
        result = self.result()
        self.assertTrue(result["process_exit_confirmed"])
        self.assertEqual(result["status"], "forced_termination")
        self.assertIsNone(result["native_close_acknowledged"])

    def test_never_launched_is_separate_from_missing_container_evidence(self):
        result = native_cleanup_projection(self.case, self.run, {"started": False})
        self.assertTrue(result["process_exit_confirmed"])
        self.assertEqual(result["status"], "not_started")

    def test_segfault_after_native_close_preserves_ack_but_fails_cleanup(self):
        self.container["ExitCode"] = 139
        self.wrapper["exit_code"] = 139
        self.save()
        result = self.result()
        self.assertTrue(result["process_exit_confirmed"])
        self.assertTrue(result["native_close_acknowledged"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reason"], "native_process_nonzero_exit")
        self.assertEqual((result["container_exit_code"], result["wrapper_exit_code"]), (139, 139))

    def framework_marker(self):
        self.close.update(version=2, status="framework_shutdown_requested", completion_kind="sdk_framework_release",
            framework_release_called=True, framework_release_thread_matches=True, graceful_cleanup_requested=True,
            skip_cleanup=False, close_returned=False, native_close_acknowledged=None)

    def test_sdk_release_checkpoint_and_clean_container_exit_acknowledge_native_path(self):
        self.framework_marker()
        self.save()
        (self.run/"native-application-exit.json").unlink()
        result = self.result()
        self.assertTrue(result["native_close_acknowledged"])
        self.assertEqual(result["status"], "completed")
        self.assertIsNone(result["plugin_teardown_verified"])
        self.assertEqual(result["native_close_acknowledgment_source"], "sdk_framework_release_and_container_exit")

    def test_legacy_closing_and_clean_exit_does_not_invent_a_checkpoint(self):
        self.close.update(version=1, status="closing", close_returned=False, native_close_acknowledged=None)
        self.save()
        (self.run/"native-application-exit.json").unlink()
        self.assertIsNone(self.result()["native_close_acknowledged"])

    def test_skipped_cleanup_other_thread_failed_release_and_nonzero_exit_are_not_acknowledged(self):
        for changes in ({"skip_cleanup": True}, {"framework_release_thread_matches": False}, {"status": "failed"},
                        {"framework_release_called": False}):
            with self.subTest(changes=changes):
                self.framework_marker()
                self.close.update(changes)
                self.save()
                self.assertIsNone(self.result()["native_close_acknowledged"])
        self.framework_marker()
        self.container["ExitCode"] = 139
        self.save()
        self.assertIsNone(self.result()["native_close_acknowledged"])
        self.assertEqual(self.result()["status"], "failed")


class FakeDocker:
    """Scripted docker CLI: each call pops the next reply; a reply may be an exception."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, args, timeout_s):
        self.calls.append((args[0], timeout_s))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def missing(stderr="Error: No such container: fixture"):
    return subprocess.CompletedProcess([], 1, "[]", stderr)


class ContainerReconcileTests(unittest.TestCase):
    """A wrapper that exited before identity.json may prove only absent or never-started containers."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.case = fixtures.make_case(Path(self.temporary.name))
        self.run = Path(self.case["run_dir"]).resolve()
        self.private = self.run / "private/native-container"
        self.private.mkdir(parents=True)
        self.name = "auriga-rc-" + hashlib.sha256(str(self.run).encode()).hexdigest()[:24]
        # A timed-out docker create leaves a nonzero wrapper exit.
        self.wrapper = {"started": True, "process_exited": True, "process_group_exited": True,
                        "pid": 999, "forced": False, "exit_code": 1}

    def inspected(self, status="created", started="0001-01-01T00:00:00Z", running=False, pid=0, home=None):
        row = {"Id": "b"*64, "Name": "/" + self.name,
               "State": {"Status": status, "Running": running, "Pid": pid, "StartedAt": started,
                         "FinishedAt": "0001-01-01T00:00:00Z"},
               "Config": {"Env": ["HOME=" + str(home or self.private / "home"), "ACCEPT_EULA=Y"]}}
        return subprocess.CompletedProcess([], 0, json.dumps([row]), "")

    def reconcile(self, docker):
        return reconcile_native_container(self.case, self.run, self.wrapper, docker=docker)

    def projection(self):
        return native_cleanup_projection(self.case, self.run, self.wrapper)

    def assert_never_started(self, outcome):
        record = json.loads((self.private / "reconcile.json").read_text())
        self.assertEqual({key: record[key] for key in ("case_id", "condition", "run_dir", "name", "outcome")},
                         {"case_id": self.case["case_id"], "condition": self.case["condition"],
                          "run_dir": str(self.run), "name": self.name, "outcome": outcome})
        result = self.projection()
        self.assertTrue(result["process_exit_confirmed"])
        self.assertEqual((result["status"], result["reason"], result["forced_termination"]),
                         ("failed", "native_container_never_started", False))
        self.assertEqual(result["container_reconcile"], outcome)
        self.assertEqual(result["evidence"], ["private/native-container/reconcile.json"])

    def assert_unconfirmed(self):
        self.assertEqual(json.loads((self.private / "reconcile.json").read_text())["outcome"], "unconfirmed")
        result = self.projection()
        self.assertFalse(result["process_exit_confirmed"])
        self.assertEqual(result["reason"], "owned_container_identity_missing_or_mismatched")

    def test_absent_container_confirms_only_this_case_failed(self):
        docker = FakeDocker(missing())
        self.assertEqual(self.reconcile(docker)["outcome"], "absent")
        self.assertEqual(docker.calls, [("inspect", 15)])
        self.assert_never_started("absent")

    def test_created_never_started_container_is_removed_and_confirmed(self):
        docker = FakeDocker(self.inspected(), subprocess.CompletedProcess([], 0, "b"*64, ""), missing())
        record = self.reconcile(docker)
        self.assertEqual(docker.calls, [("inspect", 15), ("rm", 15), ("inspect", 15)])
        self.assertEqual(record["container_id"], "b"*64)
        self.assert_never_started("created_removed")

    def test_unconfirmed_removal_keeps_the_gate_closed(self):
        for replies in ((subprocess.CompletedProcess([], 1, "", "Error: cannot remove"),),
                        (subprocess.TimeoutExpired("docker", 15),),
                        (subprocess.CompletedProcess([], 0, "", ""), self.inspected())):
            with self.subTest(replies=replies):
                self.reconcile(FakeDocker(self.inspected(), *replies))
                self.assert_unconfirmed()

    def test_started_foreign_or_unreadable_container_is_never_removed(self):
        for reply in (self.inspected(status="running", running=True, pid=77, started="2026-11-08T00:00:00Z"),
                      self.inspected(status="paused", running=True, pid=77, started="2026-11-08T00:00:00Z"),
                      self.inspected(status="restarting", running=True, pid=77, started="2026-11-08T00:00:00Z"),
                      self.inspected(status="exited", started="2026-11-08T00:00:00Z"),
                      self.inspected(home="/elsewhere/home"),
                      subprocess.CompletedProcess([], 0, "not json", ""),
                      missing("Cannot connect to the Docker daemon"),
                      subprocess.TimeoutExpired("docker", 15), OSError("no docker")):
            with self.subTest(reply=reply):
                docker = FakeDocker(reply)
                self.reconcile(docker)
                self.assertEqual([call[0] for call in docker.calls], ["inspect"])
                self.assert_unconfirmed()

    def test_reconcile_runs_only_after_wrapper_exit_without_owned_identity(self):
        for wrapper in ({**self.wrapper, "process_exited": False}, {**self.wrapper, "process_group_exited": False},
                        {"started": False, "process_exited": None, "forced": False}):
            with self.subTest(wrapper=wrapper):
                docker = FakeDocker()
                self.assertIsNone(reconcile_native_container(self.case, self.run, wrapper, docker=docker))
                self.assertEqual(docker.calls, [])
        write_json(self.private / "identity.json", {"case_id": self.case["case_id"], "condition": self.case["condition"],
                   "run_dir": str(self.run), "container_id": "a"*64, "name": self.name})
        docker = FakeDocker()
        self.assertIsNone(self.reconcile(docker))
        self.assertEqual(docker.calls, [])
        self.assertFalse((self.private / "reconcile.json").exists())
        # A present but mismatched identity is never reconciled either.
        write_json(self.private / "identity.json", {"case_id": "other"})
        docker = FakeDocker()
        self.assertIsNone(self.reconcile(docker))
        self.assertEqual(docker.calls, [])
        self.assertFalse((self.private / "reconcile.json").exists())

    def test_reconcile_evidence_must_bind_this_case_and_a_missing_identity(self):
        self.reconcile(FakeDocker(missing()))
        record = json.loads((self.private / "reconcile.json").read_text())
        for key, value in (("case_id", "other"), ("run_dir", "/elsewhere"), ("name", "auriga-rc-other"),
                           ("outcome", "unconfirmed")):
            with self.subTest(key=key):
                write_json(self.private / "reconcile.json", {**record, key: value})
                self.assertFalse(self.projection()["process_exit_confirmed"])
        write_json(self.private / "reconcile.json", record)
        self.assertFalse(native_cleanup_projection(self.case, self.run, {**self.wrapper, "process_exited": False})["process_exit_confirmed"])
        # A present but mismatched identity names some other container; it is never reconciled away.
        write_json(self.private / "identity.json", {"case_id": "other"})
        self.assertEqual(self.projection()["reason"], "owned_container_identity_missing_or_mismatched")
        self.assertFalse(self.projection()["process_exit_confirmed"])


class NativeCloseAuditTests(unittest.TestCase):
    def test_normal_close_return_is_preserved_and_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = fixtures.make_case(root)
            calls = []
            class App:
                def close(self, value=None):
                    calls.append(value)
                    return "native-result"
            install_close_audit(SimpleNamespace(SimulationApp=App), case, root)
            self.assertEqual(App().close("unchanged"), "native-result")
            self.assertEqual(calls, ["unchanged"])
            self.assertTrue(json.loads((root/"native-close.json").read_text())["native_close_acknowledged"])

    def test_failed_receipt_delivery_cannot_prevent_native_close(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            class App:
                def close(self):
                    calls.append("closed")
            install_close_audit(SimpleNamespace(SimulationApp=App), fixtures.make_case(root), root)
            with patch("auriga.apps.robocoliseum.native.write_json", side_effect=OSError("disk full")):
                App().close()
            self.assertEqual(calls, ["closed"])

    def test_system_exit_zero_does_not_impersonate_returned_close(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            class App:
                def close(self):
                    raise SystemExit(0)
            install_close_audit(SimpleNamespace(SimulationApp=App), fixtures.make_case(root), root)
            with self.assertRaises(SystemExit):
                App().close()
            receipt = json.loads((root/"native-close.json").read_text())
            self.assertIsNone(receipt["native_close_acknowledged"])
            self.assertFalse(receipt["close_returned"])

    def test_readonly_native_app_proxy_records_before_process_terminating_release(self):
        with tempfile.TemporaryDirectory() as directory:
            # Emulate the fixed IApp ABI's non-returning C++ release in a plain
            # CPU subprocess; no Isaac import, GPU or simulator is involved.
            script = '''import os,sys
from pathlib import Path
from types import SimpleNamespace
from auriga.apps.robocoliseum.native import install_close_audit
from test_robocoliseum_evaluation import make_case
root=Path(sys.argv[1])
class NativeApp:
    __slots__=()
    def print_and_log(self,value): return value
    def shutdown_and_release_framework(self): os._exit(0)
class SimulationApp:
    def __init__(self): self._app=NativeApp()
    def close(self,wait_for_replicator=True,skip_cleanup=False):
        assert self._app.print_and_log('forwarded')=='forwarded'
        self._app.shutdown_and_release_framework()
install_close_audit(SimpleNamespace(SimulationApp=SimulationApp),make_case(root),root)
SimulationApp().close()
raise RuntimeError('native release unexpectedly returned')
'''
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(Path(__file__).parent)
            result = subprocess.run([sys.executable, "-c", script, directory], env=environment, check=False)
            self.assertEqual(result.returncode, 0)
            receipt = json.loads((Path(directory)/"native-close.json").read_text())
            self.assertEqual(receipt["completion_kind"], "sdk_framework_release")
            self.assertTrue(receipt["framework_release_thread_matches"])
            self.assertFalse(receipt["close_returned"])
            self.assertTrue(receipt["graceful_cleanup_requested"])

    def test_release_exception_and_other_thread_do_not_leave_success_marker(self):
        import threading
        for other_thread in (False, True):
            with self.subTest(other_thread=other_thread), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                class NativeApp:
                    __slots__ = ()
                    def shutdown_and_release_framework(self):
                        if not other_thread:
                            raise RuntimeError("release failed")
                class App:
                    def __init__(self): self._app = NativeApp()
                    def close(self, wait_for_replicator=True, skip_cleanup=False):
                        if other_thread:
                            thread = threading.Thread(target=self._app.shutdown_and_release_framework)
                            thread.start()
                            thread.join()
                            raise SystemExit(0)
                        self._app.shutdown_and_release_framework()
                install_close_audit(SimpleNamespace(SimulationApp=App), fixtures.make_case(root), root)
                app, original = App(), None
                original = app._app
                with self.assertRaises(SystemExit if other_thread else RuntimeError):
                    app.close()
                self.assertIs(app._app, original)
                receipt = json.loads((root/"native-close.json").read_text())
                self.assertNotEqual(receipt["status"], "framework_shutdown_requested")
                if other_thread:
                    self.assertFalse(receipt["framework_release_called"])


if __name__ == "__main__":
    unittest.main()
