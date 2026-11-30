"""Backend-declared retryable native failures: one path for GPU OOM and backend-specific signatures.

Real RobotProcess IPC against small JSONL fake workers (file-backed stderr, no simulator), and the real turn
supervisor; the declared failure text is fixed and never quotes native logs.
"""
import asyncio
import os
import re
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace

from auriga.robot.backends.robodojo.robot_process import (GPU_OOM, GPU_OOM_FAILURE, NativeFailure, RobotProcess,
                                                           declared_native_failure)
from auriga.runtime.supervision import robot_native_failure, wait_turn

FIXTURE_FAILURE = "robot_fixture_corrupted: fixture native failure; robot status unknown; do not replay action"
FIXTURE_LINE = re.compile(r"^(?:RuntimeError: )?robot_fixture_corrupted:")
FIXTURE = NativeFailure("robot_fixture_corrupted:", FIXTURE_FAILURE,
                        lambda line: "robot_fixture_corrupted:" if FIXTURE_LINE.match(line.strip()) else None,
                        FIXTURE_LINE)
WORKER = '''import json, sys
mode = sys.argv[1]
for line in sys.stdin:
    request = json.loads(line)
    if request['op'] in ('ready', 'close'):
        print('AURIGA_JSON ' + json.dumps({'id': request['id'], 'result': {'ready': True}}), flush=True)
        if request['op'] == 'close':
            break
    elif mode == 'log':
        print('recovered: robot_fixture_corrupted: first read /private/asset.xml', file=sys.stderr, flush=True)
        print('robot_fixture_corrupted: persistent /private/asset.xml', file=sys.stderr, flush=True)
    elif mode == 'reply':
        print('AURIGA_JSON ' + json.dumps({'id': request['id'], 'error': 'RuntimeError: robot_fixture_corrupted: /private'}), flush=True)
    else:
        print('AURIGA_JSON ' + json.dumps({'id': request['id'], 'error': 'ValueError: label robot_fixture_corrupted: x'}), flush=True)
'''


class FixtureProcess(RobotProcess):
    native_failures = (GPU_OOM, FIXTURE)


class DeclaredFailureProcessTests(unittest.TestCase):
    def start(self, directory, mode, owner=FixtureProcess):
        robot = owner(directory)
        robot.start_process([sys.executable, "-u", "-c", WORKER, mode], cwd=directory, environment=os.environ.copy())
        self.addCleanup(robot.close)
        return robot

    def test_declared_log_signature_fails_the_robot_with_the_fixed_text(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = self.start(directory, "log")
            with self.assertRaisesRegex(RuntimeError, "^robot_fixture_corrupted: .*do not replay action$") as raised:
                robot._request("observe", timeout=5)
            self.assertNotIn("/private", str(raised.exception))
            self.assertIs(robot.native_failure(), FIXTURE)
            with self.assertRaisesRegex(RuntimeError, "^robot_fixture_corrupted:"):
                robot._request("observe", timeout=5)
            self.assertEqual(robot.pending, {})

    def test_exception_shaped_reply_is_evidence_but_quoted_text_is_not(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = self.start(directory, "reply")
            with self.assertRaisesRegex(RuntimeError, "^robot_fixture_corrupted: fixture native failure"):
                robot._request("observe", timeout=5)
            self.assertEqual(robot.failure, FIXTURE_FAILURE)
        with tempfile.TemporaryDirectory() as directory:
            robot = self.start(directory, "quoted")
            with self.assertRaisesRegex(RuntimeError, "^ValueError: label robot_fixture_corrupted: x$"):
                robot._request("observe", timeout=5)
            self.assertIsNone(robot.failure)
            self.assertIsNone(robot.native_failure())

    def test_undeclared_signature_is_an_ordinary_worker_error(self):
        # The default process owner (RoboDojo) declares only GPU OOM: the same reply stays a plain error.
        with tempfile.TemporaryDirectory() as directory:
            robot = self.start(directory, "reply", owner=RobotProcess)
            with self.assertRaisesRegex(RuntimeError, "^RuntimeError: robot_fixture_corrupted: /private$"):
                robot._request("observe", timeout=5)
            self.assertIsNone(robot.failure)


class DeclarationTests(unittest.TestCase):
    def test_lookup_uses_fixed_prefixes_and_defaults_to_gpu_oom(self):
        self.assertIs(declared_native_failure(GPU_OOM_FAILURE), GPU_OOM)
        self.assertIsNone(declared_native_failure(FIXTURE_FAILURE))
        self.assertIs(declared_native_failure(FIXTURE_FAILURE, (GPU_OOM, FIXTURE)), FIXTURE)
        for failure in (None, 7, "robot worker disconnected (exit=1)", "note robot_gpu_out_of_memory: quoted"):
            self.assertIsNone(declared_native_failure(failure, (GPU_OOM, FIXTURE)))
        self.assertIs(declared_native_failure(GPU_OOM_FAILURE, object()), GPU_OOM)  # malformed declaration
        self.assertEqual((GPU_OOM.reason, FIXTURE.reason), ("robot_gpu_out_of_memory", "robot_fixture_corrupted"))

    def test_evidence_rules(self):
        self.assertEqual(GPU_OOM.evidence("summary robot_gpu_out_of_memory: x"), "robot_gpu_out_of_memory:")
        self.assertEqual(GPU_OOM.evidence("CUDA error: out of memory"), "CUDA error: out of memory")
        self.assertEqual(FIXTURE.evidence(FIXTURE_FAILURE), "robot_fixture_corrupted:")
        self.assertEqual(FIXTURE.evidence("RuntimeError: robot_fixture_corrupted: y\n"), "robot_fixture_corrupted:")
        self.assertIsNone(FIXTURE.evidence("recovered: robot_fixture_corrupted: first read"))


class SupervisorTests(unittest.TestCase):
    def wait(self, robot):
        harness = SimpleNamespace(robot=robot, episode_done=threading.Event(), started_at=0.0)
        session = SimpleNamespace(turn_done=threading.Event())
        self.assertFalse(asyncio.run(wait_turn(session, asyncio.Event(), harness=harness)))
        return harness.wait_stop_reason

    def test_declared_failure_stops_the_turn_with_its_reason(self):
        self.assertEqual(self.wait(SimpleNamespace(failure=GPU_OOM_FAILURE)), "robot_gpu_out_of_memory")
        robot = SimpleNamespace(failure=FIXTURE_FAILURE, native_failures=(GPU_OOM, FIXTURE))
        self.assertIs(robot_native_failure(SimpleNamespace(robot=robot)), FIXTURE)
        self.assertEqual(self.wait(robot), "robot_fixture_corrupted")

    def test_undeclared_failures_are_not_retryable_infrastructure(self):
        for robot in (SimpleNamespace(failure=FIXTURE_FAILURE), SimpleNamespace(failure="robot worker disconnected"),
                      SimpleNamespace(), None):
            self.assertIsNone(robot_native_failure(SimpleNamespace(robot=robot)))


if __name__ == "__main__":
    unittest.main()
