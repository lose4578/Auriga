"""Shared JSONL worker dispatch: the generic read-only query operation and its explicit refusals.

A real serve_worker subprocess answers the real RobotProcess owner; no simulator is involved.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

from auriga.robot.backends.robodojo.robot_process import RobotProcess

ROOT = Path(__file__).resolve().parents[1]
WORKER = '''
import json, sys
from auriga.robot.backends.robodojo.worker_protocol import WIRE_PREFIX, serve_worker


class Adapter:
    def __init__(self, arguments):
        self.queries = []

    def capabilities(self):
        return {"backend_queries": ["echo"]}

    def close(self, progress):
        progress({"phase": "environment_closed"})


class QueryAdapter(Adapter):
    def query(self, name, args):
        if name != "echo":
            raise ValueError("backend_query_unavailable:" + name)
        self.queries.append(name)
        return {"name": name, "args": args, "answered": len(self.queries)}


adapter = QueryAdapter if sys.argv[1] == "query" else Adapter
serve_worker(adapter, None, lambda value: print(WIRE_PREFIX + json.dumps(value, allow_nan=False), flush=True))
'''


class WorkerQueryOperationTests(unittest.TestCase):
    def worker(self, directory, kind):
        robot = RobotProcess(directory)
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))))
        self.assertEqual(robot.start_process([sys.executable, "-u", "-c", WORKER, kind], cwd=directory,
                                             environment=environment), {"backend_queries": ["echo"]})
        self.addCleanup(robot.close)
        return robot

    def test_query_reaches_the_adapter_on_its_own_thread_with_name_and_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = self.worker(directory, "query")
            self.assertEqual(robot._request("query", {"name": "echo", "args": {"z_min": 0.8}}),
                             {"name": "echo", "args": {"z_min": 0.8}, "answered": 1})
            self.assertEqual(robot._request("query", {"name": "echo"}), {"name": "echo", "args": None, "answered": 2})
            # A refused query is an ordinary typed error reply: the worker stays healthy.
            with self.assertRaisesRegex(RuntimeError, "^ValueError: backend_query_unavailable:other$"):
                robot._request("query", {"name": "other", "args": {}})
            self.assertIsNone(robot.failure)
            report = robot.close()
            self.assertTrue(report["native_close_acknowledged"] and report["process_exit_confirmed"]
                            and report["reader_exit_confirmed"])

    def test_adapter_without_the_port_and_malformed_requests_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = self.worker(directory, "plain")
            with self.assertRaisesRegex(RuntimeError, "^ValueError: backend_query_unsupported$"):
                robot._request("query", {"name": "echo", "args": {}})
            robot = self.worker(Path(directory) / "second", "query")
            for payload in (None, {"args": {}}, {"name": 3}):
                with self.subTest(payload=payload), \
                        self.assertRaisesRegex(RuntimeError, "^ValueError: invalid_backend_query_request$"):
                    robot._request("query", payload)
            self.assertIsNone(robot.failure)


if __name__ == "__main__":
    unittest.main()
