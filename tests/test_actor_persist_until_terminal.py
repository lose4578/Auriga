"""features.persist_until_terminal (iteration 2, F3): the first idle final of a plateau is not counted and its
continuation carries a fixed nudge without score or progress; the idle limit is 5, the recovery limit stays 6."""
import asyncio
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from auriga.core.config import Config, ConfigError
from auriga.cortex.supervision.actor_stall import (
    ACTOR_PROGRESS_IDLE_LIMIT, ACTOR_PROGRESS_REASON, ACTOR_PROGRESS_RECOVERY_LIMIT, PERSIST_IDLE_LIMIT, PERSIST_NUDGE,
    ActorProgressTracker,
)
from auriga.apps.evaluation.episode import wait_benchmark
from auriga.core.storage.store import Store


def observe(tracker, turn, **changes):
    values = dict(thread_id="thread", turn_id=f"turn-{turn}", episode_id="episode", native_action_count=606,
                  activity=())
    values.update(changes)
    return tracker.observe(**values)


class TrackerTests(unittest.TestCase):
    def test_off_is_the_previous_tracker(self):
        off, default = ActorProgressTracker(), ActorProgressTracker(persist=None)
        for index in range(ACTOR_PROGRESS_IDLE_LIMIT + 1):
            a, b = observe(off, index), observe(default, index)
            self.assertEqual(a, b)
            self.assertNotIn("persist_nudge", a)
        self.assertTrue(a["triggered"])
        self.assertEqual(a["idle_count"], ACTOR_PROGRESS_IDLE_LIMIT)

    def test_first_idle_final_is_a_nudge_then_five_count(self):
        tracker = ActorProgressTracker(persist="v1")
        first = observe(tracker, 0)
        self.assertTrue(first["baseline"])
        self.assertFalse(first["persist_nudge"])
        nudge = observe(tracker, 1)
        self.assertTrue(nudge["persist_nudge"])
        self.assertEqual(nudge["idle_count"], 0)
        self.assertFalse(nudge["triggered"])
        for index in range(1, PERSIST_IDLE_LIMIT + 1):
            result = observe(tracker, index + 1)
            self.assertFalse(result["persist_nudge"])
            self.assertEqual(result["idle_count"], index)
            self.assertEqual(result["idle_limit"], PERSIST_IDLE_LIMIT)
            self.assertEqual(result["triggered"], index == PERSIST_IDLE_LIMIT)
        # The hard recovery limit is unchanged and reached at the same final.
        self.assertEqual(result["count"], ACTOR_PROGRESS_RECOVERY_LIMIT)

    def test_native_progress_resets_the_nudge(self):
        tracker = ActorProgressTracker(persist="v1")
        observe(tracker, 0)
        self.assertTrue(observe(tracker, 1)["persist_nudge"])
        self.assertEqual(observe(tracker, 2)["idle_count"], 1)
        progressed = observe(tracker, 3, native_action_count=700)
        self.assertTrue(progressed["baseline"])
        self.assertEqual(progressed["idle_count"], 0)
        again = observe(tracker, 4, native_action_count=700)
        self.assertTrue(again["persist_nudge"])
        self.assertEqual(again["idle_count"], 0)

    def test_evidence_policy_also_uses_the_persist_limit(self):
        tracker = ActorProgressTracker(evidence_aware=True, persist="v1")
        evidence = dict(version="recovery-evidence-v1", status="available", native_action_count=606, activity=[],
                        candidates=[])
        observe(tracker, 0, evidence=evidence)
        self.assertTrue(observe(tracker, 1, evidence=evidence)["persist_nudge"])
        results = [observe(tracker, index, evidence=evidence) for index in range(2, 7)]
        self.assertEqual([item["triggered"] for item in results], [False] * 4 + [True])

    def test_nudge_has_no_score_progress_budget_or_number(self):
        self.assertIsNone(re.search(r"\d", PERSIST_NUDGE))
        for word in ("分", "进度", "预算", "步数", "检查器", "score", "progress", "budget", "step", "checker"):
            self.assertNotIn(word, PERSIST_NUDGE)
        self.assertIn("episode 仍在运行", PERSIST_NUDGE)

    def test_config(self):
        self.assertEqual(Config().features.persist_until_terminal, "off")
        self.assertEqual(Config.from_dict({"features": {"persist_until_terminal": "v1"}}).features
                         .persist_until_terminal, "v1")
        with self.assertRaisesRegex(ConfigError, "persist_until_terminal_requires_bounded_continuation"):
            Config.from_dict({"features": {"persist_until_terminal": "v1", "bounded_continuation": False}})
        with self.assertRaises(Exception):
            Config.from_dict({"features": {"persist_until_terminal": "v2"}})


class BenchmarkLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temporary.name), dict(run_id="persist", episode_id="e", env_instance_id="env",
                                                          env_generation=1))
        done = threading.Event()
        done.set()
        self.session = SimpleNamespace(state="completed", turn_done=done, turn_id="t1", thread_id="thread",
            model_limit_reached=threading.Event(), model_proxy=SimpleNamespace(limit_notified=False, request_count=1),
            completed_final_answer=Mock(side_effect=AssertionError("bounded policy must not parse prose")))
        self.harness = SimpleNamespace(episode_done=threading.Event(), episode_terminal=None, accepting=True,
            native_action_count=606, started_at=time.monotonic(), last_native_progress_at=time.monotonic(),
            active_action=None)
        self.workbench = SimpleNamespace(session=self.session, harness=self.harness, completion_guidance="none",
            store=self.store, config=SimpleNamespace(features=SimpleNamespace(bounded_continuation=True,
                                                                              persist_until_terminal="v1")),
            identity=dict(episode_id="e"), current_unknown_actions=lambda: False, has_active_programs=lambda: False,
            control_lock=asyncio.Lock())

    def tearDown(self):
        self.store.close()
        self.temporary.cleanup()

    def next_turn(self, prompt):
        self.session.turn_id = f"t{self.session.run_turn.call_count + 1}"
        self.session.model_proxy.request_count += 1
        self.assertLess(self.session.run_turn.call_count, 20)

    async def test_one_nudge_then_five_counted_finals(self):
        self.session.run_turn = Mock(side_effect=self.next_turn)
        self.assertFalse(await asyncio.wait_for(wait_benchmark(self.workbench, asyncio.Event()), 3))
        self.assertEqual(self.harness.wait_stop_reason, ACTOR_PROGRESS_REASON)
        continuations = [x["payload"] for x in self.store.events()
                         if x["type"] == "benchmark.actor_turn_continuation"]
        # baseline + nudge + 4 counted continuations; the 5th counted final stops (off: 3 continuations).
        self.assertEqual(len(continuations), 1 + PERSIST_IDLE_LIMIT)
        self.assertEqual([item["persist_nudge"] for item in continuations], [False, True] + [False] * 4)
        self.assertIn(PERSIST_NUDGE, continuations[1]["prompt"])
        self.assertTrue(all(PERSIST_NUDGE not in item["prompt"] for i, item in enumerate(continuations) if i != 1))

    async def test_off_keeps_three_continuations(self):
        self.workbench.config.features.persist_until_terminal = "off"
        self.session.run_turn = Mock(side_effect=self.next_turn)
        self.assertFalse(await asyncio.wait_for(wait_benchmark(self.workbench, asyncio.Event()), 3))
        continuations = [x["payload"] for x in self.store.events()
                         if x["type"] == "benchmark.actor_turn_continuation"]
        self.assertEqual(len(continuations), ACTOR_PROGRESS_IDLE_LIMIT)
        self.assertTrue(all("persist_nudge" not in item for item in continuations))


if __name__ == "__main__":
    unittest.main()
