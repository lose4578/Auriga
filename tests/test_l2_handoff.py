import tempfile
import unittest
from pathlib import Path

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.runtime.policy.l2_handoff import L2HandoffLock
from auriga.runtime.tools.builtins import create_registry


class L2HandoffTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(root)
        self.identity = dict(run_id="run", episode_id="ep", env_instance_id="env", env_generation=1)
        self.store = Store(self.directory, self.identity)
        self.addCleanup(self.store.close)
        self.lock = L2HandoffLock(self.store, self.identity)
        self.goals = ["Pick up the cup.", "Open the drawer."]
        self.lock.save_catalog(self.lock.proposed_catalog(self.goals))

    def test_ownership_survives_reentry_replan_and_reopen(self):
        self.lock.take_over("L2-1", "delegate-a", 2, 0.44, 0.852)
        self.lock.require_atom("L2-2")
        self.lock.take_over("L2-2", "delegate-b", 1, 0.23, 0.852)
        with self.assertRaisesRegex(ValueError, "catalog_is_fixed"):
            self.lock.proposed_catalog(self.goals[::-1])
        with self.assertRaisesRegex(ValueError, "duplicate_l2"):
            self.lock.proposed_catalog([self.goals[0], "pick UP the cup"])
        self.lock.save_catalog(self.lock.proposed_catalog(self.goals))
        reopened_store = Store(self.directory, self.identity)
        self.addCleanup(reopened_store.close)
        reopened = L2HandoffLock(reopened_store, self.identity)
        for identifier in ("L2-1", "L2-2"):
            with self.assertRaisesRegex(ValueError, "atom_l2_handed_back"):
                reopened.require_atom(identifier)
        with self.assertRaisesRegex(ValueError, "atom_l2_handed_back"):
            reopened.bind(dict(l2_id="L2-1", sub_task="Lift the mug."), "sub_task")
        next_episode = L2HandoffLock(reopened_store, {**self.identity, "episode_id": "next"})
        self.assertFalse(next_episode.catalog())
        next_episode.save_catalog(next_episode.proposed_catalog(self.goals))
        next_episode.require_atom("L2-1")

    def test_binding_and_config(self):
        settings = Config.from_dict({"wall_oss": {"adapter": "atom", "atom_mc_min_probability": 0.852}})
        self.assertTrue(L2HandoffLock.enabled(settings.wall_oss))
        off = settings.with_overrides({"wall_oss": {"atom_mc_l2_id_lock": False}})
        self.assertFalse(L2HandoffLock.enabled(off.wall_oss))
        self.assertFalse(L2HandoffLock.enabled(Config().wall_oss))
        self.assertEqual(self.lock.bind({"l2_id": "L2-2"}, "sub_task")["sub_task"], self.goals[1])
        for args, error in [({}, "unknown_l2_id"), ({"l2_id": "new"}, "unknown_l2_id"),
                            ({"l2_id": "L2-2", "sub_task": self.goals[0]}, "l2_goal_mismatch")]:
            with self.assertRaisesRegex(ValueError, error):
                self.lock.bind(args, "sub_task")

    def test_actor_contract_switches_with_the_config(self):
        config = Config.load(Path(__file__).resolve().parents[1] / "configs/atom-70k-judge8000.json")
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                registry = create_registry(runtime=config.with_overrides({"wall_oss": {"atom_mc_l2_id_lock": enabled}}))
                delegate = registry.spec("robot_policy_delegate", role="actor").definition["inputSchema"]
                plan = registry.spec("task_plan", role="actor").definition["inputSchema"]
                self.assertEqual("l2_id" in delegate["required"], enabled)
                self.assertEqual("sub_task" in delegate["required"], not enabled)
                self.assertEqual("l2_subtasks" in plan["properties"], enabled)
