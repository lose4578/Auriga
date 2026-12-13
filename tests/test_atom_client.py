"""StellarVLA-Atom client session (wall_oss.adapter = atom) against an in-process stand-in of the Atom server.

CPU only. Like test_xpolicylab_client, run it in the isolated policy-client environment (msgpack, msgpack-numpy,
websockets); the dependent checks are skipped where those are absent.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import atom_task_levels

HAVE_DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))

if HAVE_DEPENDENCIES:
    from xpolicylab_fake_server import FakeAtomServer
    from test_xpolicylab_client import STATE, images, write_capture
    from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import AtomSession, XPolicyLabClient
    from auriga.runtime.policy.delegate_policy import XPolicyLabProcessPolicy

NATIVE = "Put the fruits into the basket."
STEP = "Put the red apple into the basket."


class TaskLevelCheck(unittest.TestCase):
    def test_l3_l2_sends_native_task_as_l3_and_the_delegated_command_as_l2(self):
        self.assertEqual(atom_task_levels(STEP, NATIVE, "l3_l2"), (NATIVE, [STEP]))

    def test_l3_l2_sends_only_l3_when_the_command_is_the_native_task_or_it_is_unknown(self):
        self.assertEqual(atom_task_levels(NATIVE, NATIVE, "l3_l2"), (NATIVE, []))
        self.assertEqual(atom_task_levels(" put the fruits into the BASKET ", NATIVE, "l3_l2"),
                         ("put the fruits into the BASKET", []))
        self.assertEqual(atom_task_levels(STEP, None, "l3_l2"), (STEP, []))
        self.assertEqual(atom_task_levels(STEP, "  ", "l3_l2"), (STEP, []))

    def test_l3_sends_the_delegated_command_alone(self):
        self.assertEqual(atom_task_levels(STEP, NATIVE, "l3"), (STEP, []))

    def test_rejects_empty_instruction_and_unknown_mode(self):
        with self.assertRaises(ValueError):
            atom_task_levels(" ", NATIVE, "l3_l2")
        with self.assertRaises(ValueError):
            atom_task_levels(STEP, NATIVE, "l3_l2_l1")


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class AtomSessionCheck(unittest.TestCase):
    def session(self, levels="l3_l2"):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="eval-1", trial_id="trial-1", timeout_s=5.0)
        self.addCleanup(client.close)
        session = AtomSession(client, replan_steps=24, instruction_levels=levels)
        session.reset(task_id="classify_objects", context_key="ctx-1")
        return server, session

    def test_v1_infer_messages_memory_frames_and_task_levels(self):
        server, session = self.session()
        session.add_frames([images(0)["cam_head"]])
        first = session.infer(images(0), STATE, STEP, NATIVE)
        session.add_frames([images(k % 200)["cam_head"] for k in range(1, 25)])
        second = session.infer(images(1), STATE, STEP, NATIVE)
        session.add_frames([images(3)["cam_head"]] * 48)
        third = session.infer(images(2), STATE, STEP, NATIVE)
        self.assertEqual(server.errors, [])
        self.assertEqual([f["message_type"] for f in server.frames], ["hello", "reset", "infer", "infer", "infer"])
        for frame in server.frames[2:]:
            self.assertEqual(set(frame["payload"]), {"observation"})
        obs = server.observations
        self.assertEqual([o["sim_frame"] for o in obs], [0, 24, 72])
        self.assertEqual([o["atom_index"] for o in obs], [0, 0, 0])
        # The client keeps the atom starts itself: the current atom's start is always the last ``atoms`` entry and
        # ``atom_memory_v1.atom_index`` equals ``atom_index``, so the server never appends one.
        self.assertEqual([o["atom_memory_v1"]["atom_index"] for o in obs], [0, 0, 0])
        self.assertEqual([[f["sim_frame"] for f in o["atom_memory_v1"]["recent"]] for o in obs],
                         [[], [0, 4, 8, 12, 16, 20], list(range(12, 72, 4))])
        # The delegation start frame is the one atom: kept and sent back, never a long-term memory frame.
        self.assertEqual([[f["sim_frame"] for f in o["atom_memory_v1"]["atoms"]] for o in obs], [[0], [0], [0]])
        for o in obs:
            self.assertEqual((o["instruction"], o["sub_tasks"]), (NATIVE, [STEP]))
            self.assertNotIn("atom_task", o)
        self.assertEqual((first["chunk_length"], second["sim_frame"], third["memory_frame_ids"]), (32, 24, [0]))
        self.assertEqual(third["task_levels"], dict(l3=NATIVE, l2=[STEP], l1=None))
        # Only the atom frame and the short-term window stay buffered.
        self.assertEqual(min(f for f in session.frames if f > 0), 13)

    def test_chunk_score_uses_the_same_l3_l2_and_l1_as_the_candidate(self):
        server, session = self.session(levels="model_choice")
        levels = dict(global_task=NATIVE, sub_task=STEP, atom={"left": "Grasp the object.", "right": None})
        session.add_frames([images(0)["cam_head"]])
        result = session.infer(images(0), STATE, STEP, NATIVE, levels, mc_remaining_steps=200, mc_prompt="as_sent")
        self.assertEqual(result["q_l2"], 0.75)
        obs = server.observations[-1]
        self.assertEqual((obs["instruction"], obs["sub_tasks"], obs["atom_task"]["left"]),
                         (NATIVE, [STEP], "Grasp the object."))
        self.assertEqual(obs["atom_l2_mc_v1"], {"remaining_steps": 200, "prompt": "as_sent"})

    def test_l3_mode_and_native_delegation_send_no_subtask(self):
        server, session = self.session(levels="l3")
        session.add_frames([images(0)["cam_head"]])
        session.infer(images(0), STATE, STEP, NATIVE)
        self.assertEqual(server.observations[0]["instruction"], STEP)
        self.assertNotIn("sub_tasks", server.observations[0])

    def test_short_chunk_and_bad_memory_reply_are_errors(self):
        server, session = self.session()
        session.replan_steps = 33
        session.add_frames([images(0)["cam_head"]])
        with self.assertRaisesRegex(ValueError, "at_least_33"):
            session.infer(images(0), STATE, STEP, NATIVE)

    def test_mc_requires_current_l2_and_finite_score(self):
        server, session = self.session()
        session.add_frames([images(0)["cam_head"]])
        original = session.client.request
        for invalid in (None, True, float("nan"), float("inf"), -0.01, 1.01):
            def malformed(*args, **kwargs):
                reply = original(*args, **kwargs)
                reply["payload"]["q_l2"] = invalid
                return reply
            session.client.request = malformed
            with self.assertRaisesRegex(ValueError, "invalid_atom_q_l2"):
                session.infer(images(0), STATE, STEP, NATIVE, mc_remaining_steps=12)
        server, delegated_only = self.session(levels="l3")
        delegated_only.add_frames([images(0)["cam_head"]])
        with self.assertRaisesRegex(ValueError, "requires_current_subtask"):
            delegated_only.infer(images(0), STATE, STEP, NATIVE, mc_remaining_steps=12)
        for native in (NATIVE, None, "  "):
            with self.subTest(native=native), self.assertRaisesRegex(ValueError, "requires_current_subtask"):
                session.infer(images(0), STATE, NATIVE, native, mc_remaining_steps=12)

    def test_scored_model_choice_uses_explicit_subtask(self):
        server, session = self.session(levels="model_choice")
        session.add_frames([images(0)["cam_head"]])
        levels = dict(sub_task=STEP)
        prediction = session.infer(images(0), STATE, "rendered task", None, levels, mc_remaining_steps=12)
        obs = server.observations[-1]
        self.assertEqual((obs["instruction"], obs["sub_tasks"], obs["omit_global_task"]), (STEP, [STEP], True))
        self.assertEqual(prediction["task_levels"]["l3"], None)
        with self.assertRaisesRegex(ValueError, "l2_only_prompt"):
            session.infer(images(0), STATE, STEP, NATIVE, dict(levels, atom={"left": "hold"}), mc_remaining_steps=12)


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class AtomBridgeCheck(unittest.TestCase):
    def test_stdio_bridge_with_atom_adapter(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as directory:
            policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5, replan_steps=24,
                                             log_path=Path(directory) / "client.log", adapter="atom",
                                             instruction_levels="l3_l2")
            try:
                self.assertEqual((policy.metadata["policy_adapter"], policy.metadata["instruction_levels"]),
                                 ("Atom", "l3_l2"))
                policy.reset(task_id="classify_objects", context_key="ctx-5")
                first = write_capture(directory, "first", [images()["cam_head"]])
                result = policy.infer([first], STEP, NATIVE, mc_remaining_steps=300)
                self.assertEqual(result["q_l2"], 0.75)
                self.assertEqual(server.observations[-1]["atom_l2_mc_v1"], {"remaining_steps": 300})
                self.assertEqual(server.observations[-1]["instruction"], STEP)
                self.assertEqual(server.observations[-1]["sub_tasks"], [STEP])
                self.assertTrue(server.observations[-1]["omit_global_task"])
                self.assertEqual((result["sim_frame"], result["chunk_length"]), (0, 32))
                chunk = write_capture(directory, "chunk", [images(3)["cam_head"]] * 24)
                result = policy.infer([chunk], STEP, NATIVE)
                self.assertNotIn("q_l2", result)
                self.assertNotIn("atom_l2_mc_v1", server.observations[-1])
                self.assertEqual((result["sim_frame"], result["recent_frame_ids"]), (24, [0, 4, 8, 12, 16, 20]))
                self.assertEqual(server.errors, [])
                self.assertEqual(server.observations[-1]["sub_tasks"], [STEP])
            finally:
                policy.close()


if __name__ == "__main__":
    unittest.main()
