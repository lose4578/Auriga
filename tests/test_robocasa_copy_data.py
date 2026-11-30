"""motion.copy_data: mj_copyData where the MuJoCo bindings have it, a field-by-field copy where they do not.

The official RoboCasa stack pins MuJoCo 3.3.1, whose Python bindings have no mj_copyData; the kinematics' scratch data
is then filled array by array (state, derived kinematics, Jacobian inputs) plus the time. CPU only, fake bindings.
"""
import types
import unittest

import numpy as np

from auriga.robot.backends.robocasa import motion


class FakeData:
    def __init__(self, nq=3, nsite=2):
        self.qpos = np.zeros(nq)
        self.qvel = np.zeros(nq)
        self.site_xpos = np.zeros((nsite, 3))
        self.subtree_com = np.zeros((nsite, 3))
        self.time = 0.0
        self.label = "not an array"

    def method(self):
        return None


class CopyDataTests(unittest.TestCase):
    def test_bindings_with_mj_copydata_call_it(self):
        calls = []
        mj = types.SimpleNamespace(mj_copyData=lambda dst, model, src: calls.append((dst, model, src)))
        dst, src = FakeData(), FakeData()
        motion.copy_data(mj, dst, "model", src)
        self.assertEqual(calls, [(dst, "model", src)])

    def test_bindings_without_mj_copydata_copy_every_array_and_the_time(self):
        mj = types.SimpleNamespace()
        src, dst = FakeData(), FakeData()
        src.qpos[:] = [0.1, 0.2, 0.3]
        src.qvel[:] = [1.0, 2.0, 3.0]
        src.site_xpos[:] = [[1, 2, 3], [4, 5, 6]]
        src.subtree_com[:] = 7.0
        src.time = 1.25
        before = dst.qpos
        motion.copy_data(mj, dst, None, src)
        for name in ("qpos", "qvel", "site_xpos", "subtree_com"):
            np.testing.assert_array_equal(getattr(dst, name), getattr(src, name))
        self.assertIs(dst.qpos, before)                    # copied in place: views onto the scratch data stay valid
        self.assertEqual(dst.time, 1.25)
        self.assertEqual(dst.label, "not an array")
        src.qpos[0] = 9.0
        self.assertEqual(dst.qpos[0], 0.1)                 # a copy, not an alias


if __name__ == "__main__":
    unittest.main()
