"""Checker-derived robot-note clauses (private: imported only without ``robocoliseum.submission_compliance``;
``core/submission_host_guard.HARNESS_PRIVATE``).

The actor-readable modules hold the compliant texts; this module adds what the Genie checkers test.
"""
from __future__ import annotations

from .embodiments.g1 import COMPLIANT_NOTE as _G1_COMPLIANT_NOTE

# embodiments/g1.py: the gripper-centre link is the one the task checks use.
G1_CHECKER_NOTE = _G1_COMPLIANT_NOTE.replace("(gripper_*_center_link)",
                                             "(gripper_*_center_link, the link the task checks use)", 1)
