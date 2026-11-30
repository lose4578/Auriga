"""Native-row economy (``robocoliseum.step_economy``, default 'off'; iteration 2, F4).

Two parts, one switch:

* **Text** (:data:`TEXT`, appended to the execution contract): one generic preference to spend fewer native rows.
  It names no number, limit, budget, stage or checker fact (``core/submission_compliance.py``); the owner reviewed
  the wording (2026-11-26).
* **Mechanics** (chunk dispatch only, :func:`settle_parts`): the settle allowance a robot_action requests with
  ``max_settle_rows`` is sent in up to ``step_economy_settle_parts`` consecutive hold chunks instead of one, and
  the remaining chunks are not sent once the final request targets have arrived within the action's own
  ``joint_tolerance_rad`` / ``gripper_tolerance_rad`` (the same arrival test the per-row path applies after every
  row). This is the per-row path's early settle stop at chunk granularity: kinematic tolerances the model chose,
  no hidden threshold. Exception: when ``gripper_tolerance_rad`` is null the arrival test does not look at the
  grippers, so an action whose final gripper target differs from the previous command (or, for the first action,
  from the measured grippers) keeps its whole allowance once settling started, exactly as with economy off: an
  unsent part could be the rows a closing gripper still needs (``settling.economy.early_stop``). Each part sent costs one dispatch, so the split trades at most
  ``step_economy_settle_parts - 1`` extra dispatches for unsent rows; the receipt's ``settling.economy`` reports the
  parts, the rows sent and the rows not sent, and the ``max_settle_rows`` parameter description says so.

  A pure view move (only head or waist targets change) has no settle rows of its own beyond this: with economy on
  its settle allowance stops at the first part whose head/waist targets have arrived. Merging consecutive small
  corrections is not done mechanically: under chunk dispatch the stages of one robot_action already form one chunk,
  and joining separate robot_action calls would delay or rewrite the model's own calls (a hidden black box,
  AGENTS.md); the text asks for combined motions instead.
"""
from __future__ import annotations

TEXT = ("Step economy (a preference): every native control row advances simulation time. Combine approach, grasp "
        "and lift in one robot_action; do not move only to confirm what the current frames already show; do not "
        "return to the initial pose between steps.")

SETTLE_DESCRIPTION_SUFFIX = (" With step economy on, the allowance is sent in up to {parts} consecutive hold chunks "
                             "and the remaining chunks are not sent once the final targets have arrived within the "
                             "tolerances (an action with a new gripper target and gripper_tolerance_rad null keeps "
                             "its whole allowance once settling started, since arrival then cannot see the "
                             "grippers); each chunk sent costs one dispatch, and the receipt's settling.economy "
                             "reports rows sent and not sent.")


def settle_parts(rows, parts):
    """Row counts of the hold chunks that carry a settle allowance of ``rows`` rows split in ``parts`` (int >= 1):
    near-equal, the earlier ones not shorter, every one at least 1 row; ``[]`` for no rows."""
    rows, parts = int(rows), max(1, int(parts))
    if rows <= 0:
        return []
    parts = min(parts, rows)
    size, extra = divmod(rows, parts)
    return [size + (1 if index < extra else 0) for index in range(parts)]
