"""Handling and cloth preferences (``robocoliseum.s2_handling_guidance`` / ``s2_cloth_guidance``; default 'off';
iteration 2 dex round 1, 2026-11-27).

Each switch appends one developer-instruction paragraph to the RoboColiseum execution contract, independently of
``s2_manipulation_guidance``. Both are worded as preferences and describe physics and manipulation strategy only:
no task name, number, limit, budget, stage, score or checker fact (``core/submission_compliance.py``), and the
same text under ``submission_compliance`` (no checker clause). Object categories are named as in the
``s2_guidance`` lists.

Evidence (213 hosted dexmanip episodes with plans, records, receipts and end reasons; local olpcal and it2w
dex stages; an operator-side analysis record):

* Handling (:data:`HANDLING_V1`): an object pulled out of a row whole drags its neighbours and falls (book: all 25
  online episodes ended in 123-815 rows; the model pulled the whole book or pinched one corner, 12/25 slips);
  objects pushed off the support or knocked over (bowls 7/25 ended inside the first 600 rows, lid 13/25 knocked
  over); one-sided grips on thin walls slip (bowls 10/25, lid 19/25 slips).
* Cloth (:data:`CLOTH_V1`): folds released short or dragged, followed by repeated smoothing of a bunched cloth;
  the model declared all folds done while the last fold was not made (0/21 online); hanger and bag openings were
  never held open for the insertion (hanger insert 0/20, bag cinch never tried).
"""
from __future__ import annotations

HANDLING_V1 = (
    "Handling preferences (preferences, not rules): "
    "(a) To take one object out from between others (a book on a shelf, a plate in a rack), first tip its top "
    "out toward the open side while its bottom stays on the support, then grasp the part that is now exposed and "
    "draw the object out along the support. Pulling the whole object out at once, or gripping only one corner, "
    "drags its neighbours along and lets it fall. "
    "(b) Keep objects on their support: near a table or shelf edge, move slowly and keep the hand and the held "
    "object over the support; lift clear of standing objects before moving sideways, and do not sweep the hand "
    "past them. A tall, light or thin-walled object (a cup, a bowl, a lid) tips over or slides when the hand "
    "brushes it. "
    "(c) Hold a thin wall or rim with a finger on each side of it, or support the object from below with the palm; "
    "a grip from one side slips. After closing, raise the object a little and confirm in a fresh view that it "
    "moves with the hand before carrying it; if it slipped, set it down and grasp again rather than carrying on.")

CLOTH_V1 = (
    "Cloth preferences (preferences, not rules): "
    "(a) For each fold, grasp the edge or both corners that must move, lift them clear of the cloth, carry them over "
    "in an arc to the line they must reach, lower them there and release; a fold dragged along the table or "
    "released short of its line leaves the cloth bunched. "
    "(b) Make the folds in the order the instruction gives, one at a time, and look at the result in a fresh view "
    "after each. When a fold is in place, go on to the next fold rather than smoothing the cloth; if a fold failed, "
    "open it by its edge and repeat that fold. "
    "(c) Every fold the instruction names is part of the task, including the last one: before finishing, compare "
    "the cloth in a fresh view with each fold of the instruction and make any fold that is missing. "
    "(d) To put a soft item onto or into something (a hanger into a collar, a bottle into a bag, a bag into a bin), "
    "hold the opening open with one hand while the other hand inserts, and release only after a fresh view shows "
    "it engaged.")

# v2 (dex round 1 iteration, 2026-11-27): part (b) of v1 alone. In the paired D1 round (27 olpcal frozen dex
# instances, same-time flags-off control, runner/dexr1-same-summary.json) the handling arm rose on stack bowls
# (Stack stage 0.33 -> 0.67) but fell on take the book (Rotated 0.33 -> 0), cover cup lid (Ontop 0.93 -> 0.67) and
# package (second stage 0.58 -> 0), where (a) and (c) apply; v2 keeps the support/sweep preference only.
HANDLING_V2 = (
    "Handling preferences (preferences, not rules): keep objects on their support: near a table or shelf edge, "
    "move slowly and keep the hand and the held object over the support; lift clear of standing objects before "
    "moving sideways, and do not sweep the hand past them. A tall, light or thin-walled object (a cup, a bowl, a "
    "lid) tips over or slides when the hand brushes it.")

HANDLING = {"v1": HANDLING_V1, "v2": HANDLING_V2}
CLOTH = {"v1": CLOTH_V1}


def instructions(rc):
    """The paragraphs the two switches of ``rc`` (a RoboColiseumConfig) add, in order; [] while both are off."""
    texts = []
    if getattr(rc, "s2_handling_guidance", "off") != "off":
        texts.append(HANDLING[rc.s2_handling_guidance])
    if getattr(rc, "s2_cloth_guidance", "off") != "off":
        texts.append(CLOTH[rc.s2_cloth_guidance])
    return texts
