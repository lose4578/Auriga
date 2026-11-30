"""Wuji (dexmanip) checker notes and robot-note clauses (private: ``embodiments/wuji.py`` imports this module only
without ``robocoliseum.submission_compliance``; ``core/submission_host_guard.HARNESS_PRIVATE``)."""
from __future__ import annotations

from .wuji import _task_key


def episode_baseline(rc):
    from ..dispatch_score import baseline
    from ..stage_budget import parse_limits
    try:
        limits = parse_limits(getattr(rc, "stage_step_limits", None))
    except ValueError:
        return None
    if not limits or len(limits) != 1 or type(limits[0]) is not int:
        return None
    return limits[0], baseline(limits[0])


# robocoliseum.submission_compliance: the checker's gripper link and the native episode length are evaluator-side
# facts (core/submission_compliance.py); the compliant note leaves them, and the dispatch-score sentence, out.
EVALUATOR_GRIPPER = (" The evaluator's 'gripper' for this robot is the index fingertip (hand_*_index_link4): a grasp "
                      "counts only when the index finger touches the object.")


def checker_clause(kind, rc):
    """'gripper': the checker's gripper link sentence; 'episode': the native episode length and the dispatch-score
    sentences that end the note of a native runtime."""
    if kind == "gripper":
        return EVALUATOR_GRIPPER
    rows = getattr(rc, "native_episode_rows", None)
    budget = episode_baseline(rc)
    text = (f" The episode ends after {rows} native rows, or earlier on success; the simulator never sends an "
            "episode_done request.")
    if budget is not None:
        text += (f" Scoring uses one dispatch budget for the whole episode, not per stage: baseline {budget[1]} "
                 f"dispatches (from {budget[0]} steps) for all stages together; every stage's points fall "
                 "linearly to zero at 1.5 times that baseline.")
    return text


EVALUATOR = {
    "cover_cup_lid": ("Stages: (1) either hand picks up the lid (cup_115) - the index fingertip must touch it and "
                      "it must leave the table; (2) the lid rests on top of the cup (cup_131); (3) lid stacked on the "
                      "cup with both upright within 15 degrees. Either object on the floor ends the episode."),
    "pick_up_a_package": ("Stages: (1) the carton is lifted at least 5 cm; (2) the carton is carried across and set "
                          "down on the table at least a third of the table's width toward the target side, resting "
                          "on the surface. A carton on the floor ends the episode. Squeeze it between both palms "
                          "(left palm faces flange +y, right palm flange -y)."),
    "stack_bowls_wuji": ("Stages: (1) either hand picks up any of the three bowls (index fingertip in contact, bowl "
                         "off the table); (2) all three bowls stacked within 5 cm horizontally. A bowl on the floor "
                         "ends the episode."),
    "take_the_book": ("Stages: (1) any one book is rotated at least 40 degrees about its x axis (tilted out of the "
                      "shelf); (2) a book is inside the region in front of the shelf while the left hand holds it."),
    "take_the_scissors": ("Stages: (1) the left hand picks up the scissors (index fingertip in contact); (2) the "
                          "thumb and one other finger of the same hand pass through the two different handle holes "
                          "for 3 checks; (3) the handles are actuated by at least 15% of their range while held."),
    "fold_cloth": ("Native libuipc scoring: fold the left side, fold the right side (either order), then fold the "
                   "hem to the collar; points 25/25/50."),
    "cloth_hanger": ("Native libuipc scoring: lift the cloth, lift the hanger, bring the hanger near the collar, "
                     "insert it, hang the garment; points 10/10/10/30/40."),
    "drawstring_bag": ("Native libuipc scoring: bag placed in the bin, bottle 1 in the bin, bottle 2 in the bin, "
                       "both bottles in the bag, bag cinched; points 10/5/5/30/50."),
    "rubik_cube_solve": ("Native MuJoCo scoring: pick up the cube with the left hand, turn a face, solve; points "
                         "20/30/50."),
    "wok_flip": ("Native Newton scoring: stable lift (wok rim at least 5 cm up, held by the hand with no support "
                 "contact for 0.5 s) 30 points; food toss (at least 20% of the food rises 10 cm while moving up) 70."),
}
TASK_KEYS = {"stack_bowls": "stack_bowls_wuji"}
# robocoliseum.wuji_notes_version='v2' (p2a, 2026-11-19). The notes renderer has no per-instance stage spec (the
# runner passes only StepOut integers, apps/robocoliseum/stage_limits.py), so hands and objects that vary between
# instances are stated neutrally. Facts (Genie 3.6 PKG/benchmark/config/llm_task, 20 instances each):
# - take_the_book problems.json: StableGrasp "{@placeholder_str1}|<side>_gripper|0.15|0.02|0.1|0" with left in 8
#   and right in 12 instances; the instruction ("The <side> arm tilts the book, ...") names that side in all 20.
#   Stage 1 = WaitAny(Rotated "<12 books>|40|1,0,0", Onfloor "<book>|0" x12, StepOut 1800); stage 2 = WaitAny(
#   MixedRules and(InBBox "<12 books>|-0.10,2.32,1.11|0.8,0.28,0.28", StableGrasp), Onfloor x12, StepOut 1800).
#   rotated.py:145-153: delta_R = current_R @ initial_R.T (world frame) and the signed rotation-vector component
#   along world (1,0,0) must be >= 40 deg; :184-207 two consecutive passing checks on the same book. onfloor.py:
#   40-48,59-60: origin z within 0.3 m of 0 ends the episode (EvalExitAction, cancel_eval) at that one check.
#   scene_info.json: shelf at y 2.62, the 12 books along world x at y 2.60-2.61, z 1.04-1.06, each turned 90 deg
#   about world y (its own x axis is vertical); a positive turn about world +x moves a book's top toward -y, the
#   side of the InBBox region (y 2.18-2.46, z 0.97-1.25, x -0.50..0.30; inbbox.py:53-54 size is the full extent);
#   over the 20 scene_info.json the book origins span y 2.601-2.613 and z 1.043-1.059, so the region is 14.1-43.3 cm
#   in front, 7.3-8.9 cm below and 19.1-20.7 cm above them. No upper tilt bound exists in rotated.py.
#   stable_grasp.py:79-104: gripper link within 0.15 m of the object origin and the object's step-to-step motion
#   within 0.02 m / 0.1 rad of the hand's, on 2 consecutive checks (min movement 0, so holding still counts).
# - take_the_scissors problems.json: PickUpOnGripper "<scissors>/entity/body|<side>_gripper" with left in 9 and
#   right in 11 instances; the instruction names that side first ("<Side> arm picks up the scissors, <other> arm
#   grasps the scissor handle, ...") in all 20; Onfloor on the scissors body in all three stages. scissors_handle.py:
#   18-20,127-136 the thumb plus one other finger of one hand (either hand, never a left-right mix) through the two
#   different holes, 3 consecutive checks (DEFAULT_HOLD_TICKS); ScissorsHandleActuated: joint travel within one
#   unbroken grip >= 15% of the joint range on 2 consecutive checks, a slip resets (:269-351).
#   pickup_on_gripper.py:63-64,181-185: lifted more than 0.02 m with the hand's reference link within 0.2 m.
# - cover_cup_lid problems.json: the lid is benchmark_cup_115 in all 20; the cup is benchmark_cup_131 in 9 and
#   benchmark_cup_114 in 11 instances.
EVALUATOR_V2 = dict(EVALUATOR)
EVALUATOR_V2.update({
    "cover_cup_lid": ("Stages: (1) either hand picks up the lid (benchmark_cup_115): lifted more than 2 cm with that "
                      "hand's index fingertip within 0.2 m of it; (2) the lid rests on top of the cup (the other cup "
                      "in the scene: benchmark_cup_131 in some instances, benchmark_cup_114 in others); (3) lid "
                      "stacked on the cup with both upright within 15 degrees. Either object on the floor ends the "
                      "episode."),
    "take_the_book": ("Stages: (1) any one of the shelf's books is tilted out: its orientation change since the "
                      "stage began, taken in the world frame, must have a signed component of at least 40 degrees "
                      "about world +x, the direction along the shelf row (a positive turn moves the book's top out "
                      "toward the open front of the shelf, the side of the take-out region); turns about other axes "
                      "do not count and the book's own axes do not matter. It must hold on 2 consecutive checks for "
                      "the same book. (2) A book's origin is inside the take-out region in front of the shelf (about "
                      "14-43 cm in front of the books' resting positions, about 7-9 cm below to 19-21 cm above their "
                      "resting height, 0.8 m wide along the row) while the hand the task instruction names (left in "
                      "some instances, right in others) holds it: that hand's index fingertip within 0.15 m of the "
                      "book's origin and the book moving with the hand, on 2 consecutive checks. Any book on the "
                      "floor (origin below 0.3 m) ends the episode at the first check that sees it, in either stage, "
                      "so keep hold of the book while tilting it past 40 degrees, and do not let it fall."),
    "take_the_scissors": ("Stages: (1) the hand the task instruction says picks up the scissors (left in some "
                          "instances, right in others) lifts them more than 2 cm with its index fingertip within "
                          "0.2 m of them; (2) the thumb and one other finger of one hand (either hand; the "
                          "instruction gives the handles to the other arm; a left-right mix never counts) pass "
                          "through the two different handle holes for 3 consecutive checks; (3) while that grip "
                          "holds, the handles move by at least 15% of their range for 2 consecutive checks; a slipped "
                          "finger restarts the count. The scissors on the floor end the episode."),
})


def evaluator_notes(task, rc):
    """Genie 3.6 checker notes for a dexmanip task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    notes = EVALUATOR_V2 if getattr(rc, "wuji_notes_version", "v1") == "v2" else EVALUATOR
    text = notes.get(_task_key(task))
    return None if text is None else "Evaluator (Genie 3.6 dexmanip, G2 crsB Wuji): " + text


def mechanism_notes(task, rc):
    """Curated mechanism notes for a dexmanip task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if _task_key(task) is None:
        return None
    return ("Hand mechanics: the hand closes along one synergy, so it grips best around objects 4-8 cm across held "
            "against the palm. Bring the open palm to the object with the fingers pointing past it, then close; "
            "a grasp counts only when the index fingertip touches the object. Lift a little and look before "
            "moving far.")
