"""wbc checker and task-mechanism notes (private: ``embodiments/wbc.py`` imports this module only without
``robocoliseum.submission_compliance``; ``core/submission_host_guard.HARNESS_PRIVATE``)."""
from __future__ import annotations

from .wbc import CHASSIS_UNAVAILABLE_NOTE, TASK_PREFIX

# robocoliseum.chassis_control execution contract without compliance: the base-check sentences restate checker
# rules (world-frame base checks, RobotNearObject's consecutive passes at the 30-row cadence).
BASE_CHECKS = ("Base-target "
                "checks are judged in the world, so navigate from what the cameras show (landmarks, the target object "
                "in front of the robot) and the task's step descriptions; after each move take a fresh look before "
                "using any coordinate. A check that needs the robot to stay near an object for several consecutive "
                "checks needs the base to stand still for about 150 native rows afterwards (one robot_wait). ")


# Genie 3.6 (083793f) checker notes for the wbc checker kinds; same rules as evaluator_notes.S2_NOTES
# (fixed constants stated, per-problem values described as per-problem, no objects, targets or progress).
WBC_NOTES = {
    "chassis_at_target": (
        "ChassisAtTarget reads the world pose of the robot's base_link at each check and passes, and stays passed, "
        "at a single check when its horizontal x and y are each within a per-problem distance of a per-problem "
        "target point (a box in world axes, not a circle) and its heading is within a per-problem angle of a "
        "target heading. No observation reports the world pose (chassis_states is always zero), so judge the "
        "base position from the camera views and the task's step descriptions.",
        [("plugins/ader/action/custom/chassis_at_target.py", 61, 69,
          "is_ok = (x_diff < self.x_thresh) and (y_diff < self.y_thresh)"),
         ("plugins/ader/action/custom/chassis_at_target.py", 95, 98, 'chassis_path = "/genie/base_link"'),
         ("plugins/ader/action/custom/chassis_at_target.py", 124, 127, "if position_ok and orientation_ok:")]),
    "robot_near_object": (
        "RobotNearObject passes once, at 5 consecutive evaluations, the horizontal distance from the base_link "
        "origin to the centre of the named object's world bounding box is below a per-problem distance and that "
        "centre lies in front of the robot (positive along the base's forward +x axis); an evaluation that misses "
        "resets the count. Checks run every 30 native steps, so after arriving the base must stay there, still "
        "facing the object, for about 150 native steps, within the stage's step limit.",
        [("plugins/ader/action/custom/robot_near_object.py", 17, 17, "_REQUIRED_CONSECUTIVE = 5"),
         ("plugins/ader/action/custom/robot_near_object.py", 76, 86, "in_front = forward_axis[0] * dx"),
         ("plugins/ader/action/custom/robot_near_object.py", 100, 101, "self._consecutive_count = 0")]),
    "erased": (
        "Erased reads the fraction (0 to 1) of the board's marks that the eraser has wiped off, which never "
        "decreases within an episode, and passes at the check where it reaches a per-problem threshold (default "
        "0.95). Its score is partial: the fraction reached so far is the stage score even when the stage ends by "
        "its step limit or the episode ends early.",
        [("plugins/ader/action/custom/erased.py", 107, 108, "if fraction >= self.threshold:"),
         ("plugins/ader/action/custom/erased.py", 117, 117, 'self.progress_info["SCORE"] = round(self._last_fraction, 4)'),
         ("plugins/ader/action/action_parsing.py", 336, 336, "params[1] if len(params) >= 2 else 0.95")]),
    "ontop_count": (
        "OnTopCount counts, at a single check, the named objects that are each on top of the support (the bottom "
        "of the object's world bounds within 0.02 m of the top of the support's bounds, and a horizontal overlap "
        "of at least a per-problem fraction of the object's largest bounds face) and passes when that count "
        "reaches a per-problem minimum. Objects counted earlier but fallen off since do not count.",
        [("plugins/ader/action/custom/ontop_count.py", 42, 42, '"passed": abs(gap) <= 0.02 and ratio >= threshold'),
         ("plugins/ader/action/custom/ontop_count.py", 106, 106, "self._done_flag = len(matched) >= self.minimum")]),
    "wait_all": (
        "Some stages wait for several checkers together: each checker latches once it passes, the stage passes "
        "when all have passed, and they share the stage's one step limit.",
        [("plugins/ader/action/common_actions.py", 531, 577, "class ActionSetWaitAny")]),
}
WBC_FAMILY = ("cadence", "stages", "start", "stepout", "latch", "wait_all", "pickup_latched", "liftup", "inside",
              "inside_height_v2", "inbbox", "pushpull", "ontop", "chassis_at_target", "robot_near_object", "erased",
              "ontop_count")


def evaluator_notes(task, rc):
    """Genie 3.6 checker notes for a wbc task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if not isinstance(task, str) or not task.startswith(TASK_PREFIX):
        return None
    from ..evaluator_notes import S2_HEADER, S2_NOTES, V4A_OMIT
    profile, stage_budget = getattr(rc, "w34_profile", "v3"), getattr(rc, "stage_budget", "off")
    lines = [S2_HEADER]
    for key in WBC_FAMILY:
        if profile == "v4a" and key in V4A_OMIT and not (key == "cadence" and stage_budget == "off"):
            continue
        lines.append("- " + (WBC_NOTES[key][0] if key in WBC_NOTES else S2_NOTES[key][0]))
    return "\n".join(lines)


MECHANISM_HEADER = ("Public task configuration of this whole-body task (from the simulator's published task files, "
                    "not from live state):")
# Entry suffix (g2crsb90d_wbc_<name>) -> text; source: PKG/benchmark/config/llm_task/<sub_task>/0/{problems,instructions}.json.
MECHANISM_NOTES = {
    "clean_the_blackboard": (
        "Stages: pick up the eraser with the right gripper; then bring the base within 1.0 m of the whiteboard, "
        "facing it; then wipe. The wipe stage scores the wiped fraction even if it is not finished. The episode "
        "ends at once if the eraser falls to the floor."),
    "deliver_tissues": (
        "Stages: lift the plate that carries the tissues at least 0.05 m; then drive the base to the delivery "
        "area while both tissues stay on top of the plate (both checked at the same time as the base position). "
        "The step descriptions ask for a two-arm grasp of the plate, a turn to the right and a raised waist to "
        "pass the aisle."),
    "match_and_pick_from_conveyor": (
        "Stages: pick up one of the red boxes from the moving conveyor with either gripper; then bring the base "
        "within 1.4 m of the nearest shelf, facing it; then place the box on the shelf's third level from the "
        "bottom. The conveyor keeps moving the boxes."),
    "open_the_door": (
        "Stages: drive the base to the front of the door (a narrow side-to-side tolerance, about 0.15 m, and "
        "about 15 degrees of heading); open the door to at least 30 degrees; drive through the doorway and turn "
        "around; close the door to below 10 degrees. Each instance starts the robot at its own pose."),
    "open_the_roller_shutter": (
        "Stages: bring the base within 1.2 m of the shutter, facing it; pick up the key from the floor with "
        "either gripper (the step descriptions say left); turn the key to unlock; lift the shutter open; drive "
        "into the factory. Each instance starts the robot at its own pose. Reaching the floor needs the waist "
        "bent."),
    "pick_up_trash": (
        "Stages: bring the base within 0.9 m of a piece of trash, facing it; pick it up with either gripper; "
        "stand within 0.9 m of both pieces (checked together); pick up the second; bring the base within 1.0 m "
        "of the trash can, facing it; open the can's lid; put both pieces inside (checked together). The trash "
        "lies on the floor, so reaching it needs the waist bent."),
    "put_the_plates_on_the_shelf": (
        "Stages: pick up a plate with the left gripper; pick up the other with the right gripper; bring the base "
        "within 1.0 m of the dish rack, facing it; place both plates in the rack (checked together)."),
    "transport_cartons_to_table": (
        "Stages: at least two of the four parcels on the cart's load surface at the same check; all four at the "
        "same check; the cart pushed in front of the sorting tables; the parcels on the sorting tables (checked "
        "together; yellow on the left tables, white on the right). Pushing the cart means driving the base while "
        "both arms hold its handle."),
}


# robocoliseum.task_mechanism_notes_version='v6' (p2c): the stage summary follows the v6 note, so the entries whose
# "checked together" contradicts the latching checkers (common_actions.py ActionSetWaitAll stops updating a passed
# sub-check; InBBox, Inside, Ontop, ChassisAtTarget and RobotNearObject latch through _done_flag) are restated, the
# conveyor's unsourced "keeps moving the boxes" is dropped, and the task alias sending_food gets the deliver_tissues
# entry. Every other entry, and every entry under v1-v5, is MECHANISM_NOTES unchanged.
MECHANISM_NOTES_V6 = dict(MECHANISM_NOTES, **{
    "deliver_tissues": (
        "Stages: lift the plate that carries the tissues at least 0.05 m; then drive the base to the delivery "
        "area with both tissues on top of the plate (three checks: the base position and each tissue box, each "
        "latching once it passes). The step descriptions ask for a two-arm grasp of the plate, a turn to the right "
        "and a raised waist to pass the aisle."),
    "match_and_pick_from_conveyor": (
        "Stages: pick up one of the red boxes on the conveyor with either gripper; then bring the base within 1.4 m "
        "of the nearest shelf, facing it; then place the box on the shelf's third level from the bottom."),
    "pick_up_trash": (
        "Stages: bring the base within 0.9 m of a piece of trash, facing it; pick it up with either gripper; "
        "stand within 0.9 m of each piece (each latching once it passes); pick up the second; bring the base within "
        "1.0 m of the trash can, facing it; open the can's lid; put both pieces inside (each latching once it "
        "passes). The trash lies on the floor, so reaching it needs the waist bent."),
    "put_the_plates_on_the_shelf": (
        "Stages: pick up a plate with the left gripper; pick up the other with the right gripper; bring the base "
        "within 1.0 m of the dish rack, facing it; place both plates in the rack (each plate latching once it "
        "passes)."),
    "transport_cartons_to_table": (
        "Stages: at least two of the four parcels on the cart's load surface at the same check; all four at the "
        "same check; the cart pushed in front of the sorting tables; the parcels on the sorting tables (each parcel "
        "latching once it passes; yellow on the left tables, white on the right). Pushing the cart means driving "
        "the base while both arms hold its handle."),
})
MECHANISM_NOTES_V6["sending_food"] = MECHANISM_NOTES_V6["deliver_tissues"]  # task_entry_names.json alias


def mechanism_notes(task, rc):
    """Curated mechanism notes for a wbc task (robocoliseum.s2_robot_notes_scope='all'), or None."""
    if not isinstance(task, str) or not task.startswith(TASK_PREFIX):
        return None
    table = MECHANISM_NOTES_V6 if getattr(rc, "task_mechanism_notes_version", "v1") == "v6" else MECHANISM_NOTES
    text = table.get(task[len(TASK_PREFIX):])
    if text is None:
        return None
    if not getattr(rc, "chassis_control", False):
        text += " Here " + CHASSIS_UNAVAILABLE_NOTE + "."
    return f"{MECHANISM_HEADER}\n- {text}"
