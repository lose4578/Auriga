"""Static, cited Genie checker semantics (``robocoliseum.evaluator_semantics_notes``).

Each note states how one official checker or protocol rule judges an episode.
Its source, ``path:lines`` relative to
``source/geniesim_benchmark/src/geniesim_benchmark`` of the pinned Genie Sim
revision ``1c925cde``, is kept in ``NOTES`` (and the docs and prompt record)
but is not sent: the cited files are not in the actor sandbox, so the citation
would be provenance metadata without operational use. Notes never name task
objects, targets, regions, recipes or live progress. Fixed checker constants
(the same in every episode, e.g. 0.02 m, 0.3 m) are stated; values that each
problem sets itself (box sizes, tilt thresholds, scale factors, intervals) are
described as per-problem, except where one value is the only one any G2
problem of that family uses at the pinned revision (the VLM interval; stated
under the default profile only, ``w34_profile='v4a'`` describes it as
per-problem).

Families follow the official G2 preset track prefix, not individual tasks:
``g2op_if_*`` and ``g2op_robust_*`` share the instruction-following checkers,
``g2op_spatial_*`` and ``g2op_manip_*`` have their own. Each family lists the
checker classes that occur in that family's G2 problems at the pinned revision
(Onfloor only in spatial tasks, a VLM checker only in one manip task). Other
prefixes get no notes. ``anchor`` is text that the cited lines must contain;
``tests/test_robocoliseum_evaluator_notes.py`` checks it against a Genie tree.
"""
from __future__ import annotations

GENIE_REVISION = "1c925cde"
HEADER = ("Official evaluator semantics for this task's track family (static notes from the Genie Sim checker "
          "source). They cover every checker kind used in the family; this task may use only some of them. They "
          "state fixed checker constants but never this episode's objects, targets, regions, per-problem values "
          "or progress:")

# key: (text, [(path, first_line, last_line, anchor), ...])
NOTES = {
    "cadence": ("The checker runs only while native step s is applied, for s a multiple of 30 (s != 1), before "
                "that row is executed; it judges the state after s-1 rows. Nothing is judged between checks.",
                [("benchmark/envs/pi_env.py", 1036, 1041, "self.current_step % 30 == 0")]),
    "stages": ("A task is a sequence of stages. Each stage waits for its goal checker(s) or for its own step "
               "limit (StepOut), whichever finishes first; the next stage starts in the same check in which the "
               "previous goal passed.",
               [("plugins/ader/action/common_actions.py", 440, 463, "self._index += 1"),
                ("plugins/ader/action/common_actions.py", 531, 577, "class ActionSetWaitAny")]),
    "start": ("When a stage starts, each of its checkers is evaluated more than once on the same state within "
              "that one check: twice when stage 1 starts at step 0, three times when a later stage starts in the "
              "check where the previous stage passed. Every evaluation counts, so a condition needing two "
              "consecutive evaluations can be met within the starting check, and evaluation counters advance by "
              "2 or 3 at the stage start and by 1 at every later check.",
              [("plugins/ader/action/common_actions.py", 74, 80, "self.update(0.0)"),
               ("plugins/ader/action/common_actions.py", 543, 552, "action.start()"),
               ("plugins/ader/action/common_actions.py", 440, 453, "if delta_time > 0 and current_action.is_running():")]),
    "stepout": ("StepOut counts native steps from the step at which its stage started. At the first check where "
                "the elapsed steps exceed its limit, the stage scores 0 and the episode ends, so later stages are "
                "never evaluated.",
                [("plugins/ader/action/common_actions.py", 770, 796, "self.env.current_step - self.ref_step > self.max_step"),
                 ("plugins/ader/action/common_actions.py", 727, 733, "self.env.cancel_eval()"),
                 ("plugins/ader/ader_base.py", 48, 49, "self.has_done = True")]),
    "latch": ("A goal checker that has passed stays passed and is no longer evaluated.",
              [("plugins/ader/action/common_actions.py", 543, 557, "if action.is_running():")]),
    "score": ("Each scored sub-step is one goal checker of the official layout; a StepOut exit makes "
              "end-to-end success false.",
              [("plugins/output_system/eval_utils.py", 435, 446, "def summarize_scores"),
               ("plugins/output_system/score_groups.py", 11, 11, "FAILURE_CHECKERS"),
               ("plugins/output_system/score_groups.py", 181, 188, "def episode_complete")]),
    "follow": ("Follow passes at a single check when the named gripper's centre link (gripper_l/r_center_link, "
               "not the flange) lies inside a box of per-problem size centred at the object's origin and rotated "
               "with the object (its world axis-aligned bounds are used).",
               [("plugins/ader/action/custom/follow.py", 124, 131, "gripper_r_center_link"),
                ("plugins/ader/action/custom/follow.py", 133, 143, "def _check_gripper_follows_obj"),
                ("plugins/ader/action/common_actions.py", 213, 241, "def get_obj_aabb")]),
    "pickup": ("PickUpOnGripper records each candidate object's origin height at its first evaluation after the "
               "stage starts, then passes at a single check when the origin is more than 0.02 m above that "
               "height and less than 0.2 m (3-D) from the named gripper's centre link. An object already raised "
               "when the stage starts must rise a further 0.02 m.",
               [("plugins/ader/action/custom/pickup_on_gripper.py", 62, 64, "self.z_threshold = 0.02"),
                ("plugins/ader/action/custom/pickup_on_gripper.py", 159, 189, "if obj_name not in self._initial_z_map")]),
    "upright": ("Upright passes at a single check when the object's local +Y axis, rotated into the world, is "
                "within the problem's tilt threshold of world +Z (default 15 deg; some problems also accept -Z). "
                "The axis is the asset's local +Y, which need not match its visually upper side or a label.",
                [("plugins/ader/action/custom/upright.py", 17, 24, "tilt_threshold=15.0"),
                 ("plugins/ader/action/custom/upright.py", 32, 55, "local_y_axis = np.array([0, 1, 0])")]),
    "inside": ("Inside needs the object's origin (not its bounding-box centre) inside the container's world "
               "axis-aligned bounds, scaled about their centre by a per-problem factor, on two consecutive "
               "evaluations; a miss resets the count. Release or stability is not checked.",
               [("plugins/ader/action/custom/inside.py", 24, 37, "Neither mode adds release or stability"),
                ("plugins/ader/action/custom/inside.py", 111, 131, "if self._pass_frame > 1:")]),
    "inbbox": ("InBBox needs the object's origin inside a fixed world box on two consecutive evaluations of the "
               "same object.",
               [("plugins/ader/action/custom/inbbox.py", 103, 133, "if self._pass_frame > 1:")]),
    "pushpull": ("PushPull needs an articulated joint position inside the problem's range on more than one "
                 "evaluation; the count never resets, so the evaluations need not be consecutive.",
                 [("plugins/ader/action/custom/push_pull.py", 28, 42, "if self._pass_frame > 1:")]),
    "relative": ("RelativePosition compares the two objects' world bounding-box centres along the robot "
                 "base_link axes: left/right of is base +Y/-Y, top/bottom of is farther from/nearer to the robot "
                 "along base +X (not vertical), each by more than 0.05 m; aligned_* bounds the offset along one "
                 "axis. It needs two consecutive passing evaluations.",
                 [("plugins/ader/action/custom/relative_position_checker.py", 85, 109, "left_axis = rotation @ np.array([0, 1, 0])"),
                  ("plugins/ader/action/custom/relative_position_checker.py", 138, 254, "is_right = proj > 0.05"),
                  ("plugins/ader/action/custom/relative_position_checker.py", 276, 309, "pos_a = (aa_a + bb_a) / 2"),
                  ("plugins/ader/action/custom/relative_position_checker.py", 68, 70, "self._required_consecutive = 2")]),
    "liftup": ("LiftUp passes at a single check when the object's origin is at least the problem's lift height "
               "(default 0.05 m) above its height at the stage's first evaluation; no gripper condition applies.",
               [("plugins/ader/action/custom/liftup.py", 16, 23, "lift_threshold=0.05"),
                ("plugins/ader/action/custom/liftup.py", 34, 51, "z_diff >= self.lift_threshold")]),
    "waitall": ("When one stage requires several goals together (ActionSetWaitAll), each goal latches when it "
                "passes and the stage completes once all have passed.",
                [("plugins/ader/action/common_actions.py", 601, 635, "return all(action.is_finished()")]),
    "vlm": ("A VLM-judged stage scores rendered camera images against a fixed task description at every n-th "
            "evaluation of its checker (n is set by the problem; the only G2 manip VLM stage at the pinned "
            "revision uses n = 10), keeps its best score and passes at 1.0; no geometric threshold applies. "
            "Counting the 2 or 3 evaluations at the stage start, with n = 10 a stage starting at step 0 is first "
            "judged at the check at step 240, a stage starting at check step T at step T + 210, and then every "
            "300 steps; images between judgements are not scored.",
            [("plugins/ader/action/custom/vlm.py", 18, 27, "self._check_interval = interval"),
             ("plugins/ader/action/custom/vlm.py", 35, 56, "if self._last_score >= 1.0:"),
             ("plugins/ader/action/action_parsing.py", 459, 465, "act = VLM(env, task_id, int(interval))")]),
    "mixed": ("MixedRules combines sub-rules (for example RelativePosition, InBBox or Upright) and judges them "
              "only at every check_interval-th evaluation (set by the problem, default 1; every G2 problem at "
              "the pinned revision uses 1). In 'and' mode all sub-rules must hold at the same judgement, in "
              "'or' mode each latches and the score is the passed fraction; the best score is kept.",
              [("plugins/ader/action/action_parsing.py", 567, 574, 'check_interval = value.get("check_interval", 1)'),
               ("plugins/ader/action/custom/mixed_rules.py", 255, 301, "current_score = 1.0 if passed_count == total else 0.0")]),
    "stack": ("Stack needs every listed object's origin within per-problem X and Y offsets of the first listed "
              "object's origin on two consecutive evaluations; height is not checked.",
              [("plugins/ader/action/custom/stack.py", 17, 26, "Passes when all objects' XY centers"),
               ("plugins/ader/action/custom/stack.py", 39, 64, "if self._pass_frame > 1:")]),
    "onfloor": ("In spatial tasks that use it, Onfloor ends the episode, scoring that exit 0 and making "
                "end-to-end success false, as soon as a check finds a watched object's origin within 0.3 m of the "
                "configured floor height.",
                [("plugins/output_system/score_groups.py", 11, 11, "Onfloor"),
                 ("plugins/ader/action/custom/onfloor.py", 16, 23, "self.z_threshold = 0.3"),
                 ("plugins/ader/action/custom/onfloor.py", 40, 60, "self.env.cancel_eval()")]),
}

COMMON = ("cadence", "stages", "start", "stepout", "latch", "score")
FAMILIES = {
    "instruction": COMMON + ("follow", "pickup", "upright"),
    "spatial": COMMON + ("follow", "pickup", "mixed", "relative", "inbbox", "upright", "stack", "onfloor"),
    "manip": COMMON + ("waitall", "follow", "pickup", "inside", "inbbox", "upright", "pushpull", "relative",
                       "liftup", "vlm"),
}
FAMILY_BY_PREFIX = (("g2op_if_", "instruction"), ("g2op_robust_", "instruction"),
                    ("g2op_spatial_", "spatial"), ("g2op_manip_", "manip"))


def family(task):
    """Track family of an official G2 preset name, or None when not covered."""
    if not isinstance(task, str):
        return None
    return next((name for prefix, name in FAMILY_BY_PREFIX if task.startswith(prefix)), None)


def citation(sources):
    return "; ".join(f"{path}:{first}" + (f"-{last}" if last != first else "") for path, first, last, _ in sources)


# robocoliseum.w34_profile='v4a': notes left out ('cadence' repeats the stage_budget paragraph, so it is left
# out only when stage_budget != 'off'; 'start' is a stage-start evaluation-count detail) and slimmer texts for two notes (the VLM
# step arithmetic for the single VLM problem and the asset-axis implementation detail are dropped). The
# citations in NOTES still cover the slimmer texts.
V4A_OMIT = ("cadence", "start")
V4A_TEXT = {
    "vlm": ("A VLM-judged stage scores rendered camera images against a fixed task description at every n-th "
            "evaluation of its checker (n is set by the problem), keeps its best score and passes at 1.0; no "
            "geometric threshold applies, and images between judgements are not scored."),
    "upright": ("Upright passes at a single check when the asset's own up axis (which may differ from its visual "
                "top) is within the problem's tilt threshold of world up (default 15 deg; some problems also accept "
                "upside down)."),
}


# robocoliseum.evaluator_notes_g2_liftup: the LiftUp note states the only lift height that any G2 manip problem
# using LiftUp sets at the pinned revision (bimanual_hold_pot, all 20 problems: 0.1 m), under the same rule as the
# VLM interval above; the checker class default (0.05 m) is not used by any G2 manip problem.
G2_LIFTUP = ("LiftUp passes at a single check when the object's origin is at least the problem's lift height "
             "above its height at the stage's first evaluation; every G2 manip problem that uses LiftUp sets "
             "0.1 m. No gripper condition applies.",
             [("plugins/ader/action/custom/liftup.py", 34, 51, "z_diff >= self.lift_threshold"),
              ("benchmark/config/llm_task/hold_pot/0/problems.json", 9, 9, '|0.1"')])  # same value in hold_pot/0..19


# robocoliseum.evaluator_notes_season2: RoboColiseum 2.0 Season II (Genie Sim 3.6.0, checkout 083793f).
# Paths are relative to the same package directory of that checkout;
# ``tests/test_robocoliseum_evaluator_notes.py`` checks the anchors against it (AURIGA_GENIE36_ROOT, or
# a ``genie_sim_v36`` directory next to AURIGA_GENIE_ROOT). Same rules as Season I: fixed checker constants
# are stated, per-problem values are described as per-problem, and no task object, target, region or
# progress is named. Season II scoring (stage points and dispatch budget) is stated by dispatch_budget.py,
# so there is no 'score' note.
GENIE36_REVISION = "083793f"
S2_HEADER = ("Official evaluator semantics for Season II tasks of this track (static notes from the Genie Sim 3.6 "
             "checker source). They cover the common checker kinds of the track; this task may use only some of "
             "them, and checker kinds not listed here are not described. They state fixed checker constants but "
             "never this episode's objects, targets, regions, per-problem values or progress:")
S2_NOTES = {
    "cadence": (NOTES["cadence"][0], [("benchmark/envs/pi_env.py", 1036, 1041, "self.current_step % 30 == 0")]),
    "stages": (NOTES["stages"][0],
               [("plugins/ader/action/common_actions.py", 440, 463, "self._index += 1"),
                ("plugins/ader/action/common_actions.py", 531, 577, "class ActionSetWaitAny")]),
    "start": (NOTES["start"][0],
              [("plugins/ader/action/common_actions.py", 74, 80, "self.update(0.0)"),
               ("plugins/ader/action/common_actions.py", 543, 552, "action.start()"),
               ("plugins/ader/action/common_actions.py", 440, 453, "if delta_time > 0 and current_action.is_running():")]),
    "stepout": (NOTES["stepout"][0],
                [("plugins/ader/action/common_actions.py", 770, 796, "self.env.current_step - self.ref_step > self.max_step"),
                 ("plugins/ader/action/common_actions.py", 727, 733, "self.env.cancel_eval()"),
                 ("plugins/ader/ader_base.py", 48, 49, "self.has_done = True")]),
    "latch": (NOTES["latch"][0], [("plugins/ader/action/common_actions.py", 543, 557, "if action.is_running():")]),
    "pickup": ("PickUpOnGripper records each candidate object's origin height at its first evaluation after the "
               "stage starts, then passes at a single check when the origin is more than 0.02 m above that height "
               "and less than 0.2 m (3-D) from the named gripper's centre link; a problem that names any gripper "
               "accepts either hand. An object already raised when the stage starts must rise a further 0.02 m.",
               [("plugins/ader/action/custom/pickup_on_gripper.py", 62, 64, "self.z_threshold = 0.02"),
                ("plugins/ader/action/custom/pickup_on_gripper.py", 126, 137, '("any", "both", "either")'),
                ("plugins/ader/action/custom/pickup_on_gripper.py", 159, 189, "if obj_name not in self._initial_z_map")]),
    "liftup": ("LiftUp passes at a single check when the named object's own origin is at least the problem's lift "
               "height (set per problem; the class default is 0.05 m) above its height at the stage's first "
               "evaluation; no gripper condition applies. When the named object is a part of a larger object, only "
               "that part's origin counts, so the part must be separated and raised, not just the object around it.",
               [("plugins/ader/action/custom/liftup.py", 16, 23, "lift_threshold=0.05"),
                ("plugins/ader/action/custom/liftup.py", 34, 51, "z_diff >= self.lift_threshold"),
                ("plugins/ader/action/action_parsing.py", 479, 481, "act = LiftUp(env, params[0], float(params[1]))")]),
    "inside": ("Inside needs the object's origin (not its bounding-box centre) inside the problem's region on two "
               "consecutive evaluations; a miss resets the count and the bounds are inclusive. The region is either "
               "the container's world axis-aligned bounds scaled about their centre by a per-problem factor, or a "
               "per-problem box fixed in the container's own frame that moves and tilts with the container's current "
               "pose. Release or stability is not checked: an object still held with its origin inside the region "
               "passes, so lowering it into the opening and keeping it there through the next two checks is enough, "
               "while an object dropped from above that bounces out scores nothing.",
               [("plugins/ader/action/custom/inside.py", 24, 37, "Neither mode adds release or stability"),
                ("plugins/ader/action/custom/inside.py", 96, 131, "if self._pass_frame > 1:"),
                ("plugins/ader/action/common_actions.py", 262, 264, "np.less_equal(lower, point).all()")]),
    "pushpull": (NOTES["pushpull"][0], [("plugins/ader/action/custom/push_pull.py", 28, 42, "if self._pass_frame > 1:")]),
    "mixed": ("MixedRules combines sub-rules (for example several Inside rules) and judges them only at every "
              "check_interval-th evaluation (set by the problem, default 1). In 'and' mode all sub-rules must hold "
              "at the same judgement, in 'or' mode each latches and the score is the passed fraction; the best "
              "score is kept.",
              [("plugins/ader/action/action_parsing.py", 582, 587, 'check_interval = value.get("check_interval", 1)'),
               ("plugins/ader/action/custom/mixed_rules.py", 255, 301, "current_score = 1.0 if passed_count == total else 0.0")]),
    "rivet": ("PlaceOnRivet compares the placed object's world origin and orientation with a per-problem target "
              "relative to a reference object's origin: the horizontal offset (world axes) must be within the "
              "problem's xy tolerance, the vertical offset within its z tolerance, the orientation within its "
              "angle tolerance and, unless the problem disables it, the object's speed between checks below a "
              "per-problem threshold. These must hold on a per-problem number n of consecutive evaluations, and "
              "evaluations with no elapsed simulation time are not counted, so the object must rest in place "
              "for about n x 30 native steps; a miss resets the count. Release is not checked.",
              [("plugins/ader/action/custom/place_on_rivet.py", 24, 47, "consecutive checks"),
               ("plugins/ader/action/custom/place_on_rivet.py", 106, 152, "if self._still_counter >= self.still_steps:"),
               ("plugins/ader/action/action_parsing.py", 590, 602, "active_obj|passive_obj|rel_x,rel_y,rel_z")]),
}
# robocoliseum.evaluator_notes_season2_finemanip: notes for the checker kinds of the finemanip track
# (g2crsb90d_finemanip_*, CTEK 90-degree gripper). Same rules as S2_NOTES; the crsemb family text is unchanged.
S2_NOTES.update({
    "pickup_latched": (S2_NOTES["pickup"][0] + " That reference height is recorded once and never reset: an object "
                       "knocked lower, or dropped and grasped again, must still rise more than 0.02 m above it.",
                       [("plugins/ader/action/custom/pickup_on_gripper.py", 159, 163,
                         "self._initial_z_map[obj_name] = current_z"),
                        ("plugins/ader/action/custom/pickup_on_gripper.py", 165, 182, "if z_diff <= self.z_threshold:"),
                        ("plugins/ader/action/custom/pickup_on_gripper.py", 184, 187,
                         "if distance < self.distance_threshold:")]),
    "inside_height": ("When an Inside region also sets a height above the container's bottom (per problem), the "
                      "region's top is lowered to the bottom of the container's world bounds plus that height, the "
                      "other bounds unchanged: the object's origin must be that low inside the container, so an "
                      "object resting on a lid, stuck in an opening or held above the container does not count.",
                      [("plugins/ader/action/custom/inside.py", 24, 30, "height_from_bottom"),
                       ("plugins/ader/action/custom/inside.py", 117, 118,
                        "bb_new[2] = min(bb_new[2], aa_new[2] + self._height_from_bottom)")]),
    "inbbox": ("InBBox needs the object's origin inside a per-problem box that is fixed in world axes (it does not "
               "move with any object) on two consecutive evaluations; a miss resets the count, the bounds are "
               "inclusive, and release is not checked.",
               [("plugins/ader/action/custom/inbbox.py", 32, 34, "2 consecutive"),
                ("plugins/ader/action/custom/inbbox.py", 52, 54, "self.bbox_min = self.bbox_center - self.bbox_size / 2"),
                ("plugins/ader/action/custom/inbbox.py", 113, 131, "if self._pass_frame > 1:"),
                ("plugins/ader/action/common_actions.py", 262, 264, "np.less_equal(lower, point).all()")]),
    "plug": ("PlugInserted has no pose tolerance of its own: it reads a lock joint that the inserted part's own asset "
             "script creates once the part is seated in its socket within that script's tolerances. It passes once "
             "the lock is seen after it was seen unlocked; the lock is never released, so the parts then stay "
             "joined. A part held near the socket but not seated never locks.",
             [("plugins/ader/action/custom/plug_inserted.py", 15, 31, "The attractor never detaches once attached"),
              ("plugins/ader/action/custom/plug_inserted.py", 103, 118, "if attached and self._seen_unattached:")]),
    "shaft": ("ShaftInserted compares a part's bore with a shaft of a reference object, in the reference's frame: "
              "the axes must be within a per-problem angle, the bore must overlap the shaft along its axis by at "
              "least a per-problem length (hovering above the shaft's end is not overlap), and the shaft's "
              "cross-section must fit inside the bore with at most a per-problem radial allowance. It passes at a "
              "single check and stays passed; release, force and full seating are not checked.",
              [("plugins/ader/action/custom/shaft_inserted.py", 108, 108,
                'self._done_flag = self._done_flag or self.last_measurement["pass"]'),
               ("plugins/ader/action/custom/shaft_insertion_geometry.py", 57, 64, "axial hover is not overlap"),
               ("plugins/ader/action/custom/shaft_insertion_geometry.py", 75, 89,
                "envelope is not None and envelope <= hole_radius + radial_tolerance")]),
    "inside_precise": ("InsidePrecise transforms a fixed set of sample points of the object's collision shape into "
                       "the reference object's own frame, which moves and tilts with it, and needs all of them (or, "
                       "if the problem says so, any) within per-problem bounds along that frame's axes on two "
                       "consecutive evaluations; a miss resets the count and release is not checked.",
                       [("plugins/ader/action/custom/precise.py", 22, 26, "return np.linalg.solve(frame, pose)"),
                        ("plugins/ader/action/custom/precise.py", 36, 38, "if self._pass_frame >= 2:"),
                        ("plugins/ader/action/custom/precise.py", 53, 90, 'quantifier: str = "all"')]),
    "point_in_volume": ("PointInVolume follows one fixed point of the object (set per problem) in the reference "
                        "object's own frame and needs it inside a per-problem volume, such as a container's interior, "
                        "continuously for a per-problem number of simulated seconds, sampled at every physics step; "
                        "leaving the volume for one step restarts the interval, and an earlier pass is not kept.",
                        [("plugins/ader/action/custom/point_in_volume.py", 59, 65,
                          "Sampling never latches an earlier pass"),
                         ("plugins/ader/action/custom/point_in_volume.py", 154, 161,
                          "self._physics_ready = self._inside_seconds + 1e-10 >= self.hold_seconds")]),
    "ontop": ("Ontop compares world axis-aligned bounds at a single check: the bottom of the object's bounds must be "
              "within 0.02 m of the top of the support's bounds, and the overlap of their horizontal footprints must "
              "be at least a per-problem fraction (by default one half) of the largest face of the object's bounds.",
              [("plugins/ader/action/custom/ontop.py", 18, 18, 'area_denom="active", threshold=0.5'),
               ("plugins/ader/action/custom/ontop.py", 38, 42, "z_ok = abs(z_gap) <= 0.02"),
               ("plugins/ader/action/custom/ontop.py", 66, 85, "area_A = max(dx * dy, dx * dz, dy * dz)"),
               ("plugins/ader/action/custom/ontop.py", 100, 102, "self._done_flag = True")]),
})
# robocoliseum.evaluator_notes_season2_finemanip_version='v2' (2026-11-15 review): the Inside height note measured
# from the bottom of the scaled region (inside.py:113-118 lowers the top to aa_new[2] + height, aa_new being the
# scaled bounds), and the CoverPrecise and ThroughOpening kinds the phone and straw stages use.
S2_NOTES.update({
    "inside_height_v2": ("When an Inside region also sets a height above the container's bottom (per problem), the "
                         "region's top is lowered to that height above the region's bottom (the bottom of the "
                         "container's world bounds after the per-problem scaling about their centre), the other "
                         "bounds unchanged: the object's origin must be that low inside the container, so an object "
                         "resting on a lid, stuck in an opening or held above the container does not count.",
                         [("plugins/ader/action/custom/inside.py", 24, 30, "height_from_bottom"),
                          ("plugins/ader/action/custom/inside.py", 113, 118, "aa_new = mid - rescaled_size / 2"),
                          ("plugins/ader/action/custom/inside.py", 117, 118,
                           "bb_new[2] = min(bb_new[2], aa_new[2] + self._height_from_bottom)")]),
    "cover_precise": ("CoverPrecise projects sample points of the object's collision shape and of a target (the "
                      "reference object or another named object), both in the reference object's own frame, along "
                      "that frame's per-problem up axis, and needs the object's outline to cover at least a "
                      "per-problem fraction of the target's outline. A problem may also cap how far the object's "
                      "highest point rises above the target's highest point and require a per-problem axis of the "
                      "object to point along the up axis. It must hold on two consecutive evaluations; a miss "
                      "resets the count.",
                      [("plugins/ader/action/custom/precise.py", 93, 94, "Cover a target projection"),
                       ("plugins/ader/action/custom/precise.py", 36, 38, "if self._pass_frame >= 2:"),
                       ("plugins/ader/action/custom/precise_geometry.py", 111, 116, "ratio >= threshold")]),
    "through_opening": ("ThroughOpening needs the object's collision shape, in the reference object's own frame, to "
                        "pass through a per-problem opening: the shape must reach beyond both faces of the opening, "
                        "and wherever it crosses the opening its cross-section must lie inside the opening's outline. "
                        "Passing beside the opening, stopping short of its far face or lying wholly past it fails.",
                        [("plugins/ader/action/custom/opening_geometry.py", 94, 94,
                          "spans = minimum < lower - 1e-12 and maximum > upper + 1e-12"),
                         ("plugins/ader/action/custom/opening_geometry.py", 113, 113, "clearance >= -tolerance"),
                         ("plugins/ader/action/custom/through_opening.py", 98, 99,
                          "if self._pass_frame >= self.required_samples:")]),
})
# robocoliseum.evaluator_notes_season2_version='v2' (round 2, 2026-11-16): the Hang and PourVolume kinds of the
# crsemb hang and pour tasks. The Hang stable-check count is set by each problem (8 in every G2 problem at 083793f,
# well above the class default of 5) and is described as per-problem, as is the minimum height; the 1 cm tolerance
# is the class default and the value of every G2 problem. Gripper openness is stated as "fully open" rather than
# as the raw threshold (90% of the open joint value; measured open readings sit only about 1% above it).
S2_NOTES.update({
    "hang": ("Hang judges the named object at every check: its origin must be above a per-problem minimum height, "
             "and every gripper whose reference point is within 0.2 m of the object's origin must read at least 90% "
             "of its fully open angle on each jaw joint (a jaw stopped against the object short of that counts as "
             "still holding). The origin heights of a per-problem number of consecutive such checks, which can be "
             "well above the class default of 5, must then differ by at most 1 cm; a check that misses either "
             "condition clears the count, and the stage passes, and stays passed, at the check that completes it. "
             "Support and contact are not checked. So command the gripper fully open (-0.785) after the object "
             "hangs, keep it open, keep both grippers and anything else from touching or moving the object, and "
             "release early enough that the whole run of checks fits inside the stage's step limit.",
             [("plugins/ader/action/custom/hang.py", 19, 26, "makes no assumption about the support"),
              ("plugins/ader/action/custom/hang.py", 41, 50, "stable_checks=5"),
              ("plugins/ader/action/custom/hang.py", 67, 89,
               "if any(states.get(j, side_open) < self.open_ratio * side_open for j in side_joints):"),
              ("plugins/ader/action/custom/hang.py", 91, 112,
               "if len(self._heights) == self.stable_checks and spread <= self.tolerance:"),
              ("plugins/ader/action/action_parsing.py", 627, 631,
               "act = Hang(env, params[0], float(params[1]), *[float(p) for p in params[2:4]])")]),
    "pour_volume": ("PourVolume counts the liquid's particles at every check (224 particles per ml) and passes "
                    "only when all of these hold at the same check, with nothing carried over from earlier checks: "
                    "the count inside the receiver's cavity (within its inner wall radius, between its inner floor "
                    "and its rim) is inside a per-problem band (the target volume plus or minus about 5 ml); the cavity "
                    "counts of the last 6 checks differ by at most 10 particles, so the flow has stopped; the total "
                    "particle count is unchanged; the receiver is within 5 degrees of upright; and no particle is "
                    "stray. A particle is stray when it is outside the receiver's cavity and also outside a fixed envelope "
                    "around the source container (75 mm around its axis, from 15 mm below to 130 mm above its "
                    "origin, in its own frame, at its current pose; the envelope is not the source's interior and "
                    "includes its outer wall): particles in flight, above the rim, on the receiver's outside or on "
                    "the table away from the source are stray. Each check re-tests every particle "
                    "against the containers' current poses. A stage that reaches its step limit is cancelled and "
                    "scores 0; there is no partial credit for a near miss.",
                    [("plugins/ader/action/custom/pour_volume.py", 7, 9, "224 particles/ml"),
                     ("plugins/ader/action/custom/pour_volume.py", 71, 77, "SOURCE_ENVELOPE_RADIUS = 0.075"),
                     ("plugins/ader/action/custom/pour_volume.py", 324, 340, "stray = ~(in_jug | in_receiver)"),
                     ("plugins/ader/action/custom/pour_volume.py", 342, 353,
                      "self._done_flag = bool(in_range and settled and total_ok and upright and no_spill)"),
                     ("plugins/ader/action/custom/pour_volume.py", 404, 414, 'self.progress_info["SCORE"] = 0'),
                     ("plugins/ader/action/action_parsing.py", 508, 530,
                      '"<particle_obj>|<receiver_obj>|<source_obj>|<min>|<max>"')]),
})
# robocoliseum.evaluator_notes_season2_version='v3' (round 5, 2026-11-17): crsemb_v2 with the Hang note rewritten.
# Same checker facts; "keep ... from touching ... the object" is dropped (round 3/4 runs gave up after a fall), the
# 90% open threshold is stated with the command value, and a re-hang after a fall is allowed: the run clears on a
# failed check and the stage passes at whichever check completes a run (hang.py 91-112).
S2_NOTES["hang_v3"] = (
    "Hang judges the named object at every check: its origin must be above a per-problem minimum height, and every "
    "gripper whose reference point is within 0.2 m of the object's origin must read at least 90% of its fully open "
    "angle on each jaw joint (a jaw stopped against the object short of that counts as still holding). The origin "
    "heights of a per-problem number of consecutive such checks, which can be well above the class default of 5, "
    "must then differ by at most 1 cm; a check that misses either condition clears the count, and the stage passes, "
    "and stays passed, at the check that completes it. Support and contact are not checked. So command the gripper "
    "fully open (-0.785) once the object hangs, keep it open and still, and do not move the object during the run; "
    "release early enough that the whole run of checks fits inside the stage's step limit. A cleared count is not a "
    "lost stage: if the object falls or ends badly placed while steps remain, grasp it again, hang it again and "
    "release it fully open.",
    S2_NOTES["hang"][1])
# robocoliseum.evaluator_notes_pour_spawn (p2a, 2026-11-19): the PourVolume note with the frame corrected. pour_volume.py
# 139-157 and 295-297 take the receiver and source matrices from the root Xforms /Workspace/Objects/<obj>, whose
# placement physics never moves (the rigid body is <obj>/entity in both assets), so the cavity, the envelope and
# the tilt are those of the starting poses, not the current ones as "pour_volume" says.
S2_NOTES["pour_volume_spawn"] = (
    "PourVolume counts the liquid's particles at every check (224 particles per ml) and passes only when all of "
    "these hold at the same check, with nothing carried over from earlier checks: the count inside the receiver's "
    "cavity (within its inner wall radius, between its inner floor and its rim) is inside a per-problem band (the "
    "target volume plus or minus about 5 ml); the cavity counts of the last 6 checks differ by at most 10 particles, "
    "so the flow has stopped; the total particle count is unchanged; and no particle is stray. A particle is stray "
    "when it is outside the receiver's cavity and also outside a fixed envelope around the source container (75 mm "
    "around its axis, from 15 mm below to 130 mm above its origin; the envelope is not the source's interior and "
    "includes its outer wall). The cavity and the envelope stay where the two containers started: the checker reads "
    "their scene placements, which the physics never moves, not their current poses (its upright test of the "
    "receiver reads the same placement). So a receiver that has been pushed no longer contains the liquid in it as "
    "far as the check is concerned, and liquid in a source that is not back at its starting spot is stray, as are "
    "particles in flight, above the rim, on the receiver's outside or on the table. A stage that reaches its step "
    "limit is cancelled and scores 0; there is no partial credit for a near miss.",
    S2_NOTES["pour_volume"][1] + [("plugins/ader/action/custom/pour_volume.py", 139, 157,
                                   "return self.api_core._env_path(path)"),
                                  ("plugins/ader/action/custom/pour_volume.py", 295, 297,
                                   "M_s = self._world_matrix(self._prim_path(self.source_obj))")])
S2_FAMILIES = {
    "crsemb": ("cadence", "stages", "start", "stepout", "latch", "pickup", "liftup", "inside", "pushpull", "mixed",
               "rivet"),
    "finemanip": ("cadence", "stages", "start", "stepout", "latch", "pickup_latched", "inside", "inside_height",
                  "inbbox", "plug", "shaft", "rivet", "mixed", "inside_precise", "point_in_volume", "ontop"),
    "finemanip_v2": ("cadence", "stages", "start", "stepout", "latch", "pickup_latched", "inside", "inside_height_v2",
                     "inbbox", "plug", "shaft", "rivet", "mixed", "inside_precise", "cover_precise", "point_in_volume",
                     "through_opening", "ontop"),
    "crsemb_v2": ("cadence", "stages", "start", "stepout", "latch", "pickup", "liftup", "inside", "pushpull", "mixed",
                  "rivet", "hang", "pour_volume"),
    "crsemb_v3": ("cadence", "stages", "start", "stepout", "latch", "pickup", "liftup", "inside", "pushpull", "mixed",
                  "rivet", "hang_v3", "pour_volume"),
}
S2_FAMILY_BY_PREFIX = (("g2op_crsemb_", "crsemb"),)
S2_FINEMANIP_BY_PREFIX = (("g2crsb90d_finemanip_", "finemanip"),)


def season2_family(task, finemanip=False, finemanip_version="v1", version="v1"):
    """Season II track family of a task name, or None when not covered.

    ``finemanip`` (``robocoliseum.evaluator_notes_season2_finemanip``) adds ``S2_FINEMANIP_BY_PREFIX``;
    ``finemanip_version`` (``robocoliseum.evaluator_notes_season2_finemanip_version``) 'v2' maps it to
    ``finemanip_v2``; ``version`` (``robocoliseum.evaluator_notes_season2_version``) 'v2' maps crsemb to
    ``crsemb_v2`` and 'v3' to ``crsemb_v3``."""
    if not isinstance(task, str):
        return None
    prefixes = S2_FAMILY_BY_PREFIX + (S2_FINEMANIP_BY_PREFIX if finemanip else ())
    name = next((name for prefix, name in prefixes if task.startswith(prefix)), None)
    if name == "crsemb" and version in ("v2", "v3"):
        return "crsemb_" + version
    return "finemanip_v2" if name == "finemanip" and finemanip_version == "v2" else name


def _season2_text(name, profile, stage_budget, pour_spawn_frame=False):
    lines = [S2_HEADER]
    for key in S2_FAMILIES[name]:
        if profile == "v4a" and key in V4A_OMIT and not (key == "cadence" and stage_budget == "off"):
            continue
        if key == "pour_volume" and pour_spawn_frame:
            key = "pour_volume_spawn"
        lines.append(f"- {S2_NOTES[key][0]}")
    return "\n".join(lines)


def notes_text(task, profile="v3", stage_budget="off", g2_liftup=False, season2=False, season2_finemanip=False,
               season2_finemanip_version="v1", season2_version="v1", pour_spawn_frame=False):
    """Model-visible notes for the task's family; '' when the family is not covered.

    Citations stay in ``NOTES`` (see ``citation``) and are not sent. ``profile``
    is ``robocoliseum.w34_profile``; 'v4a' applies ``V4A_OMIT``/``V4A_TEXT``, except that
    'cadence' is kept when ``stage_budget`` (``robocoliseum.stage_budget``) is 'off',
    since then no other channel states the s-1 rule. ``g2_liftup``
    (``robocoliseum.evaluator_notes_g2_liftup``) replaces the LiftUp note with ``G2_LIFTUP``.
    ``season2`` (``robocoliseum.evaluator_notes_season2``) covers the Season II prefixes in
    ``S2_FAMILY_BY_PREFIX`` with ``S2_NOTES``; Season I families are unchanged. ``season2_finemanip``
    (``robocoliseum.evaluator_notes_season2_finemanip``) also covers ``S2_FINEMANIP_BY_PREFIX``, only with ``season2``;
    ``season2_finemanip_version`` 'v2' uses ``S2_FAMILIES['finemanip_v2']`` there; ``season2_version``
    (``robocoliseum.evaluator_notes_season2_version``) 'v2' uses ``S2_FAMILIES['crsemb_v2']``.
    ``pour_spawn_frame`` (``robocoliseum.evaluator_notes_pour_spawn``) replaces the PourVolume note of those families with
    ``S2_NOTES['pour_volume_spawn']``.
    """
    name = family(task)
    if name is None:
        s2_family = (season2_family(task, season2_finemanip, season2_finemanip_version, season2_version)
                     if season2 else None)
        if s2_family is not None:
            return _season2_text(s2_family, profile, stage_budget, pour_spawn_frame)
        return ""
    lines = [HEADER]
    for key in FAMILIES[name]:
        if key == "liftup" and g2_liftup:
            lines.append(f"- {G2_LIFTUP[0]}")
        elif profile == "v4a":
            if key in V4A_OMIT and not (key == "cadence" and stage_budget == "off"):
                continue
            lines.append(f"- {V4A_TEXT.get(key, NOTES[key][0])}")
        else:
            lines.append(f"- {NOTES[key][0]}")
    return "\n".join(lines)
