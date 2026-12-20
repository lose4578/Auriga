"""Whole-subtask delegation to an external closed-loop policy (WALL-OSS via XPolicyLab).

The actor stays the planner. When it judges a subtask worth handing over it calls
``robot_policy_delegate``; this module then runs the policy's own loop:

    capture native inputs -> infer a chunk -> execute up to replan_steps rows as
    one EEChunkAction through Harness.execute -> repeat

until the step budget is spent, the episode ends, the policy fails or times out,
a chunk is not completed (including a native IK safety stop), the run is
stopping, the native budget is exhausted, or, at a supervised gate, the camera
supervisor (runtime/policy/progress_monitor.py) judges the subtask done or the
progress not as expected. Every chunk is an ordinary recorded
action with its own request, receipt and terminal observation; nothing bypasses
the single physical admission point. Policy inputs (raw RGB and EE state) go only
to the policy bridge. The actor receives a compact receipt plus the final
observation; evaluator state and success are never reported.

Each delegation is logged for gate research: ``policy_delegation_request`` and
``policy_delegation_receipt`` records, and ``policy_delegation.started`` /
``policy_delegation.finished`` events (source ``policy_delegation``) carrying the
correlation (thread, turn, tool call), the arguments, the outcome, steps and the
actor token-usage snapshot at both ends. See docs/design/policy-delegation.md.
"""
import inspect
import json
import math
import time

from ...core.contracts import canonical, digest, new_id
from ...core.presentation.feedback_delivery import execution_unconfirmed
from ...core.tool_output import StructuredText, ToolResponse, output_contract_error
from ...cortex.context import atom_delegation_gate
from ...cortex.context.delegation_gate import (atom_l1_monitor_every_chunks, atom_l1_whole_step,
                                                   atom_l1_whole_step_narrow_own, call_budget, fixed_budget,
                                                   level_fields, motions_only, replan_steps, requires_instruction,
                                                   supervised)
from . import atom_levels, trajectory_fusion
from .gripper_events import (ARX_MAX_OPENING_M, CLOSED_AT_MOST, SIDES, GripperTracker,
                             measured_gripper_state, verify_physical_close)
from ...robot.model.arx_contract import EE_CHUNK_POSE_CONVENTION, FRAME_ID
from ...robot.motion.ee_chunk_motion import clamp_passive_arms
from .confidence_signals import (assess_chunk_health, build_rejection_diagnostics, calibrate_probability,
                                 compute_mc_remaining_steps, extract_handoff_state, select_replan_steps,
                                 should_run_adaptive_monitor)
from .progress_monitor import GptProgressMonitor, SEQUENCE_HISTORY
from .policy_capture import capture_path, capture_summary, discard_policy_capture, keep_final_head

# Camera-supervisor stops (runtime/policy/progress_monitor.py); like max_policy_steps they end a delegation as finished.
MONITOR_STOP_REASONS = ("monitor_done", "monitor_takeover")
# wall_oss.atom_level_updates = gripper: the last motion of the call's motion list ended with a gripper event.
MOTIONS_DONE = "motions_done"
FINISHED_STOP_REASONS = ("max_policy_steps", "episode_ended", "native_budget_exhausted", MOTIONS_DONE,
                         *MONITOR_STOP_REASONS)
CAMERA_IDS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

# Atom Synergy v4 explicit physical-unit thresholds & limits (all opt-in via WallOssConfig).
SUBTASK_QUEUE_MIN_REMAINING_STEPS = 40
SUBTASK_QUEUE_ALLOWED_KEYS = frozenset((
    "sub_task", "left_arm_motion", "right_arm_motion",
    "left_arm_ends_on", "right_arm_ends_on", "next_motions",
    "delegation_mode", "lock_passive_arm", "omit_global_task", "subtask_note",
))
PASSIVE_HOLDING_APERTURE_MAX_M = 0.071      # ~80% of 0.0888 m ARX max opening (below open threshold; holds objects)
PASSIVE_HOLDING_CMD_MAX = CLOSED_AT_MOST    # 0.80 normalized gripper command ceiling for closed/holding jaw
ARM_ARBITRATION_ACTIVE_MIN_DISP_M = 0.04
ARM_ARBITRATION_DEAD_ACTIVE_DISP_M = 0.025
ARM_ARBITRATION_DEAD_PASSIVE_DISP_M = 0.06
ARM_ARBITRATION_ABORT_ACTIVE_DISP_M = 0.02
EMPTY_CLOSE_APERTURE_MAX_NORM = 0.025       # ~2.2 mm empty-jaw floor
EMPTY_CLOSE_RECOVERY_STEPS = 12             # 0.48 s at 25 Hz
EMPTY_CLOSE_MIN_BUDGET_REMAINING = 48
COARSE_TRANSPORT_MIN_TRAVEL_M = 0.05        # >= 5 cm transport before kinematic arrival settle applies
COARSE_TRANSPORT_SETTLE_DISP_M = 0.020      # < 2 cm/chunk hover deceleration threshold
ADAPTIVE_BUDGET_MAX_HAZARD = 0.18
ADAPTIVE_BUDGET_MIN_RAW_Q = 0.45

POLICY_IDENTITY = dict(policy="wall-oss-1.0-lite-robodojo", protocol="xpolicylab-ws", adapter="WallX",
                       action_space="native dual-arm EE pose (xyz + qwxyz, env_origin) and gripper opening")
ATOM_POLICY_IDENTITY = dict(POLICY_IDENTITY, policy="stellarvla-atom-robodojo", adapter="Atom")


def _omits_global_task(settings):
    """wall_oss.atom_global_task = omit (gate atom_l1_v1): the policy reads the Sub Task and Atom Task only."""
    return getattr(settings, "atom_global_task", "send") == "omit"


def _motion_list(settings):
    """wall_oss.atom_level_updates = gripper at gate atom_l1_v1: a call carries the motions of one step (next_motions)."""
    return motions_only(settings.gate) and getattr(settings, "atom_level_updates", "fixed") == "gripper"


# wall_oss.atom_l1_min_motions / atom_l1_hold_steps restore the earlier harness's (0a55aaf) minimum motions per call and
# hold items; with atom_level_updates = gripper they are on by default (2 and 24). With 1 and 0 (or in another mode)
# nothing below changes the call, its records or its texts.
def _min_motions(settings):
    """wall_oss.atom_l1_min_motions (with a motion list): the least number of motion items a call gives."""
    return getattr(settings, "atom_l1_min_motions", 1) if _motion_list(settings) else 1


def _holds(settings):
    """wall_oss.atom_l1_hold_steps > 0 (with a motion list): a next_motions item may be a hold item
    (runtime/policy/atom_levels.is_hold)."""
    return _motion_list(settings) and (getattr(settings, "atom_l1_hold_steps", 0) or 0) > 0


def _hold_steps(settings):
    """Executed policy steps of a hold item: wall_oss.atom_l1_hold_steps."""
    return settings.atom_l1_hold_steps


def policy_identity(settings):
    """Provenance of the policy behind wall_oss.server_url (wall_oss.adapter)."""
    return ATOM_POLICY_IDENTITY if getattr(settings, "adapter", "wallx") == "atom" else POLICY_IDENTITY


def _request(args, settings, native_remaining=None, *, _in_queue=False):
    if args.get("omit_global_task") is not None and not getattr(settings, "atom_per_call_omit", True):
        # wall_oss.atom_per_call_omit = false: the field is not offered (schema, field help) and a call that still
        # passes it is refused here, before anything is recorded; wall_oss.atom_global_task is unaffected. Evidence
        # (2026-12-05, 180-case benchmark in which only the Atom policy moves the arms and the actor writes the texts,
        # harness 0c08a93 vs the previous harness, which had no such field): the actor set omit_global_task in 110 of
        # 604 calls. In later calls of an episode the arm told to move travelled < 3 cm in the first 32 policy steps in
        # 22.8% of the calls with the field vs 10.0% without, and two of the three lost bottle-into-dustbin episodes
        # had it in their first call. The switch removes the per-call choice so that every call reads the run's
        # Global Task setting.
        raise ValueError("omit_global_task_unavailable_at_this_setting: the run sets whether the task instruction is "
                         "sent; leave omit_global_task out")
    listed = _motion_list(settings)
    if args.get("next_motions") is not None and not listed:
        raise ValueError("next_motions_unavailable_at_this_setting: give one motion per call")
    if not listed and any(args.get(name) is not None for name in atom_levels.END_FIELDS):
        raise ValueError("arm_ends_on_unavailable_at_this_setting: give the arm motions only")
    # wall_oss.atom_level_updates = gripper: n motion items get n times the single-motion budget (same share rule).
    synergy = bool(getattr(settings, "atom_synergy", False))
    synergy_v4 = bool(getattr(settings, "atom_synergy_v4", False))
    max_next = atom_levels.MAX_NEXT_MOTIONS_SYNERGY if (synergy or synergy_v4) else atom_levels.MAX_NEXT_MOTIONS
    following = (atom_levels.normalize_next_motions(args.get("next_motions"), holds=_holds(settings), max_items=max_next)
                 if listed else [])
    synergy_fields = ("delegation_mode", "lock_passive_arm", "supervision_mode", "min_confidence")
    if not (synergy or synergy_v4) and any(args.get(name) is not None for name in synergy_fields):
        raise ValueError("synergy_fields_unavailable_at_this_setting")
    if args.get("subtask_queue") is not None:
        if _in_queue:
            raise ValueError("invalid_subtask_queue: nested subtask_queue is not allowed")
        if not synergy_v4:
            raise ValueError("subtask_queue_unavailable_at_this_setting")
    motions = 1 + len(following)
    pure_vla = getattr(settings, "atom_pareto_tier", None) == "pure_vla"
    fixed = call_budget(settings, native_remaining, motions) if listed else call_budget(settings, native_remaining)
    # At a supervised gate the run fixes the budget from the remaining native budget; a supplied value is ignored.
    if pure_vla and fixed is None:
        bound = max(settings.max_policy_steps, settings.call_budget_max_steps)
        default_pure = min(bound, native_remaining) if isinstance(native_remaining, int) and native_remaining > 0 else bound
        budget = args.get("max_policy_steps", default_pure)
    else:
        budget = fixed if fixed is not None else args.get("max_policy_steps",
                                                          min(settings.default_policy_steps, settings.max_policy_steps))
        bound = settings.call_budget_max_steps * motions if fixed_budget(settings.gate) else settings.max_policy_steps
    if type(budget) is not int or not 1 <= budget <= bound:
        raise ValueError(f"invalid_max_policy_steps: expected integer 1..{bound}")
    if requires_instruction(settings.gate) and not (isinstance(args.get("instruction"), str) and args["instruction"].strip()):
        if settings.gate == atom_delegation_gate.GATE_L3L2:
            raise ValueError("instruction_required: write the step in progress as one sentence")
        if settings.gate == "naive_atomic_v1":
            raise ValueError("instruction_required: write one plain-English atomic or single-object manipulation command")
        raise ValueError("instruction_required: write the policy instruction (native task wording or one object's complete action)")
    request = dict(observation_id=args["observation_id"], instruction=args.get("instruction"),
                   subtask_note=args.get("subtask_note"), max_policy_steps=budget)
    if level_fields(settings.gate):
        # atom_levels_v1: the Global Task is the native task text; the actor writes only the optional level fields.
        if args.get("instruction") is not None:
            raise ValueError("instruction_not_used_at_this_gate: give sub_task and left_arm_motion / right_arm_motion"
                             if motions_only(settings.gate) else
                             "instruction_not_used_at_this_gate: give sub_task / left_arm_motion / right_arm_motion")
        if motions_only(settings.gate):
            # atom_l1_v1: arm motions per call, sent with its step and the native task text (all three levels;
            # L2 + L1 only under wall_oss.atom_global_task = omit).
            if args.get("sub_task") is None:
                raise ValueError("sub_task_required: give the step this motion belongs to")
            if args.get("left_arm_motion") is None and args.get("right_arm_motion") is None:
                raise ValueError("arm_motion_required: give left_arm_motion and/or right_arm_motion")
        normalized_levels = atom_levels.normalize(args)  # validate before admission; scrubbed again when admitted
        if motions_only(settings.gate) and all(v is None for v in atom_levels.item_atom(normalized_levels).values()):
            raise ValueError("arm_motion_required: give at least one active arm motion (both arms cannot be Keep still)")
        request.update({name: args.get(name) for name in atom_levels.FIELDS})
        if "omit_global_task" in args and args["omit_global_task"] is not None:
            if type(args["omit_global_task"]) is not bool:
                raise ValueError("invalid_omit_global_task: expected a boolean")
            if args["omit_global_task"] and not normalized_levels.get("sub_task") and not atom_levels.has_atom(normalized_levels):
                raise ValueError("atom_omit_global_task_requires_a_sub_task_or_atom_task")
            request["omit_global_task"] = args["omit_global_task"]
        if listed:
            # The first motion's declared end events (left_arm_ends_on / right_arm_ends_on), then the following items.
            request.update(atom_levels.normalize_ends(args))
            if _min_motions(settings) > 1:
                # wall_oss.atom_l1_min_motions = 2 (earlier harness): the first motion and at least one
                # following item (or, with wall_oss.atom_l1_hold_steps > 0, a hold item).
                error = atom_levels.min_motions_error(motions, _min_motions(settings), _holds(settings))
                if error is not None:
                    raise ValueError(error)
            request["next_motions"] = following
        if synergy or synergy_v4:
            if args.get("delegation_mode") is not None:
                if args["delegation_mode"] not in atom_delegation_gate.DELEGATION_MODES:
                    raise ValueError("invalid_delegation_mode: expected whole_step or coarse_handoff")
                request["delegation_mode"] = args["delegation_mode"]
            if (synergy_v4 and request.get("delegation_mode") == "coarse_handoff"
                    and motions > atom_delegation_gate.MAX_COARSE_HANDOFF_MOTIONS_V4):
                raise ValueError("invalid_coarse_handoff_motions: coarse_handoff allows 1 or 2 motions "
                                 "(grasp, or grasp + coarse transport)")
            if args.get("lock_passive_arm") is not None:
                if type(args["lock_passive_arm"]) is not bool:
                    raise ValueError("invalid_lock_passive_arm: expected a boolean")
                request["lock_passive_arm"] = args["lock_passive_arm"]
            if args.get("supervision_mode") is not None:
                if args["supervision_mode"] not in atom_delegation_gate.SUPERVISION_MODES:
                    raise ValueError("invalid_supervision_mode: expected adaptive, every_chunk or terminal_only")
                request["supervision_mode"] = args["supervision_mode"]
            if args.get("min_confidence") is not None:
                val = args["min_confidence"]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= float(val) <= 1.0:
                    raise ValueError("invalid_min_confidence: expected a number in [0.0, 1.0]")
                request["min_confidence"] = float(val)
        if synergy_v4 and args.get("subtask_queue") is not None:
            raw_queue = args["subtask_queue"]
            if not isinstance(raw_queue, list):
                raise ValueError("invalid_subtask_queue: expected an array of subtask objects")
            if len(raw_queue) > atom_delegation_gate.MAX_SUBTASK_QUEUE_SYNERGY_V4:
                raise ValueError(f"invalid_subtask_queue: at most {atom_delegation_gate.MAX_SUBTASK_QUEUE_SYNERGY_V4} "
                                 "follow-up subtasks are allowed")
            validated_queue = []
            for idx, item in enumerate(raw_queue):
                if not isinstance(item, dict):
                    raise ValueError(f"invalid_subtask_queue[{idx}]: expected an object")
                extra_keys = sorted(set(item) - SUBTASK_QUEUE_ALLOWED_KEYS)
                if extra_keys:
                    raise ValueError(f"invalid_subtask_queue[{idx}]: unexpected fields {', '.join(extra_keys)}")
                note = item.get("subtask_note")
                if note is not None and (not isinstance(note, str) or not 1 <= len(note) <= 1000):
                    raise ValueError(f"invalid_subtask_queue[{idx}]: invalid_subtask_note: expected 1..1000 chars")
                try:
                    sub_req = _request(dict(item, observation_id=args["observation_id"]), settings,
                                       native_remaining, _in_queue=True)
                except ValueError as err:
                    raise ValueError(f"invalid_subtask_queue[{idx}]: {err}") from None
                # Store normalized caller intent (budget & observation_id are computed fresh right before execution).
                entry = {k: sub_req[k] for k in SUBTASK_QUEUE_ALLOWED_KEYS if k in sub_req}
                validated_queue.append(entry)
            request["subtask_queue"] = validated_queue
        points = _grasp_points(args, settings, request)
        if points:
            request["grasp_points"] = points
    elif any(args.get(name) is not None for name in atom_levels.FIELDS) or args.get("omit_global_task") is not None:
        raise ValueError("task_level_fields_unavailable_at_this_gate")
    return request


def _grasp_points(args, settings, request):
    """wall_oss.atom_grasp_snap != off: {side: [x, y, z]} from left_grasp_point_m / right_grasp_point_m, each only for an
    arm whose first motion ends on close. Refused when the setting is off."""
    given = {side: args.get(f"{side}_grasp_point_m") for side in ("left", "right")}
    given = {side: value for side, value in given.items() if value is not None}
    if not given:
        return {}
    if getattr(settings, "atom_grasp_snap", "off") == "off":
        raise ValueError("grasp_point_unavailable_at_this_setting: leave left_grasp_point_m / right_grasp_point_m out")
    points = {}
    for side, value in given.items():
        if (not isinstance(value, list) or len(value) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 3 for v in value)):
            raise ValueError(f"invalid_{side}_grasp_point_m: expected [x, y, z] in metres")
        if request.get(f"{side}_arm_ends_on") != "close":
            raise ValueError(f"invalid_{side}_grasp_point_m: only for an arm whose first motion ends on close")
        points[side] = [float(v) for v in value]
    return points


def _stored(harness, delegation_id):
    request = harness.store.read("policy_delegation_request", delegation_id)
    try:
        receipt = harness.store.read("policy_delegation_receipt", delegation_id)
    except KeyError:
        # Started but never finished (for example the gateway restarted mid-loop).
        receipt = dict(delegation_id=delegation_id, status="unknown", stop_reason="chunk_unknown",
                       stop_detail="delegation_has_no_terminal_receipt")
    return _result(harness, request["public"], receipt)


def _result(harness, request, receipt):
    current = harness.latest["observation_id"] if harness.latest else None
    return dict(request=request, receipt=receipt, current_observation_id=current,
                result_observation_is_current=current is not None and receipt.get("final_observation_id") == current)


def _last_action(row):
    if row is None:
        return None
    return {side: dict(position_m=row[side + "_ee_pose"][:3], quaternion_wxyz=row[side + "_ee_pose"][3:],
                       gripper_command=row[side + "_ee_joint_state"][0]) for side in ("left", "right")}


def _stop_from_bridge(error):
    return ("policy_timeout" if getattr(error, "timeout", False) else "policy_error", str(error)[:500])


def _euclid3(a, b):
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _discard_pending(pending):
    for item in pending:
        discard_policy_capture(item)
    pending.clear()


def _measured_aperture_m(robot_state, side):
    """Measured gripper opening in metres for ``side``, or None when unavailable."""
    ap_norm, _ = measured_gripper_state(robot_state, side)
    if ap_norm is not None:
        return float(ap_norm) * ARX_MAX_OPENING_M
    arms = (robot_state or {}).get("arms") or {}
    gripper = (arms.get(side) or {}).get("gripper") or {}
    norm = gripper.get("opening_normalized")
    if isinstance(norm, (int, float)) and not isinstance(norm, bool) and math.isfinite(norm):
        return float(norm) * ARX_MAX_OPENING_M
    return None


def _is_passive_arm_holding(robot_state, lock_targets, side):
    """Physical Holding Guard for M2 arm arbitration: True when ``side`` gripper is closed/holding an object.

    Checks both measured jaw aperture (< PASSIVE_HOLDING_APERTURE_MAX_M = 0.071 m, covering any object held below
    full open including < 0.045 m) and commanded gripper state (<= PASSIVE_HOLDING_CMD_MAX = 0.80).
    """
    ap_m = _measured_aperture_m(robot_state, side)
    cmd_norm = None
    arms = (robot_state or {}).get("arms") or {}
    gripper = (arms.get(side) or {}).get("gripper") or {}
    for key in ("goal_normalized", "command_normalized"):
        val = gripper.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            cmd_norm = float(val)
            break
    if cmd_norm is None and isinstance(lock_targets, dict) and side in lock_targets:
        joint = (lock_targets[side] or {}).get("ee_joint_state")
        if isinstance(joint, (list, tuple)) and joint and isinstance(joint[0], (int, float)) and not isinstance(joint[0], bool):
            cmd_norm = float(joint[0])
    holding = (ap_m is not None and ap_m < PASSIVE_HOLDING_APERTURE_MAX_M) or (
        cmd_norm is not None and cmd_norm <= PASSIVE_HOLDING_CMD_MAX
    )
    info = {}
    if ap_m is not None:
        info["passive_aperture_m"] = round(ap_m, 5)
    if cmd_norm is not None:
        info["passive_gripper_command"] = round(cmd_norm, 4)
    return holding, info


def _chunk_arm_disp_m(rows, side, ref_targets=None):
    """Max 3D EE translation range (m) for ``side`` on raw unclamped chunk ``rows``."""
    pose_key = f"{side}_ee_pose"
    positions = [r[pose_key][:3] for r in rows if isinstance(r, dict) and pose_key in r and len(r[pose_key]) >= 3]
    if not positions:
        return 0.0
    row0 = positions[0]
    disp = max(_euclid3(p, row0) for p in positions)
    if isinstance(ref_targets, dict) and side in ref_targets:
        ref_pose = (ref_targets[side] or {}).get("ee_pose")
        if isinstance(ref_pose, (list, tuple)) and len(ref_pose) >= 3:
            disp = max(disp, max(_euclid3(p, ref_pose[:3]) for p in positions))
    return float(disp)


def _swap_atom(atom_dict):
    """Swap left <-> right entries in an Atom Task dict without mutating the input."""
    out = dict(left=atom_dict.get("right"), right=atom_dict.get("left"))
    if "left_described" in atom_dict or "right_described" in atom_dict:
        if "right_described" in atom_dict:
            out["left_described"] = atom_dict["right_described"]
        if "left_described" in atom_dict:
            out["right_described"] = atom_dict["left_described"]
    return out


def _swap_ends(ends_dict):
    """Swap left <-> right declared gripper end events without mutating the input."""
    return dict(left=ends_dict.get("right", "none"), right=ends_dict.get("left", "none"))


def _infer_policy(policy, paths, instruction, task_instruction, current, atom, mc, *, counterfactual=False):
    """Invoke ``policy.infer`` preserving exact legacy kwargs when ``counterfactual=False``."""
    extra = dict(mc)
    if counterfactual:
        try:
            sig = inspect.signature(policy.infer)
            params = sig.parameters.values()
            if ("counterfactual" in sig.parameters
                    or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)):
                extra["counterfactual"] = True
        except (TypeError, ValueError):
            pass
    if current is not None:
        return policy.infer(paths, instruction, task_instruction, task_levels=current, **extra)
    if atom:
        return policy.infer(paths, instruction, task_instruction, **extra)
    return policy.infer(paths, instruction)


def _motion_open_grippers(harness, lock_targets):
    """Capture motion-start open gripper values per arm (floored at 0.95 for reliable reopen)."""
    init_g = _initial_grippers(harness)
    out = {}
    for side in SIDES:
        val = init_g.get(side)
        if val is None and isinstance(lock_targets, dict) and side in lock_targets:
            joint = (lock_targets[side] or {}).get("ee_joint_state")
            if isinstance(joint, (list, tuple)) and joint and isinstance(joint[0], (int, float)):
                val = float(joint[0])
        out[side] = min(1.0, max(0.95, float(val))) if isinstance(val, (int, float)) and val >= 0.85 else 1.0
    return out


def _build_empty_close_recovery_rows(current_poses, lock_targets, close_arms, open_grippers,
                                     lift_m, steps_count, lock_passive):
    """Build deterministic ``steps_count``-row micro-recovery EE chunk: open active jaw & lift +Z by ``lift_m``."""
    rows = []
    n = max(1, int(steps_count))
    open_ramp = min(4, n)
    for k in range(n):
        frac_z = (k + 1) / float(n)
        frac_g = min(1.0, (k + 1) / float(open_ramp))
        row = {}
        for side in SIDES:
            if side in close_arms:
                base_pose = list(current_poses[side]["ee_pose"])
                base_g = float(current_poses[side]["ee_joint_state"][0])
                target_g = float(open_grippers.get(side, 1.0))
                pose = [base_pose[0], base_pose[1], base_pose[2] + float(lift_m) * frac_z,
                        base_pose[3], base_pose[4], base_pose[5], base_pose[6]]
                g_val = base_g + (target_g - base_g) * frac_g
                row[f"{side}_ee_pose"] = pose
                row[f"{side}_ee_joint_state"] = [min(1.0, max(0.0, g_val))]
            else:
                src = (lock_targets[side] if (lock_passive and side in lock_targets) else current_poses[side])
                row[f"{side}_ee_pose"] = [float(v) for v in src["ee_pose"]]
                row[f"{side}_ee_joint_state"] = [float(src["ee_joint_state"][0])]
        rows.append(row)
    return rows


_NON_PROGRESS_STOP_REASONS = ("monitor_takeover", "atom_low_confidence")


def _trailing_zero_progress_calls(prior_calls):
    """Count consecutive trailing prior calls in the episode that completed 0 subtasks."""
    count = 0
    if isinstance(prior_calls, list):
        for entry in reversed(prior_calls):
            if not isinstance(entry, dict) or entry.get("stop_reason") not in _NON_PROGRESS_STOP_REASONS:
                break
            qs = entry.get("queue_summary")
            if isinstance(qs, dict) and (qs.get("completed_subtasks") or 0) > 0:
                break
            count += 1
    return count


def _consecutive_non_progress_count(receipt, prior_calls):
    """Count consecutive trailing non-progress outcomes (monitor_takeover / atom_low_confidence) including ``receipt``."""
    if receipt.get("stop_reason") not in _NON_PROGRESS_STOP_REASONS:
        return 0
    queue_summary = receipt.get("queue_summary")
    if isinstance(queue_summary, dict) and (queue_summary.get("completed_subtasks") or 0) > 0:
        # At least one earlier subtask in this call completed cleanly before the terminal failure.
        return 1
    return 1 + _trailing_zero_progress_calls(prior_calls)


def _build_next_action_guidance(receipt, settings, prior_calls=None):
    """Factual Synergy v4.1/v6 handoff, partial-queue, & circuit-breaker guidance."""
    if not getattr(settings, "atom_synergy_v4", False):
        return None
    reason = receipt.get("stop_reason")
    mode = receipt.get("delegation_mode")
    queue_summary = receipt.get("queue_summary")
    pending = (queue_summary or {}).get("pending_subtasks") or []
    completed_n = int((queue_summary or {}).get("completed_subtasks") or 0)
    total_n = int((queue_summary or {}).get("total_subtasks") or 0)
    max_np = getattr(settings, "atom_max_non_progress_calls", None)
    consecutive_non_progress = _consecutive_non_progress_count(receipt, prior_calls)
    breaker_engaged = (isinstance(max_np, int) and max_np > 0 and consecutive_non_progress >= max_np)
    parts = []
    if completed_n > 0 and (pending or reason in _NON_PROGRESS_STOP_REASONS):
        parts.append(
            f"Queued subtask(s) 0..{completed_n - 1} ({completed_n} of {total_n}) already completed cleanly — "
            "do NOT redo or re-verify them."
        )
    if mode == "coarse_handoff" and reason in (MOTIONS_DONE, "monitor_done", "max_policy_steps"):
        parts.append(
            "Coarse handoff returned with handoff_state; use robot_action + geometry_query for the "
            "terminal alignment or insertion (final 0.02..0.05 m), then resume robot_policy_delegate "
            "for remaining independent items/subtasks."
        )
    elif reason == "passive_arm_conflict":
        parts.append(
            "Chunk-0 passive-arm conflict aborted at 0 steps (see receipt.arm_arbitration). Re-delegate with "
            "the other arm active, omit lock_passive_arm (or set lock_passive_arm=false for bimanual steps), "
            "or execute this step directly with robot_action."
        )
    elif reason in _NON_PROGRESS_STOP_REASONS:
        if breaker_engaged:
            parts.append(
                f"Delegation circuit-breaker engaged after {consecutive_non_progress} consecutive 0-completion "
                "delegations: do NOT call robot_policy_delegate again in this episode; execute the current and "
                "remaining subtasks directly with geometry_query + batched robot_action."
            )
        elif consecutive_non_progress >= 2:
            parts.append(
                "Consecutive policy delegations ended without completion; finish the current motion phase "
                "directly with robot_action to conserve remaining native steps, and delegate again only for "
                "a clearly separate fluid pick-and-place object."
            )
        elif reason == "monitor_takeover":
            parts.append(
                "Supervisor requested takeover on this subtask; finish THIS failed subtask directly with "
                "robot_action, and for the rest of the episode do steps like it yourself; "
                "robot_policy_delegate remains available for steps that are not like it."
            )
        else:
            parts.append(
                "Policy confidence gate rejected this subtask; execute THIS subtask directly with "
                "robot_action rather than re-delegating the same motion, then resume "
                "robot_policy_delegate for separate independent objects or distinct fluid subtasks."
            )
    if pending:
        n_rem = len(pending)
        if breaker_engaged or consecutive_non_progress >= 2:
            parts.append(
                f"{n_rem} queued subtask(s) remain pending in receipt.queue_summary.pending_subtasks; "
                "complete them directly with batched robot_action rather than re-probing robot_policy_delegate."
            )
        elif not parts:
            parts.append(
                f"Subtask queue paused with {n_rem} pending subtask(s) remaining in receipt.queue_summary.pending_subtasks; "
                "finish the stopped subtask directly with robot_action if incomplete, then resume "
                "robot_policy_delegate for remaining independent subtasks."
            )
        elif reason == "monitor_takeover":
            parts.append(
                f"{n_rem} queued subtask(s) remain pending in receipt.queue_summary.pending_subtasks; "
                "do the pending ones that are steps like the failed one yourself, and resume the others via "
                "robot_policy_delegate once this step is complete."
            )
        else:
            parts.append(
                f"{n_rem} queued subtask(s) remain pending in receipt.queue_summary.pending_subtasks; "
                "resume them via robot_policy_delegate for separate independent objects once this step is complete."
            )
    return " ".join(parts) if parts else None


def _compact_subtask_receipt(index, sub_task, sub_receipt):
    """Compact per-subtask receipt summary stored in receipt['queue_summary']['per_subtask_receipts']."""
    entry = dict(
        index=index,
        sub_task=sub_task,
        status=sub_receipt.get("status"),
        stop_reason=sub_receipt.get("stop_reason"),
        stop_detail=sub_receipt.get("stop_detail"),
        policy_steps_used=sub_receipt.get("policy_steps_used"),
        max_policy_steps=sub_receipt.get("max_policy_steps"),
        inference_calls=sub_receipt.get("inference_calls"),
        delegation_mode=sub_receipt.get("delegation_mode"),
    )
    if "motions_given" in sub_receipt:
        entry["motions_given"] = sub_receipt["motions_given"]
        entry["motion_reached"] = sub_receipt.get("motion_reached")
    if "arm_arbitration" in sub_receipt:
        entry["arm_arbitration"] = sub_receipt["arm_arbitration"]
    if sub_receipt.get("empty_close_retries"):
        entry["empty_close_retries"] = sub_receipt["empty_close_retries"]
    if sub_receipt.get("adaptive_budget_extended_steps"):
        entry["adaptive_budget_extended_steps"] = sub_receipt["adaptive_budget_extended_steps"]
    if isinstance(sub_receipt.get("atom_mc"), dict):
        mc = sub_receipt["atom_mc"]
        entry["atom_mc_first"] = mc.get("calibrated_first") if "calibrated_first" in mc else mc.get("q_l2_first")
    return entry


def _prepare_queued_subtask(harness, settings, base_delegation_id, subtask_idx, item, native_text,
                            parent_supervision_mode, parent_min_confidence):
    """Build fresh request/public/levels/motions for queued subtask ``subtask_idx`` (>0) from current observation."""
    obs_id = harness.latest["observation_id"]
    native_remaining = harness.action_budget().get("native_steps_remaining")
    sub_args = dict(item, observation_id=obs_id)
    if parent_supervision_mode is not None and "supervision_mode" not in sub_args:
        sub_args["supervision_mode"] = parent_supervision_mode
    if parent_min_confidence is not None and "min_confidence" not in sub_args:
        sub_args["min_confidence"] = parent_min_confidence
    sub_req = _request(sub_args, settings, native_remaining, _in_queue=True)
    chosen = atom_levels.normalize(sub_req, harness.actor_presentation.present_text)
    wired = atom_levels.wire(native_text, chosen)
    call_omit_global_task = _omits_global_task(settings)
    if sub_req.get("omit_global_task") is not None:
        call_omit_global_task = sub_req["omit_global_task"]
        wired["omit_global_task"] = call_omit_global_task
    max_next = atom_levels.MAX_NEXT_MOTIONS_SYNERGY
    following = atom_levels.normalize_next_motions(sub_req.get("next_motions"),
                                                   harness.actor_presentation.present_text,
                                                   holds=_holds(settings), max_items=max_next)
    motions = [wired["atom"]] + [atom_levels.item_atom(m) for m in following]
    ends = [atom_levels.item_ends(sub_req)] + [atom_levels.item_ends(m) for m in following]
    holds = ([False] + [atom_levels.is_hold(m) for m in following]) if _holds(settings) else None
    instruction = harness.actor_presentation.present_text(
        atom_levels.render(wired, omit_global_task=call_omit_global_task)
    ).strip()
    sub_id = f"{base_delegation_id}-q{subtask_idx}"
    sub_public = dict(sub_req, delegation_id=sub_id, instruction=instruction, instruction_source="actor_levels",
                      replan_steps=replan_steps(settings), based_on_observation_id=obs_id)
    return sub_public, wired, motions, ends, holds, call_omit_global_task


def _aggregate_queue_monitor(sub_receipts):
    """Aggregate monitor counters across all executed subtasks in a subtask_queue call."""
    monitors = [r["monitor"] for r in sub_receipts if isinstance(r.get("monitor"), dict)]
    if not monitors:
        return None
    agg = dict(mode=monitors[-1].get("mode"), checks=0, errors=0,
               verdicts=dict(normal=0, done=0, takeover=0), total_tokens=0, last=None)
    for m in monitors:
        agg["checks"] += int(m.get("checks") or 0)
        agg["errors"] += int(m.get("errors") or 0)
        agg["total_tokens"] += int(m.get("total_tokens") or 0)
        for k in ("normal", "done", "takeover"):
            agg["verdicts"][k] += int((m.get("verdicts") or {}).get(k) or 0)
        if m.get("last") is not None:
            agg["last"] = m["last"]
    return agg


def run_delegation(harness, args, correlation):
    settings = harness.config.wall_oss
    # A supervised gate sizes the call from the rest of the episode's native budget; the none gate ignores this value.
    request = _request(args, settings, harness.action_budget().get("native_steps_remaining"))
    delegation_id = args.get("delegation_id") or "delegation-" + correlation["tool_call_id"]
    store = harness.store
    with harness.policy_lock:
        try:
            previous = store.read("policy_delegation_request", delegation_id)
        except KeyError:
            previous = None
        if previous is not None:
            if fixed_budget(settings.gate) or getattr(settings, "atom_pareto_tier", None) == "pure_vla":
                # The remaining episode budget changes after execution. Replays retain
                # the original admission's bound while still comparing caller intent.
                request['max_policy_steps'] = previous['request']['max_policy_steps']
            if previous["request"] != request:
                raise ValueError("delegation_id_content_conflict")
            return _stored(harness, delegation_id)
        # Admission: nothing is recorded or executed when any of these fail.
        harness.task_planning.require(harness.identity)
        policy = harness.delegate_policy
        if policy is None:
            raise ValueError("wall_oss_not_enabled_for_run")
        if harness.latest is None or request["observation_id"] != harness.latest["observation_id"]:
            raise ValueError("stale_observation")
        with harness.lock:
            if not harness.accepting:
                raise ValueError("run_stopping_or_reconciliation_required")
            if harness.active_action:
                raise ValueError("action_writer_busy")
        wired = motions = ends = holds = None
        call_omit_global_task = _omits_global_task(settings)
        if level_fields(settings.gate):
            # Global Task = the episode's native task instruction (required non-empty by the Atom server).
            native = harness.latest.get("task_instruction")
            native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
            if not native:
                raise ValueError("native_task_instruction_unavailable: the Global Task is the native task instruction")
            chosen = atom_levels.normalize(request, harness.actor_presentation.present_text)
            wired = atom_levels.wire(native, chosen)
            if request.get("omit_global_task") is not None:
                call_omit_global_task = request["omit_global_task"]
                wired["omit_global_task"] = call_omit_global_task
            if _motion_list(settings):
                # The motion list: the first motion (the arm fields) and the following items, scrubbed like them.
                max_next = (atom_levels.MAX_NEXT_MOTIONS_SYNERGY if getattr(settings, "atom_synergy", False)
                            else atom_levels.MAX_NEXT_MOTIONS)
                following = atom_levels.normalize_next_motions(request.get("next_motions"),
                                                               harness.actor_presentation.present_text,
                                                               holds=_holds(settings), max_items=max_next)
                motions = [wired["atom"]] + [atom_levels.item_atom(item) for item in following]
                # Declared end event per arm and motion ({left, right}: close / open / none).
                ends = [atom_levels.item_ends(request)] + [atom_levels.item_ends(item) for item in following]
                if _holds(settings):
                    # wall_oss.atom_l1_hold_steps > 0: which items are hold items (never the first motion).
                    holds = [False] + [atom_levels.is_hold(item) for item in following]
            # wall_oss.atom_global_task = omit (or per-call omit_global_task=True): the policy client still sends the
            # native text as the request's instruction, while the server leaves the Global Task line out of the prompt.
            instruction = atom_levels.render(wired, omit_global_task=call_omit_global_task)
            source = "actor_levels"
        elif request["instruction"] is not None:
            instruction, source = request["instruction"], "actor"
        else:
            instruction, source = harness.latest.get("task_instruction"), "native_task"
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("native_task_instruction_unavailable: pass instruction explicitly")
        instruction = harness.actor_presentation.present_text(instruction).strip()
        if not instruction:
            raise ValueError("policy_instruction_empty_after_scrubbing")
        public = dict(request, delegation_id=delegation_id, instruction=instruction, instruction_source=source,
                      replan_steps=replan_steps(settings), based_on_observation_id=request["observation_id"])
        levels = None
        if getattr(settings, "adapter", "wallx") == "atom":
            # Atom reads task levels: the native task text (L3 under instruction_levels l3_l2 / model_choice) travels
            # with every request of this delegation. Observer-only: the actor-facing request record stays unchanged
            # (at model_choice its instruction is the rendered task block the policy reads).
            native = harness.latest.get("task_instruction")
            native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
            levels = dict(instruction_levels=settings.instruction_levels, task_instruction=native or None)
            if wired is not None:
                levels["wire"] = wired
            if getattr(settings, "atom_memory", "delegation") != "delegation":
                levels["atom_memory"] = settings.atom_memory
            if call_omit_global_task:
                # The policy reads only L2 + L1; task_instruction above is still what the request carries.
                levels["atom_global_task"] = "omit"
            if motions is not None:
                levels["motions"], levels["motion_ends"] = motions, ends
            if holds is not None:
                levels["motion_holds"] = holds
        task_id = harness.config.run.task
        started = time.monotonic()
        record = dict(request=request, public=public, policy=policy_identity(settings), task_id=task_id,
                      gate=settings.gate, correlation=correlation)
        if levels is not None:
            record["policy_task_levels"] = levels
        store.save("policy_delegation_request", delegation_id, record)
        store.event("policy_delegation.started", dict(delegation_id=delegation_id, arguments=args, request=public,
            gate=settings.gate, task_id=task_id, action_budget=harness.action_budget(),
            token_usage=store.read_state("runtime", "token_usage")), correlation, source="policy_delegation")
        tokens_before = store.read_state("runtime", "token_usage")
        prior_calls = None
        if getattr(settings, "atom_synergy_v4", False) or getattr(settings, "atom_max_non_progress_calls", None):
            ep_summary = store.read_state("runtime", "policy_delegation")
            if isinstance(ep_summary, dict):
                prior_calls = ep_summary.get("calls")
        max_np = getattr(settings, "atom_max_non_progress_calls", None)
        queued_items = list(request.get("subtask_queue") or ())
        if isinstance(max_np, int) and max_np > 0 and _trailing_zero_progress_calls(prior_calls) >= max_np:
            # Episode non-progress circuit-breaker: fast-reject at 0 sim steps / 0 inferences / 0 VLM monitor calls.
            breaker_detail = (
                f"Episode delegation circuit-breaker active after {_trailing_zero_progress_calls(prior_calls)} "
                "consecutive 0-completion calls; execute directly with robot_action"
            )
            receipt = dict(
                delegation_id=delegation_id,
                status="rejected",
                stop_reason="atom_low_confidence",
                stop_detail=breaker_detail,
                policy_steps_used=0,
                max_policy_steps=public["max_policy_steps"],
                replan_steps=public["replan_steps"],
                inference_calls=0,
                chunk_action_ids=[],
                instruction=public["instruction"],
                instruction_source=public["instruction_source"],
                subtask_note=public["subtask_note"],
                final_observation_id=(harness.latest or {}).get("observation_id"),
                ik_failed_steps=dict(left=0, right=0),
                last_policy_action=None,
            )
            if getattr(settings, "atom_synergy", False):
                receipt["delegation_mode"] = public.get("delegation_mode") or "whole_step"
                handoff_state = extract_handoff_state(_latest_robot_state(harness))
                if handoff_state is not None:
                    receipt["handoff_state"] = handoff_state
            if queued_items:
                pending_all = [dict(index=0, sub_task=request.get("sub_task"))] + [
                    dict(index=1 + idx, sub_task=q_item.get("sub_task"))
                    for idx, q_item in enumerate(queued_items)
                ]
                receipt["queue_summary"] = dict(
                    total_subtasks=1 + len(queued_items),
                    completed_subtasks=0,
                    stopped_at_index=0,
                    per_subtask_receipts=[],
                    pending_subtasks=pending_all,
                )
            observer = dict(inferences=[], chunks=[], policy_client=getattr(policy, "metadata", None),
                            circuit_breaker=True)
        elif not queued_items:
            receipt, observer = _closed_loop(harness, policy, settings, public, task_id, correlation,
                                             task_instruction=(levels or {}).get("task_instruction"), atom=levels is not None,
                                             wired=wired, motions=motions, ends=ends, holds=holds)
        else:
            # M1: Multi-Subtask Autonomous Queue — execute primary step then autonomously chain follow-up subtasks
            # inside the same tool call while each step completes cleanly in whole_step mode and >= 40 native steps remain.
            native_text = (levels or {}).get("task_instruction") or ""
            total_subtasks = 1 + len(queued_items)
            sub_receipts = []
            per_subtask_summaries = []
            agg_inferences = []
            agg_chunks = []
            sub_observers = []
            last_policy_client = None
            last_tail = None
            completed_subtasks = 0
            stopped_at_index = None
            next_unrun = 1

            sub_receipt, sub_obs = _closed_loop(harness, policy, settings, public, task_id, correlation,
                                                task_instruction=native_text or None, atom=levels is not None,
                                                wired=wired, motions=motions, ends=ends, holds=holds)
            sub_receipts.append(sub_receipt)
            per_subtask_summaries.append(_compact_subtask_receipt(0, request.get("sub_task"), sub_receipt))
            agg_inferences.extend(sub_obs.get("inferences") or ())
            agg_chunks.extend(sub_obs.get("chunks") or ())
            sub_observers.append(dict(index=0, sub_task=request.get("sub_task"), **sub_obs))
            last_policy_client = sub_obs.get("policy_client")
            if sub_obs.get("tail_frames"):
                last_tail = sub_obs["tail_frames"]
            prev_clean = sub_receipt.get("stop_reason") in (MOTIONS_DONE, "monitor_done")
            if prev_clean:
                completed_subtasks += 1
            prev_mode = sub_receipt.get("delegation_mode") or "whole_step"
            if not prev_clean or prev_mode != "whole_step":
                stopped_at_index = 0
            else:
                for q_offset, q_item in enumerate(queued_items):
                    q_idx = q_offset + 1
                    if harness.episode_done.is_set() or harness.cancel.is_set() or not harness.accepting:
                        stopped_at_index = q_idx
                        break
                    rem_native = harness.action_budget().get("native_steps_remaining")
                    if isinstance(rem_native, int) and rem_native < SUBTASK_QUEUE_MIN_REMAINING_STEPS:
                        stopped_at_index = q_idx
                        break
                    if harness.latest is None:
                        stopped_at_index = q_idx
                        break
                    sub_public, sub_wired, sub_motions, sub_ends, sub_holds, _ = _prepare_queued_subtask(
                        harness, settings, delegation_id, q_idx, q_item, native_text,
                        request.get("supervision_mode"), request.get("min_confidence"),
                    )
                    store.event("policy_delegation.subtask_started", dict(
                        delegation_id=delegation_id, subtask_index=q_idx, total_subtasks=total_subtasks,
                        sub_task=sub_public.get("sub_task"), observation_id=sub_public["observation_id"],
                        max_policy_steps=sub_public["max_policy_steps"],
                    ), correlation, source="policy_delegation")
                    sub_receipt, sub_obs = _closed_loop(harness, policy, settings, sub_public, task_id, correlation,
                                                        task_instruction=native_text or None, atom=levels is not None,
                                                        wired=sub_wired, motions=sub_motions, ends=sub_ends, holds=sub_holds)
                    sub_receipts.append(sub_receipt)
                    per_subtask_summaries.append(_compact_subtask_receipt(q_idx, q_item.get("sub_task"), sub_receipt))
                    agg_inferences.extend(sub_obs.get("inferences") or ())
                    agg_chunks.extend(sub_obs.get("chunks") or ())
                    sub_observers.append(dict(index=q_idx, sub_task=q_item.get("sub_task"), **sub_obs))
                    last_policy_client = sub_obs.get("policy_client")
                    if sub_obs.get("tail_frames"):
                        last_tail = sub_obs["tail_frames"]
                    next_unrun = q_idx + 1
                    sub_clean = sub_receipt.get("stop_reason") in (MOTIONS_DONE, "monitor_done")
                    if sub_clean:
                        completed_subtasks += 1
                    sub_mode = sub_receipt.get("delegation_mode") or "whole_step"
                    if not sub_clean or (sub_mode != "whole_step" and next_unrun < total_subtasks):
                        stopped_at_index = q_idx
                        break
            pending_subtasks = [
                dict(index=1 + idx, sub_task=queued_items[idx].get("sub_task"))
                for idx in range(next_unrun - 1, len(queued_items))
            ]
            last_receipt = sub_receipts[-1]
            all_steps = [r.get("policy_steps_used") for r in sub_receipts]
            total_steps = sum(all_steps) if all(type(v) is int for v in all_steps) else None
            total_budget = sum(int(r.get("max_policy_steps") or 0) for r in sub_receipts)
            total_inferences = sum(int(r.get("inference_calls") or 0) for r in sub_receipts)
            all_chunk_ids = [cid for r in sub_receipts for cid in (r.get("chunk_action_ids") or ())]
            agg_ik = dict(
                left=sum(int((r.get("ik_failed_steps") or {}).get("left") or 0) for r in sub_receipts),
                right=sum(int((r.get("ik_failed_steps") or {}).get("right") or 0) for r in sub_receipts),
            )
            final_obs = next((r["final_observation_id"] for r in reversed(sub_receipts)
                              if r.get("final_observation_id")), None)
            if final_obs is None and harness.latest is not None:
                final_obs = harness.latest.get("observation_id")
            last_action = next((r["last_policy_action"] for r in reversed(sub_receipts)
                                if r.get("last_policy_action") is not None), None)
            agg_status = last_receipt.get("status")
            if agg_status == "rejected" and all_chunk_ids:
                # Earlier subtasks executed physical chunks before a later subtask was rejected at step 0.
                agg_status = "stopped"
            receipt = dict(last_receipt)
            receipt.update(
                delegation_id=delegation_id,
                status=agg_status,
                policy_steps_used=total_steps,
                max_policy_steps=total_budget,
                inference_calls=total_inferences,
                chunk_action_ids=all_chunk_ids,
                ik_failed_steps=agg_ik,
                final_observation_id=final_obs,
                last_policy_action=last_action,
            )
            agg_monitor = _aggregate_queue_monitor(sub_receipts)
            if agg_monitor is not None:
                receipt["monitor"] = agg_monitor
            total_empty_retries = sum(int(r.get("empty_close_retries") or 0) for r in sub_receipts)
            if total_empty_retries > 0 or getattr(settings, "atom_empty_close_retry_max", 0) > 0:
                receipt["empty_close_retries"] = total_empty_retries
            total_ext_steps = sum(int(r.get("adaptive_budget_extended_steps") or 0) for r in sub_receipts)
            if total_ext_steps > 0:
                receipt["adaptive_budget_extended_steps"] = total_ext_steps
            arbs = [dict(subtask_index=idx, **r["arm_arbitration"]) for idx, r in enumerate(sub_receipts)
                    if isinstance(r.get("arm_arbitration"), dict)]
            if arbs:
                receipt["arm_arbitration"] = arbs[-1]
            receipt["queue_summary"] = dict(
                total_subtasks=total_subtasks,
                completed_subtasks=completed_subtasks,
                stopped_at_index=stopped_at_index,
                per_subtask_receipts=per_subtask_summaries,
                pending_subtasks=pending_subtasks,
            )
            observer = dict(inferences=agg_inferences, chunks=agg_chunks, policy_client=last_policy_client,
                            subtask_observers=sub_observers, **({"tail_frames": last_tail} if last_tail else {}))
        guidance = _build_next_action_guidance(receipt, settings, prior_calls=prior_calls)
        if guidance is not None:
            receipt["next_action_guidance"] = guidance
        receipt["action_budget"] = harness.action_budget()
        store.save("policy_delegation_receipt", delegation_id, receipt)
        elapsed = time.monotonic() - started
        tokens_after = store.read_state("runtime", "token_usage")
        call = gate_log(settings.gate, public, receipt, tokens_before, tokens_after, elapsed, correlation)
        call["monitor"] = monitor_mode(settings)
        call["monitor_summary"] = receipt.get("monitor")
        if levels is not None and call_omit_global_task:
            call["atom_global_task"] = "omit"
        if motions is not None and not getattr(settings, "atom_l1_physical_close_check", True):
            call["physical_close_check"] = False
        if motions is not None and getattr(settings, "atom_l1_settle_within_chunk", False):
            call["settle_within_chunk"] = True
        if motions is not None and atom_l1_whole_step(settings):
            # wall_oss.atom_l1_whole_step in force (planner texts only): recorded for the analysis of the run.
            call["whole_step"] = True
            if atom_l1_whole_step_narrow_own(settings):
                call["whole_step_narrow_own"] = True
        if motions is not None and getattr(settings, "atom_l1_post_close_steps", 0):
            # wall_oss.atom_l1_post_close_steps > 0: None when the call had no continuation (counted per episode).
            call.setdefault("post_close", None)
        if "queue_summary" in receipt:
            qs = receipt["queue_summary"]
            call["queue_summary"] = dict(
                total_subtasks=qs["total_subtasks"],
                completed_subtasks=qs["completed_subtasks"],
                stopped_at_index=qs["stopped_at_index"],
            )
        if "arm_arbitration" in receipt:
            call["arm_arbitration"] = receipt["arm_arbitration"]
        if receipt.get("empty_close_retries"):
            call["empty_close_retries"] = receipt["empty_close_retries"]
        if receipt.get("adaptive_budget_extended_steps"):
            call["adaptive_budget_extended_steps"] = receipt["adaptive_budget_extended_steps"]
        store.event("policy_delegation.finished", dict(delegation_id=delegation_id, receipt=receipt, **observer,
            elapsed_s=elapsed, token_usage=tokens_after, gate_log=call), correlation, source="policy_delegation")
        _update_episode_summary(store, settings.gate, call)
        return _result(harness, public, receipt)


def _total_tokens(snapshot):
    total = (snapshot or {}).get("total") if isinstance(snapshot, dict) else None
    value = total.get("total_tokens") if isinstance(total, dict) else None
    return value if type(value) is int else None


def gate_log(gate, public, receipt, tokens_before, tokens_after, elapsed_s, correlation):
    """One compact record per delegation for gate analysis (observer only, never shown to the actor)."""
    ik = receipt.get("ik_failed_steps") or {}
    logged_budget = (receipt.get("max_policy_steps")
                     if ("queue_summary" in receipt or "adaptive_budget_extended_steps" in receipt)
                     else public["max_policy_steps"])
    return dict(delegation_id=public["delegation_id"], gate=gate, turn_id=correlation.get("turn_id"),
                tool_call_id=correlation.get("tool_call_id"), instruction=public["instruction"],
                instruction_source=public["instruction_source"], max_policy_steps=logged_budget,
                policy_steps_used=receipt.get("policy_steps_used"), inference_calls=receipt.get("inference_calls"),
                status=receipt.get("status"), stop_reason=receipt.get("stop_reason"),
                stop_detail=receipt.get("stop_detail"), ik_failed_steps=dict(ik), ik_failed_total=sum(v for v in ik.values() if type(v) is int),
                native_steps_used_after=(receipt.get("action_budget") or {}).get("native_steps_used"),
                total_tokens_before=_total_tokens(tokens_before), total_tokens_after=_total_tokens(tokens_after),
                token_usage_before=tokens_before, token_usage_after=tokens_after, elapsed_s=round(elapsed_s, 3),
                **({"motions": _motions_summary(receipt)} if "motions_given" in receipt else {}),
                **({"post_close": receipt["post_close"]} if "post_close" in receipt else {}))


def _motions_summary(receipt):
    """wall_oss.atom_level_updates = gripper: motion items given and reached, the switches by trigger, the declared end
    events that fired and the gripper transitions that ended nothing."""
    triggers = [update.get("trigger") for update in receipt.get("atom_updates") or []]
    summary = dict(given=receipt["motions_given"], reached=receipt.get("motion_reached"),
                   gripper_event=triggers.count("gripper_event"), supervisor_done=triggers.count("supervisor_done"),
                   end_events=len(receipt.get("end_events") or []),
                   ignored_events=len(receipt.get("ignored_gripper_events") or []))
    if "holds_given" in receipt:
        # wall_oss.atom_l1_hold_steps > 0 (earlier harness): hold_elapsed counts the switches after a hold;
        # holds counts the hold items given, reached and run to their end (hold_elapsed, also as the last item).
        summary["hold_elapsed"] = triggers.count("hold_elapsed")
        summary["holds"] = dict(given=receipt["holds_given"], reached=receipt["holds_reached"],
                                elapsed=sum(1 for hold in receipt.get("holds") or [] if hold.get("end") == "hold_elapsed"))
    return summary


def _update_episode_summary(store, gate, call):
    """Per-episode totals under state runtime/policy_delegation; copied into summary.json at episode end."""
    summary = store.read_state("runtime", "policy_delegation") or dict(
        gate=gate, delegations=0, policy_native_steps=0, ik_failed_steps=0, stop_reasons={}, calls=[])
    summary.setdefault("policy_budget_steps", 0)
    summary["delegations"] += 1
    summary.setdefault("monitor", call.get("monitor", "none"))
    for key in ("monitor_checks", "monitor_errors", "monitor_tokens", "monitor_stops"):
        summary.setdefault(key, 0)
    monitor = call.get("monitor_summary") or {}
    summary["monitor_checks"] += monitor.get("checks", 0)
    summary["monitor_errors"] += monitor.get("errors", 0)
    summary["monitor_tokens"] += monitor.get("total_tokens", 0)
    if call["stop_reason"] in MONITOR_STOP_REASONS:
        summary["monitor_stops"] += 1
    summary["policy_budget_steps"] += call["max_policy_steps"] or 0
    summary["policy_native_steps"] += call["policy_steps_used"] or 0
    summary["ik_failed_steps"] += call["ik_failed_total"]
    reason = call["stop_reason"] or "unknown"
    summary["stop_reasons"][reason] = summary["stop_reasons"].get(reason, 0) + 1
    entry = dict({key: call.get(key) for key in ("delegation_id", "instruction", "policy_steps_used",
        "max_policy_steps", "stop_reason", "stop_detail", "ik_failed_total", "total_tokens_before", "total_tokens_after",
        "native_steps_used_after")}, monitor=monitor or None)
    if call.get("motions") is not None:
        # wall_oss.atom_level_updates = gripper only (other settings keep the record unchanged).
        entry["motions"] = call["motions"]
        advances = summary.setdefault("motion_advances", dict(gripper_event=0, supervisor_done=0))
        if "hold_elapsed" in call["motions"]:
            advances.setdefault("hold_elapsed", 0)
        for key in advances:
            advances[key] += call["motions"].get(key, 0)
        if "holds" in call["motions"]:
            # wall_oss.atom_l1_hold_steps > 0 only (earlier harness).
            holds = summary.setdefault("motion_holds", dict(calls_with_hold=0, given=0, reached=0, elapsed=0))
            holds["calls_with_hold"] += 1 if call["motions"]["holds"]["given"] else 0
            for key in ("given", "reached", "elapsed"):
                holds[key] += call["motions"]["holds"][key]
    if "physical_close_check" in call:
        entry["physical_close_check"] = call["physical_close_check"]
    if "settle_within_chunk" in call:
        entry["settle_within_chunk"] = call["settle_within_chunk"]
    if "whole_step" in call:
        entry["whole_step"] = call["whole_step"]
    if "whole_step_narrow_own" in call:
        entry["whole_step_narrow_own"] = call["whole_step_narrow_own"]
    if "post_close" in call:
        # wall_oss.atom_l1_post_close_steps > 0 only: calls whose last motion ended on a close and continued.
        summary.setdefault("post_close_calls", 0)
        if call["post_close"] is not None:
            summary["post_close_calls"] += 1
        entry["post_close"] = call["post_close"]
    if "queue_summary" in call:
        entry["queue_summary"] = call["queue_summary"]
    summary["calls"].append(entry)
    store.set_state("runtime", "policy_delegation", summary)


def episode_key(harness, settings=None):
    """One RoboDojo episode of this run (a reset renews episode_id / env_generation): wall_oss.atom_memory = episode
    continues one Atom episode across the delegations that share this key. When
    ``wall_oss.atom_invalidate_memory_on_manual_action`` is enabled, a manual System 2 physical action increments
    ``harness.manual_action_epoch`` and starts a clean keyframe epoch."""
    identity = getattr(harness, "identity", None) or {}
    key = "/".join(str(identity.get(item)) for item in ("run_id", "episode_id", "env_generation"))
    if settings is not None and getattr(settings, "atom_invalidate_memory_on_manual_action", False):
        epoch = getattr(harness, "manual_action_epoch", 0)
        if type(epoch) is int and epoch > 0:
            key = f"{key}-m{epoch}"
    return key


def _capture_lock_targets(pending, harness):
    """Extract per-arm native EE pose (xyz_qwxyz) & gripper opening for passive-arm kinematic lock.

    Prefers exact native ``state_{side}_ee_pose`` / ``state_{side}_ee_joint_state`` from the latest
    policy capture npz (zero frame mismatch); falls back to ``robot_state`` when unavailable.
    """
    targets = {}
    if pending:
        try:
            import numpy as np
            path = capture_path(pending[-1])
            with np.load(path) as data:
                for side in SIDES:
                    pose_key = f"state_{side}_ee_pose"
                    grip_key = f"state_{side}_ee_joint_state"
                    if pose_key in data and grip_key in data:
                        pose = [float(v) for v in np.asarray(data[pose_key], dtype=float).reshape(-1)]
                        grip = [float(v) for v in np.asarray(data[grip_key], dtype=float).reshape(-1)]
                        if len(pose) == 7 and len(grip) == 1:
                            targets[side] = dict(ee_pose=pose, ee_joint_state=grip)
        except Exception:
            targets = {}
    if len(targets) < 2:
        robot_state = _latest_robot_state(harness) or {}
        arms = robot_state.get("arms") or {}
        for side in SIDES:
            if side in targets:
                continue
            arm = arms.get(side) or {}
            ee = arm.get("ee_pose") or {}
            pos = ee.get("position_m")
            qxyzw = ee.get("quaternion_xyzw")
            if isinstance(pos, list) and len(pos) == 3 and isinstance(qxyzw, list) and len(qxyzw) == 4:
                pose = [float(pos[0]), float(pos[1]), float(pos[2]),
                        float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])]
                grip_dict = arm.get("gripper") or {}
                g_val = None
                for k in ("opening_normalized", "goal_normalized", "command_normalized"):
                    if isinstance(grip_dict.get(k), (int, float)) and not isinstance(grip_dict.get(k), bool):
                        g_val = float(grip_dict[k])
                        break
                if g_val is None:
                    g_pos = grip_dict.get("position_m")
                    if isinstance(g_pos, list) and g_pos:
                        g_val = min(1.0, max(0.0, (sum(float(v) for v in g_pos) / len(g_pos)) / 0.044))
                if g_val is not None:
                    targets[side] = dict(ee_pose=pose, ee_joint_state=[g_val])
    return targets


def _latest_robot_state(harness):
    """Resolved robot_state dict of the latest observation, or None when unavailable."""
    try:
        _, data = harness.store.resolve_artifact((harness.latest or {}).get("robot_state_ref"),
                                                 ("actor", "internal", "observer"))
        return json.loads(data)
    except Exception:
        return None


def _initial_grippers(harness):
    """Commanded gripper per arm in the current observation (robot_state goal_normalized, else command_normalized);
    None where unavailable (the tracker then starts from the first predicted row)."""
    values = dict(left=None, right=None)
    arms = (_latest_robot_state(harness) or {}).get("arms") or {}
    for side in SIDES:
        gripper = (arms.get(side) or {}).get("gripper") or {}
        for key in ("goal_normalized", "command_normalized"):
            if isinstance(gripper.get(key), (int, float)) and not isinstance(gripper.get(key), bool):
                values[side] = float(gripper[key])
                break
    return values


def _extract_ode_vel_cv(prediction):
    """Extract optional finite zero-cost ODE velocity curvature telemetry from a policy prediction, or None."""
    if not isinstance(prediction, dict):
        return None
    raw = prediction.get("ode_vel_cv")
    if raw is None and isinstance(prediction.get("atom_mc"), dict):
        raw = prediction["atom_mc"].get("ode_vel_cv")
    if type(raw) in (int, float) and math.isfinite(raw):
        return float(raw)
    return None


def _mc_gated(settings, index):
    """Whether inference ``index`` of a call may be rejected by atom_mc_min_probability
    (wall_oss.atom_mc_gate_inferences: None = every inference, N = the first N only)."""
    gate = getattr(settings, "atom_mc_gate_inferences", None)
    return gate is None or index < gate


def _mc_record(index, prediction, current, settings, tracker, motion_index, atom_updates, *,
               calibrated_p=None, remaining_steps=None, calibrated_mode=False):
    """Receipt record of one scored Atom inference (wall_oss.atom_mc_min_probability set): its q_l2, whether the scored
    prompt carried the Global Task (L3), whether it carried an Atom Task (L1) and the 1-based position of that L1 in the
    call: the motion-list item (atom_level_updates = gripper), 1 + supervisor replacements so far (supervisor), 1 for a
    fixed L1, None when no L1 was sent. ``below_threshold``: the candidate was not executed (atom_low_confidence)."""
    levels = prediction.get("task_levels") if isinstance(prediction.get("task_levels"), dict) else None
    if "l3_sent" in prediction:  # atom_mc_prompt = as_sent: reported by the policy client
        l3_sent = bool(prediction["l3_sent"])
    elif getattr(settings, "atom_mc_prompt", "l2_only") == "l2_only":
        l3_sent = False  # the l2_only rewrite always omits the Global Task
    else:
        l3_sent = None if levels is None else levels.get("l3") is not None and not levels.get("global_task_omitted")
    if levels is not None and "l1" in levels:
        l1_sent = levels["l1"] is not None
    else:
        l1_sent = current is not None and current.get("atom") is not None
    if not l1_sent:
        l1_motion = None
    elif tracker is not None:
        l1_motion = motion_index + 1
    elif atom_updates is not None:
        l1_motion = 1 + len(atom_updates)
    else:
        l1_motion = 1
    q = prediction["q_l2"]
    score = calibrated_p if calibrated_p is not None else q
    record = dict(index=index, q_l2=q,
                  below_threshold=score < settings.atom_mc_min_probability and _mc_gated(settings, index),
                  l3_sent=l3_sent, l1_sent=l1_sent, l1_motion=l1_motion, sim_frame=prediction.get("sim_frame"))
    if calibrated_mode:
        record["calibrated_confidence"] = round(float(score), 6)
        if remaining_steps is not None:
            record["remaining_steps"] = remaining_steps
        ode_cv = _extract_ode_vel_cv(prediction)
        if ode_cv is not None:
            record["ode_vel_cv"] = round(ode_cv, 5)
    return record


def _same_instruction_text(a, b):
    return " ".join(str(a).split()).rstrip(".").casefold() == " ".join(str(b).split()).rstrip(".").casefold()


def _has_current_l2(settings, active_instruction, task_instruction, current):
    """True when the Atom request carries a current L2 Sub Task that MCJudge can score."""
    levels = getattr(settings, "instruction_levels", "l3_l2")
    if levels == "model_choice":
        sub = current.get("sub_task") if isinstance(current, dict) else None
        return isinstance(sub, str) and bool(sub.strip())
    if levels == "l3":
        return False
    if not isinstance(active_instruction, str) or not active_instruction.strip():
        return False
    if not isinstance(task_instruction, str) or not task_instruction.strip():
        return False
    return not _same_instruction_text(active_instruction, task_instruction)


def _closed_loop(harness, policy, settings, public, task_id, correlation, task_instruction=None, atom=False, wired=None,
                 motions=None, ends=None, holds=None):
    delegation_id = public["delegation_id"]
    # A call that sends an Atom Task (one short motion) is checked at its own cadence.
    every = (atom_l1_monitor_every_chunks(settings) if wired is not None and wired.get("atom") is not None
             else settings.monitor_every_chunks)
    memory = getattr(settings, "atom_memory", "delegation") if atom else "delegation"
    # wall_oss.atom_level_updates = supervisor: the supervisor may replace the Atom Task (next_motion); each replacement
    # renews atom_key, which starts a new Atom atom in the policy client, and is logged and listed in the receipt.
    advance = atom_levels.advances(wired, getattr(settings, "atom_level_updates", "fixed"))
    current = dict(wired) if wired is not None else None
    atom_updates = [] if advance else None
    # wall_oss.atom_level_updates = gripper: ``motions`` lists the call's motion items ({left, right}, the first is
    # wired['atom']) and ``ends`` their declared end events ({left, right}: close / open / none). When every arm declared
    # close or open in the current item has made that transition and reached velocity-plateau settlement (or
    # max_*_settle_rows; runtime/policy/gripper_events.py), the chunk is cut at settled_row + 1; on close, post-chunk
    # physical robot_state aperture is also checked before advancing to the next motion.
    # ``holds`` (wall_oss.atom_l1_hold_steps > 0; the earlier harness's hold items, on by default with
    # atom_level_updates = gripper): per item whether it is a hold item. A hold runs under the policy with
    # both arms told 'Keep still' for hold_steps executed steps, then advances (trigger hold_elapsed) or, as the last
    # item, ends the call (motions_done); a supervisor done verdict during a hold changes nothing, takeover ends the call.
    # A hold declares no end events, so gripper changes in it end nothing (arm_none), and it is never the last motion
    # ending on a close, so it does not start a post-close continuation.
    tracker, motion_index = None, 0
    hold_start, hold_log, hold_steps = None, None, None
    budget, replan = public["max_policy_steps"], replan_steps(settings)
    # wall_oss.atom_l1_post_close_steps: when the LAST motion ends on a close event (settled and confirmed, or the
    # confirmation timed out), the policy keeps running under the same texts (same Sub Task and Atom Task, no atom
    # update, no new atom index) for this many executed policy steps before the call returns with motions_done.
    # Evidence (RoboDojo 10x5, 50 cases, same Atom weights and actor): the earlier harness (0a55aaf) that returned right
    # after the grasp scored 24/50; with 24 more policy steps executed after the grasp it scored 28/50 when the policy
    # read 'Keep still' in those steps and 27/50 when it kept reading the grasp text, so the text does not matter: in
    # those steps the policy keeps closing and lifts the object (arm moved > 1 cm in 28 of 30 holds, median 6.65 cm,
    # upward in 24). This branch removed those steps together with the two-motion rule (0c08a93, two runs on
    # 2026-12-05: 18/50 and about 20/50): the call handed back a median 11 policy steps after the close event with the
    # jaw closed on the object in 47 of 60 hand-backs, but only 2 of those 47 objects had been lifted by >= 2 cm (old
    # hold arms: 45 of 66, median lift 1.6-4.5 cm); in the actor's next move with that arm the jaw closed a further
    # > 5 mm in 18 of 42 calls (old: 13 of 59) and the object was lost in 9 of 47 (old hold arms: 7 of 66). Effect: the
    # grasp is handed back after the policy has finished it, within the same atom. During the continuation gripper
    # transitions end nothing (listed as ignored, post_close), a supervisor takeover ends the call as usual, a done
    # verdict is only counted, and the call and native budgets still apply (the call then returns motions_done early).
    post_close_steps = getattr(settings, "atom_l1_post_close_steps", 0) if motions is not None else 0
    post_close, post_close_stop = None, None
    physical_close_check = getattr(settings, "atom_l1_physical_close_check", True)
    # wall_oss.atom_l1_settle_within_chunk: a gripper-event settle ends at the last executed row of its chunk and an
    # unconfirmed close is not deferred, so no inference runs under a motion text after its event (gripper_events.py).
    settle_within_chunk = bool(getattr(settings, "atom_l1_settle_within_chunk", False))
    chunk_ids, inferences, observer_chunks = [], [], []
    steps, steps_known, last_row = 0, True, None
    # wall_oss.fusion_mode (runtime/policy/trajectory_fusion.py): the last predicted chunk and its executed rows, for
    # the brake tail at the hand-back; fusion records stay on the observer side.
    fusion_mode = getattr(settings, "fusion_mode", "off") if atom else "off"
    last_predicted, last_executed, fusion = None, 0, None
    # wall_oss.atom_grasp_snap: the actor's grasp centres for the first motion (public["grasp_points"]).
    snap_mode = getattr(settings, "atom_grasp_snap", "off") if atom else "off"
    grasp_points = public.get("grasp_points") or {}

    def start_motion():
        """Begin item ``motion_index``: its declared end events and, for a hold item, the hold record."""
        nonlocal hold_start
        tracker.begin(ends[motion_index], motion_index + 1, policy_step=steps)
        hold_start = None
        if hold_log is not None and holds[motion_index]:
            hold_start = steps
            hold_log.append(dict(motion=motion_index + 1, start_policy_step=steps, policy_steps=0, end=None,
                                 done_verdicts_ignored=0))

    if motions is not None and current is not None:
        atom_updates = []
        tracker = GripperTracker(
            _initial_grippers(harness),
            max_close_settle_rows=getattr(settings, "atom_l1_max_close_settle_rows", 10),
            max_open_settle_rows=getattr(settings, "atom_l1_max_open_settle_rows", 6),
            settle_within_chunk=settle_within_chunk,
        )
        if holds is not None:
            hold_log, hold_steps = [], _hold_steps(settings)
        start_motion()
        tracker.record_aperture(0, _latest_robot_state(harness))
    ik = dict(left=0, right=0)
    pending, stop, status = [], None, None
    final_observation = None
    supervisor = _supervisor(harness, settings)
    monitor = dict(mode=monitor_mode(settings), checks=0, errors=0, verdicts=dict(normal=0, done=0, takeover=0),
                   total_tokens=0, streak=0, last=None) if supervisor is not None else None
    start_head = _camera_bytes(harness, harness.latest, ("cam_head",)).get("cam_head") if supervisor else None
    # Head images at the call start and at every check: (policy steps, bytes); the last one is the previous check.
    head_history = [(0, start_head)] if start_head else []
    chunks_since_check = 0
    loop_ended = False
    # wall_oss.atom_mc_min_probability set (atom adapter): one record per inference of this call, in inference order,
    # listed in the receipt as atom_mc (unset: no record, no receipt field).
    mc_log = [] if atom and getattr(settings, "atom_mc_min_probability", None) is not None else None
    lock_passive_opt = public.get("lock_passive_arm")
    lock_passive = (bool(lock_passive_opt) if lock_passive_opt is not None
                    else bool(getattr(settings, "atom_lock_passive_arm", False)))
    motion_lock_targets = {}
    passive_lock_summary = None
    cal_temp = float(getattr(settings, "atom_mc_calibration_temperature", 1.0))
    cal_bias = float(getattr(settings, "atom_mc_calibration_bias", 0.0))
    cal_bias_omit_opt = getattr(settings, "atom_mc_calibration_bias_omit_l3", None)
    cal_bias_omit_l3 = float(cal_bias_omit_opt) if cal_bias_omit_opt is not None else cal_bias

    def _eff_cal_bias(cur):
        is_omit = (bool(cur["omit_global_task"]) if (isinstance(cur, dict) and "omit_global_task" in cur)
                   else _omits_global_task(settings))
        return cal_bias_omit_l3 if is_omit else cal_bias
    haz_logit_mean = float(getattr(settings, "atom_mc_hazard_logit_mean", 0.9817))
    haz_logit_std = float(getattr(settings, "atom_mc_hazard_logit_std", 2.1920))
    haz_drop_mean = float(getattr(settings, "atom_mc_hazard_drop_mean", 0.0984))
    haz_drop_std = float(getattr(settings, "atom_mc_hazard_drop_std", 0.1993))
    mc_rem_mode = getattr(settings, "atom_mc_remaining_steps_mode", "native")
    mc_rem_cap = int(getattr(settings, "atom_mc_remaining_steps_cap", 500))
    calibrated_mode = (cal_temp != 1.0 or cal_bias != 0.0 or mc_rem_mode != "native"
                       or bool(getattr(settings, "atom_synergy", False)))
    kinematic_enabled = bool(getattr(settings, "atom_kinematic_stall_guard", False)
                             or getattr(settings, "monitor_adaptive", False))
    min_takeover_steps = int(getattr(settings, "monitor_min_takeover_steps", 0))
    supervision_mode_opt = public.get("supervision_mode")
    use_adaptive_supervision = bool(getattr(settings, "monitor_adaptive", False)
                                    or min_takeover_steps > 0
                                    or supervision_mode_opt is not None)
    supervision_mode = supervision_mode_opt or ("adaptive" if getattr(settings, "monitor_adaptive", False)
                                                else "every_chunk")
    delegation_mode = (public.get("delegation_mode") or "whole_step") if getattr(settings, "atom_synergy", False) else None
    synergy_v4 = bool(getattr(settings, "atom_synergy_v4", False))
    arm_arbitration_enabled = bool(getattr(settings, "atom_arm_arbitration", False))
    empty_close_retry_max = int(getattr(settings, "atom_empty_close_retry_max", 0))
    empty_close_lift_m = float(getattr(settings, "atom_empty_close_lift_m", 0.035))
    adaptive_budget_mult = float(getattr(settings, "atom_adaptive_budget_multiplier", 1.0))
    if delegation_mode == "coarse_handoff":
        # v3: single-motion cap; v4: 1 or 2 motions (grasp, or grasp + coarse transport).
        coarse_cap = (min(len(motions), atom_delegation_gate.MAX_COARSE_HANDOFF_MOTIONS_V4)
                      if (synergy_v4 and motions is not None) else 1)
        budget = min(budget, coarse_cap * settings.call_budget_max_steps)
    native_start = harness.action_budget().get("native_steps_remaining")
    active_instruction = public["instruction"]
    open_continuations = 0
    max_skip_chunks = int(getattr(settings, "monitor_max_skip_chunks", 3))
    last_calibrated_p = None
    prev_calibrated_p = None
    first_raw_q = None
    last_raw_q = None
    prev_end_vel = None
    last_chunk_vel_flip = False
    last_chunk_ik_failed = 0
    last_chunk_max_consec_ik = 0
    stalled_chunks = 0
    vel_flip_chunks = 0
    low_straight_chunks = 0
    ik_stress_chunks = 0
    aperture_slip_any = False
    empty_close_any = False
    max_p_hazard = 0.0
    ode_vel_cv_values = []
    kinematic_warnings = []
    monitor_skipped_chunks = 0
    last_rejection_diag = None
    call_min_confidence = public.get("min_confidence")
    arm_arbitration_record = None
    motion_empty_close_retries = 0
    empty_close_retries = 0
    motion_open_grippers = dict(left=1.0, right=1.0)
    coarse_transport_travel_m = 0.0
    coarse_transport_chunks = 0
    extensions_used = 0
    adaptive_budget_extended_steps = 0
    try:
        try:
            if memory == "delegation":
                policy.reset(task_id=task_id, context_key=("d" + digest(delegation_id)[:24]))
            else:
                policy.reset(task_id=task_id, context_key=("d" + digest(delegation_id)[:24]), memory=memory,
                             episode_key=episode_key(harness, settings))
        except Exception as error:
            stop = _stop_from_bridge(error)
        if stop is None:
            try:
                obs_capture = harness.policy_observation()
                pending = []
                ring = getattr(harness, "ik_head_ring", None) if atom else None
                # Head-frame ring hand-over (2026-12-07): only in explicit recent mode, and each frame only once.
                # Observed: in strict recent mode (configured, or auto against a server without explicit_recent_v1)
                # the session numbers frames itself, so the ring frames handed over at a call start got consecutive
                # synthetic ids (a frame about 19 rows old was labelled 4 rows back), the first three inferences of a
                # later call lost one long-term memory slot ((Recent, long-term) = (1,2), (7,2), (13,2) instead of
                # (0,3), (6,3), (12,3)), and the worker ring was never emptied, so a later call received again frames
                # from before earlier calls. Established by differential execution of the harness versions before and
                # after the ring was added, on identical inputs: the policy requests differed only by these frames;
                # pooled success on a 60-case pick/place set with old-like settings was 63.2% of 600 episodes without
                # ring frames and 58.1% of 540 with them. Fix: in strict mode no ring frame reaches the session (no
                # harness ring capture; the worker ring frames are cut from the call-start capture), so strict
                # requests equal those of the harness before the ring; in every mode a call start empties both rings
                # (the harness ring here, the worker ring when it writes this capture). Explicit mode keeps the
                # hand-over with true frame ids.
                if atom and not _explicit_recent(policy):
                    obs_capture = keep_final_head(obs_capture)
                elif ring is not None and len(ring) > 0:
                    ring_capture = ring.write_history_capture(
                        capture_path(obs_capture).parent,
                        before_sim_step=obs_capture.get("final_sim_step"),
                        exclude_steps=obs_capture.get("sim_steps") or (),
                        step_ticks=obs_capture.get("step_ticks"),
                    )
                    if ring_capture is not None:
                        pending.append(ring_capture)
                if ring is not None:
                    ring.clear()
                pending.append(obs_capture)
                if lock_passive or arm_arbitration_enabled or empty_close_retry_max > 0:
                    motion_lock_targets = _capture_lock_targets(pending, harness)
                if empty_close_retry_max > 0:
                    motion_open_grippers = _motion_open_grippers(harness, motion_lock_targets)
            except Exception as error:
                stop = ("policy_input_unavailable", str(error)[:500])
        while stop is None:
            if harness.episode_done.is_set():
                stop = ("episode_ended", None)
                break
            if harness.cancel.is_set() or not harness.accepting:
                stop = ("cancelled", "run_stopping")
                break
            remaining = budget - steps
            if remaining <= 0:
                # M5: Adaptive high-confidence step budget extension (granted at most once when execution is healthy
                # and episode reserve (1 - call_budget_fraction) remains intact).
                extra_budget = (int(round((adaptive_budget_mult - 1.0) * settings.call_budget_max_steps))
                                if adaptive_budget_mult > 1.0 else 0)
                mc_thresh_cfg = getattr(settings, "atom_mc_min_probability", None) if atom else None
                use_cal_budget = bool(getattr(settings, "atom_adaptive_budget_use_calibrated", False))
                cfg_budget_min = getattr(settings, "atom_adaptive_budget_min_confidence", None)
                if mc_thresh_cfg is None:
                    mc_healthy = True
                elif use_cal_budget:
                    eff_budget_min = (
                        float(cfg_budget_min) if cfg_budget_min is not None
                        else float(getattr(settings, "atom_mc_soft_warn_probability", None) or ADAPTIVE_BUDGET_MIN_RAW_Q)
                    )
                    mc_healthy = last_calibrated_p is not None and last_calibrated_p >= eff_budget_min
                else:
                    eff_budget_min = float(cfg_budget_min) if cfg_budget_min is not None else ADAPTIVE_BUDGET_MIN_RAW_Q
                    mc_healthy = last_raw_q is not None and last_raw_q >= eff_budget_min
                native_now = harness.action_budget().get("native_steps_remaining")
                if isinstance(native_now, int):
                    ref_native = native_start if isinstance(native_start, int) else (native_now + steps)
                    reserve_steps = max(1, int(math.ceil(ref_native * (1.0 - settings.call_budget_fraction))))
                    reserve_ok = (native_now - extra_budget) >= reserve_steps
                else:
                    reserve_ok = True
                if (extra_budget > 0 and extensions_used == 0 and post_close is None and hold_start is None
                        and max_p_hazard < ADAPTIVE_BUDGET_MAX_HAZARD and stalled_chunks == 0
                        and mc_healthy and reserve_ok):
                    budget += extra_budget
                    extensions_used += 1
                    adaptive_budget_extended_steps += extra_budget
                    remaining = budget - steps
                    harness.store.event("policy_delegation.adaptive_budget_extended", dict(
                        delegation_id=delegation_id, policy_steps=steps, extended_steps=extra_budget,
                        new_budget=budget, max_p_hazard=round(max_p_hazard, 4), last_q_l2=last_raw_q,
                        last_calibrated_p=(round(last_calibrated_p, 6) if last_calibrated_p is not None else None),
                        native_steps_remaining=native_now,
                    ), correlation, source="policy_delegation")
                else:
                    stop = ("max_policy_steps", None)
                    break
            native_remaining = harness.action_budget().get("native_steps_remaining")
            if native_remaining == 0:
                stop = ("native_budget_exhausted", None)
                break
            if harness.latest is None:
                stop = ("policy_input_unavailable", "current_observation_unavailable")
                break
            mc_rem_sent = None
            paths = [capture_path(item) for item in pending]
            threshold = (settings.atom_mc_min_probability
                         if (atom and _has_current_l2(settings, active_instruction, task_instruction, current))
                         else None)
            eff_threshold = (call_min_confidence if (threshold is not None and call_min_confidence is not None)
                             else threshold)
            mc = {}
            try:
                if threshold is not None:
                    if type(native_remaining) is not int or native_remaining <= 0:
                        raise ValueError("atom_mc_requires_known_remaining_native_steps")
                    mc_rem_sent = compute_mc_remaining_steps(remaining, native_remaining,
                                                             mode=mc_rem_mode, cap=mc_rem_cap)
                    mc["mc_remaining_steps"] = mc_rem_sent
                    if getattr(settings, "atom_mc_prompt", "l2_only") == "as_sent":
                        mc["mc_prompt"] = "as_sent"
                prediction = _infer_policy(policy, paths, active_instruction, task_instruction, current, atom, mc)
                if threshold is not None:
                    q = prediction.get("q_l2")
                    if type(q) not in (int, float) or not 0 <= q <= 1:
                        raise ValueError("missing_or_invalid_atom_q_l2")
            except Exception as error:
                _discard_pending(pending)
                stop = _stop_from_bridge(error)
                break
            index = len(inferences)
            prediction_ref = harness.store.put_artifact(canonical(dict(delegation_id=delegation_id,
                inference_index=index, policy=policy_identity(settings), instruction=active_instruction,
                prediction=prediction)).encode(), "policy_prediction", "application/json", "observer")
            p_cal = None
            if threshold is not None:
                if first_raw_q is None:
                    first_raw_q = float(q)
                last_raw_q = float(q)
                p_cal = calibrate_probability(q, temperature=cal_temp, logit_bias=_eff_cal_bias(current))
                prev_calibrated_p = last_calibrated_p
                last_calibrated_p = p_cal
            if mc_log is not None and threshold is not None:
                rec = _mc_record(index, prediction, current, settings, tracker, motion_index, atom_updates,
                                 calibrated_p=p_cal, remaining_steps=mc_rem_sent,
                                 calibrated_mode=calibrated_mode)
                if eff_threshold is not None and eff_threshold != threshold:
                    rec["below_threshold"] = (p_cal if p_cal is not None else q) < eff_threshold and _mc_gated(settings, index)
                mc_log.append(rec)
            ode_cv = _extract_ode_vel_cv(prediction)
            if (eff_threshold is not None and p_cal < eff_threshold and _mc_gated(settings, index)
                    and index == 0 and getattr(settings, "atom_mc_omit_l3_fallback", False)
                    and current is not None and isinstance(current.get("sub_task"), str) and current["sub_task"].strip()
                    and current.get("atom") is not None
                    and not (bool(current["omit_global_task"]) if "omit_global_task" in current
                             else _omits_global_task(settings))):
                # Zero-step L3 -> L2+L1 counterfactual prompt-shift rescue: when an out-of-distribution L3 Global Task
                # string alone depresses MCJudge confidence while explicit L2+L1 has strong confidence, probe
                # omit_global_task=True non-mutatingly at 0 sim steps / 0 LLM tokens.
                fb_floor = max(float(eff_threshold),
                               float(getattr(settings, "atom_mc_omit_l3_min_probability", 0.34)))
                fb_current = dict(current, omit_global_task=True)
                fb_instruction = harness.actor_presentation.present_text(
                    atom_levels.render(fb_current, omit_global_task=True)
                ).strip()
                try:
                    fb_pred = _infer_policy(policy, paths, fb_instruction, task_instruction, fb_current, atom, mc,
                                            counterfactual=True)
                    fb_q = fb_pred.get("q_l2")
                    fb_p_cal = (calibrate_probability(fb_q, temperature=cal_temp, logit_bias=cal_bias_omit_l3)
                                if (type(fb_q) in (int, float) and 0 <= fb_q <= 1) else None)
                except Exception:
                    fb_pred, fb_q, fb_p_cal = None, None, None
                harness.store.event("policy_delegation.mc_omit_l3_probe", dict(
                    delegation_id=delegation_id, orig_q_l2=round(float(q), 5), orig_p_cal=round(float(p_cal), 6),
                    fb_q_l2=(round(float(fb_q), 5) if fb_q is not None else None),
                    fb_p_cal=(round(float(fb_p_cal), 6) if fb_p_cal is not None else None),
                    fb_floor=fb_floor, adopted=bool(fb_p_cal is not None and fb_p_cal >= fb_floor),
                ), correlation, source="policy_delegation")
                if fb_p_cal is not None and fb_p_cal >= fb_floor:
                    prediction = fb_pred
                    current = fb_current
                    active_instruction = fb_instruction
                    q = fb_q
                    p_cal = fb_p_cal
                    first_raw_q = float(q)
                    last_raw_q = float(q)
                    last_calibrated_p = p_cal
                    ode_cv = _extract_ode_vel_cv(prediction)
                    prediction_ref = harness.store.put_artifact(canonical(dict(
                        delegation_id=delegation_id, inference_index=index, policy=policy_identity(settings),
                        instruction=active_instruction, prediction=prediction, mc_omit_l3_rescued=True,
                    )).encode(), "policy_prediction", "application/json", "observer")
                    if mc_log:
                        rec = _mc_record(index, prediction, current, settings, tracker, motion_index, atom_updates,
                                         calibrated_p=p_cal, remaining_steps=mc_rem_sent,
                                         calibrated_mode=calibrated_mode)
                        if eff_threshold != threshold:
                            rec["below_threshold"] = p_cal < eff_threshold and _mc_gated(settings, index)
                        mc_log[-1] = rec
            if eff_threshold is not None and p_cal < eff_threshold and _mc_gated(settings, index):
                _discard_pending(pending)
                inferences.append(dict(index=index, sim_frame=prediction.get("sim_frame"),
                                       chunk_length=prediction.get("chunk_length"), q_l2=q,
                                       **({"calibrated_confidence": round(p_cal, 6)} if calibrated_mode else {}),
                                       **({"ode_vel_cv": round(ode_cv, 5)} if ode_cv is not None else {}),
                                       executed_rows=0))
                final_observation = harness.latest["observation_id"]
                if calibrated_mode:
                    last_rejection_diag = build_rejection_diagnostics(
                        q, p_cal, eff_threshold, temperature=cal_temp, logit_bias=_eff_cal_bias(current),
                        remaining_steps=mc_rem_sent, remaining_steps_mode=mc_rem_mode)
                    detail_msg = (f"Atom calibrated confidence {round(p_cal, 4)} (raw q_l2={round(float(q), 4)}) "
                                  f"below {eff_threshold}")
                else:
                    detail_msg = f"Atom L2 probability {q} below {eff_threshold}"
                stop = ("atom_low_confidence", detail_msg)
                break
            limit = select_replan_steps(
                replan, remaining,
                dynamic_min_steps=getattr(settings, "atom_dynamic_replan_min_steps", None),
                calibrated_p=last_calibrated_p,
                soft_warn_p=getattr(settings, "atom_mc_soft_warn_probability", None),
                last_chunk_ik_failed=last_chunk_ik_failed,
                max_consecutive_ik=last_chunk_max_consec_ik,
                last_chunk_vel_flip=last_chunk_vel_flip,
            )
            if post_close is not None:
                # Exactly the requested steps: the last chunk is cut to what is left (e.g. 24 = 16 + 8).
                limit = min(limit, post_close["requested"] - (steps - post_close["start_policy_step"]))
            if hold_start is not None:
                # A hold item executes exactly its hold steps (fewer only when the call budget runs out first).
                limit = min(limit, hold_steps - (steps - hold_start))
            rows = prediction["actions"][:limit]
            # M2: Chunk-0 passive-arm conflict detection & zero-token GPU counterfactual arbitration.
            if (arm_arbitration_enabled and index == 0 and lock_passive
                    and current is not None and isinstance(current.get("atom"), dict)):
                atom_arms = current["atom"]
                active_list = [s for s in SIDES if atom_arms.get(s) is not None]
                idle_list = [s for s in SIDES if atom_arms.get(s) is None]
                if len(active_list) == 1 and len(idle_list) == 1:
                    active_side, passive_side = active_list[0], idle_list[0]
                    active_disp_m = _chunk_arm_disp_m(rows, active_side, motion_lock_targets)
                    passive_disp_m = _chunk_arm_disp_m(rows, passive_side, motion_lock_targets)
                    min_disp_m = float(getattr(settings, "atom_arm_conflict_min_disp_m", 0.08))
                    conflict_ratio = float(getattr(settings, "atom_arm_conflict_ratio", 1.8))
                    conflict_triggered = (
                        (passive_disp_m >= min_disp_m and passive_disp_m >= conflict_ratio * max(active_disp_m, 0.005))
                        or (active_disp_m < ARM_ARBITRATION_DEAD_ACTIVE_DISP_M
                            and passive_disp_m >= ARM_ARBITRATION_DEAD_PASSIVE_DISP_M)
                    )
                    if conflict_triggered:
                        passive_holding, hold_info = _is_passive_arm_holding(
                            _latest_robot_state(harness), motion_lock_targets, passive_side
                        )
                        explicit_lock_true = (public.get("lock_passive_arm") is True)
                        base_arb = dict(
                            triggered=True,
                            requested_active_arm=active_side,
                            passive_arm=passive_side,
                            active_disp_m=round(active_disp_m, 5),
                            passive_disp_m=round(passive_disp_m, 5),
                            passive_arm_holding=passive_holding,
                            **hold_info,
                        )
                        if passive_holding:
                            # Physical Holding Guard: NEVER unlock or swap an arm that is holding an object.
                            arm_arbitration_record = dict(base_arb, resolved_mode="holding_guard_kept_locked")
                        elif explicit_lock_true:
                            # Respect caller's explicit lock_passive_arm=True without silent override.
                            arm_arbitration_record = dict(base_arb, resolved_mode="explicit_lock_kept")
                        elif active_disp_m >= ARM_ARBITRATION_ACTIVE_MIN_DISP_M and passive_disp_m >= min_disp_m:
                            # Resolution (a): both arms actively coordinating -> unlock passive arm for this step.
                            lock_passive = False
                            arm_arbitration_record = dict(base_arb, resolved_mode="bimanual_unlocked")
                        else:
                            # Resolution (b): single-arm swap counterfactual (non-mutating GPU probe at 0 sim steps).
                            pure_single = (all(m.get(passive_side) is None for m in motions)
                                           if motions is not None else True)
                            swap_adopted = False
                            swap_diag = dict(swap_attempted=False)
                            if pure_single:
                                swap_diag["swap_attempted"] = True
                                swapped_motions = ([_swap_atom(m) for m in motions] if motions is not None else None)
                                swapped_ends = ([_swap_ends(e) for e in ends] if ends is not None else None)
                                swapped_atom = (swapped_motions[motion_index] if swapped_motions is not None
                                                else _swap_atom(current["atom"]))
                                swapped_current = dict(current, atom=swapped_atom)
                                call_omit_now = (bool(swapped_current["omit_global_task"])
                                                 if "omit_global_task" in swapped_current
                                                 else _omits_global_task(settings))
                                swapped_instruction = harness.actor_presentation.present_text(
                                    atom_levels.render(swapped_current, omit_global_task=call_omit_now)
                                ).strip()
                                try:
                                    swap_pred = _infer_policy(policy, paths, swapped_instruction, task_instruction,
                                                              swapped_current, atom, mc, counterfactual=True)
                                    swap_q = None
                                    swap_p_cal = None
                                    if threshold is not None:
                                        swap_q = swap_pred.get("q_l2")
                                        if type(swap_q) not in (int, float) or not 0 <= swap_q <= 1:
                                            raise ValueError("missing_or_invalid_atom_q_l2")
                                        swap_p_cal = calibrate_probability(swap_q, temperature=cal_temp,
                                                                           logit_bias=_eff_cal_bias(swapped_current))
                                except Exception as error:
                                    _discard_pending(pending)
                                    stop = _stop_from_bridge(error)
                                    break
                                swap_rows = swap_pred["actions"][:limit]
                                swap_active_disp_m = _chunk_arm_disp_m(swap_rows, passive_side, motion_lock_targets)
                                swap_passive_disp_m = _chunk_arm_disp_m(swap_rows, active_side, motion_lock_targets)
                                swap_q_ok = (eff_threshold is None) or (swap_p_cal >= eff_threshold)
                                swap_diag.update(
                                    swap_active_disp_m=round(swap_active_disp_m, 5),
                                    swap_passive_disp_m=round(swap_passive_disp_m, 5),
                                )
                                if swap_q is not None:
                                    swap_diag["swap_q_l2"] = round(float(swap_q), 5)
                                    if calibrated_mode:
                                        swap_diag["swap_calibrated_confidence"] = round(float(swap_p_cal), 6)
                                if (swap_q_ok and swap_active_disp_m >= ARM_ARBITRATION_ACTIVE_MIN_DISP_M
                                        and swap_active_disp_m > swap_passive_disp_m):
                                    # Adopt swapped arm & lock the newly passive arm.
                                    prediction = swap_pred
                                    rows = swap_rows
                                    current = swapped_current
                                    active_instruction = swapped_instruction
                                    if swapped_motions is not None:
                                        motions = swapped_motions
                                        ends = swapped_ends
                                    if tracker is not None:
                                        tracker.begin(ends[motion_index], motion_index + 1, policy_step=steps)
                                    prediction_ref = harness.store.put_artifact(canonical(dict(
                                        delegation_id=delegation_id, inference_index=index,
                                        policy=policy_identity(settings), instruction=active_instruction,
                                        prediction=prediction, arm_arbitration="swapped_active_arm",
                                    )).encode(), "policy_prediction", "application/json", "observer")
                                    if threshold is not None and swap_q is not None:
                                        q = swap_q
                                        p_cal = swap_p_cal
                                        first_raw_q = float(q)
                                        last_raw_q = float(q)
                                        last_calibrated_p = p_cal
                                        if mc_log is not None and mc_log:
                                            mc_log[-1] = _mc_record(index, prediction, current, settings, tracker,
                                                                    motion_index, atom_updates, calibrated_p=p_cal,
                                                                    remaining_steps=mc_rem_sent,
                                                                    calibrated_mode=calibrated_mode)
                                    ode_cv = _extract_ode_vel_cv(prediction)
                                    swap_adopted = True
                                    if grasp_points and active_side in grasp_points and passive_side not in grasp_points:
                                        grasp_points = {passive_side: grasp_points[active_side]}
                                    arm_arbitration_record = dict(
                                        base_arb,
                                        resolved_mode="swapped_active_arm",
                                        effective_active_arm=passive_side,
                                        **swap_diag,
                                    )
                            if not swap_adopted:
                                if active_disp_m < ARM_ARBITRATION_ABORT_ACTIVE_DISP_M:
                                    if getattr(settings, "atom_pareto_tier", None) == "oneturn_vla":
                                        # In 1-turn VLA mode there is no follow-up LLM turn; since the passive arm
                                        # is confirmed NOT holding and caller did not force-lock, unlock bimanual
                                        # coordination rather than aborting the entire episode at 0 steps.
                                        lock_passive = False
                                        arm_arbitration_record = dict(base_arb, resolved_mode="bimanual_unlocked", **swap_diag)
                                    else:
                                        # Resolution (c): active arm dead & swap invalid -> abort cleanly at 0 steps.
                                        arm_arbitration_record = dict(base_arb, resolved_mode="aborted_conflict", **swap_diag)
                                        harness.store.event("policy_delegation.arm_arbitration", dict(
                                            delegation_id=delegation_id, **arm_arbitration_record
                                        ), correlation, source="policy_delegation")
                                        _discard_pending(pending)
                                        inferences.append(dict(
                                            index=index, sim_frame=prediction.get("sim_frame"),
                                            chunk_length=prediction.get("chunk_length"),
                                            **({"q_l2": q} if threshold is not None else {}),
                                            **({"calibrated_confidence": round(p_cal, 6)} if (threshold is not None and calibrated_mode) else {}),
                                            **({"ode_vel_cv": round(ode_cv, 5)} if ode_cv is not None else {}),
                                            arm_arbitration=arm_arbitration_record,
                                            executed_rows=0,
                                        ))
                                        final_observation = harness.latest["observation_id"]
                                        stop = (
                                            "passive_arm_conflict",
                                            f"Chunk-0 passive-arm conflict: requested active arm ({active_side}) predicted "
                                            f"{active_disp_m:.3f} m while passive arm ({passive_side}) predicted "
                                            f"{passive_disp_m:.3f} m; counterfactual swap unavailable/low-confidence (0 steps spent).",
                                        )
                                        break
                                else:
                                    arm_arbitration_record = dict(base_arb, resolved_mode="kept_locked", **swap_diag)
                        if arm_arbitration_record is not None:
                            harness.store.event("policy_delegation.arm_arbitration", dict(
                                delegation_id=delegation_id, **arm_arbitration_record
                            ), correlation, source="policy_delegation")
            _discard_pending(pending)
            event = None
            if post_close is not None:
                # Transitions are still followed and listed, but end nothing.
                seen = len(tracker.ignored)
                tracker.follow(rows, 0, len(rows), steps)
                for item in tracker.ignored[seen:]:
                    item["post_close"] = True
            elif tracker is not None:
                event = tracker.scan(prediction["actions"], len(rows), steps)
                if event is not None:
                    cut = min(event["settled_row"] + 1, len(rows))
                    rows = rows[:cut]
                    event = dict(event, motion=motion_index + 1)
            snap = None
            if snap_mode != "off" and grasp_points and motion_index == 0 and post_close is None and hold_start is None:
                # wall_oss.atom_grasp_snap: shift the active arm's rows of the first motion towards the actor's grasp
                # point, before the passive-arm lock below (which clamps only the idle arm).
                snap = []
                near = float(getattr(settings, "atom_grasp_snap_near_m", 0.0))
                for side, point in grasp_points.items():
                    shifted, info = trajectory_fusion.snap_rows(
                        prediction["actions"], rows, side, point,
                        max_shift=float(getattr(settings, "atom_grasp_snap_max_shift_m", trajectory_fusion.SNAP_MAX_SHIFT_M)))
                    # wall_oss.atom_grasp_snap_near_m: only when the predicted grasp row is already that close.
                    gated = near > 0 and info["delta_norm_m"] > near
                    info["gated_out"] = gated
                    info["executed"] = snap_mode == "exec" and not gated
                    if info["executed"]:
                        rows = shifted
                    snap.append(info)
            locked_arms_chunk = []
            locked_targets_chunk = {}
            if lock_passive and current is not None and isinstance(current.get("atom"), dict):
                atom_arms = current["atom"]
                active_list = [s for s in SIDES if atom_arms.get(s) is not None]
                idle_list = [s for s in SIDES if atom_arms.get(s) is None]
                if len(active_list) == 1 and len(idle_list) == 1 and idle_list[0] in motion_lock_targets:
                    locked_arms_chunk = list(idle_list)
                    locked_targets_chunk = {idle_list[0]: motion_lock_targets[idle_list[0]]}
            state_before_chunk = _latest_robot_state(harness) if kinematic_enabled else None
            # Pass raw policy rows plus locked_arms/locked_arm_targets to EEChunkAction so execute_ee_chunk clamps
            # exactly once and reports the true suppressed delta in its chunk receipt (no double clamping).
            action = dict(schema_version="0.1", **harness.identity, world_kind="observed", type="EEChunkAction",
                action_id=f"{delegation_id}-chunk-{index:03d}",
                based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                pose_convention=EE_CHUNK_POSE_CONVENTION, actions=rows, timeout_s=settings.chunk_timeout_s,
                policy_capture=True, ik_failure_stop_steps=settings.ik_failure_stop_steps,
                **({"locked_arms": locked_arms_chunk, "locked_arm_targets": locked_targets_chunk}
                   if locked_arms_chunk else {}),
                policy_provenance=dict(prediction_ref=prediction_ref, delegation_id=delegation_id,
                                       inference_index=index, executed_rows=len(rows), generator=policy_identity(settings)["policy"]))
            sink = []
            result = harness.execute(action, correlation, policy_capture=sink)
            chunk_ids.append(action["action_id"])
            receipt = result["receipt"]
            chunk_lock_stats = receipt.get("passive_arm_lock")
            effective_rows = rows
            if locked_arms_chunk:
                clamped_preview, preview_stats = clamp_passive_arms(rows, locked_arms_chunk, locked_targets_chunk)
                effective_rows = clamped_preview
                if chunk_lock_stats is None:
                    chunk_lock_stats = preview_stats
            if chunk_lock_stats is not None:
                if passive_lock_summary is None:
                    passive_lock_summary = dict(
                        locked_arms=list(chunk_lock_stats["locked_arms"]),
                        clamped_rows=chunk_lock_stats["clamped_rows"],
                        max_suppressed_pos_delta_m=chunk_lock_stats["max_suppressed_pos_delta_m"],
                        max_suppressed_gripper_delta=chunk_lock_stats["max_suppressed_gripper_delta"],
                    )
                else:
                    for s in chunk_lock_stats["locked_arms"]:
                        if s not in passive_lock_summary["locked_arms"]:
                            passive_lock_summary["locked_arms"].append(s)
                    passive_lock_summary["clamped_rows"] += chunk_lock_stats["clamped_rows"]
                    passive_lock_summary["max_suppressed_pos_delta_m"] = max(
                        passive_lock_summary["max_suppressed_pos_delta_m"],
                        chunk_lock_stats["max_suppressed_pos_delta_m"],
                    )
                    passive_lock_summary["max_suppressed_gripper_delta"] = max(
                        passive_lock_summary["max_suppressed_gripper_delta"],
                        chunk_lock_stats["max_suppressed_gripper_delta"],
                    )
                passive_lock_summary["suppressed_large_motion"] = (
                    passive_lock_summary["max_suppressed_pos_delta_m"] >= 0.08
                )
            inferences.append(dict(index=index, sim_frame=prediction.get("sim_frame"),
                chunk_length=prediction.get("chunk_length"), executed_rows=len(rows),
                inference_seconds=prediction.get("inference_seconds"),
                memory_frame_ids=prediction.get("memory_frame_ids"),
                **{key: prediction[key] for key in ("atom_index", "recent_frame_ids", "long_term_frames", "step_ticks",
                                                    "long_term_max")
                   if key in prediction}, **({"gripper_event": event} if event is not None else {}),
                **({"post_close": True} if post_close is not None else {}),
                **({"q_l2": q} if threshold is not None else {}),
                **({"ode_vel_cv": round(ode_cv, 5)} if ode_cv is not None else {}),
                **({"passive_arm_lock": chunk_lock_stats} if chunk_lock_stats is not None else {}),
                **({"grasp_snap": snap} if snap else {})))
            executed = receipt.get("executed_native_steps")
            if type(executed) is int and executed >= 0:
                steps += executed
            elif receipt.get("status") != "rejected":
                steps_known = False
            if executed and executed > 0:
                last_row = effective_rows[min(executed, len(effective_rows)) - 1]
                if fusion_mode != "off":
                    # The rows actually executed (passive-arm lock applied), as the brake continues from them.
                    last_predicted, last_executed = prediction["actions"], min(executed, len(effective_rows))
                    inferences[-1]["fusion_chunk"] = trajectory_fusion.chunk_summary(effective_rows[:last_executed])
            last_chunk_ik_failed = 0
            last_chunk_max_consec_ik = 0
            for side, counts in (receipt.get("ee_chunk_ik") or {}).items():
                if side in ik and type(counts.get("failed_steps")) is int:
                    ik[side] += counts["failed_steps"]
                    last_chunk_ik_failed += counts["failed_steps"]
                if type(counts.get("max_consecutive_failed_steps")) is int:
                    last_chunk_max_consec_ik = max(last_chunk_max_consec_ik, counts["max_consecutive_failed_steps"])
            observer_chunks.append(dict(action_id=action["action_id"], status=receipt.get("status"),
                reason=receipt.get("reason"), executed_native_steps=executed,
                capture=[capture_summary(item) for item in sink]))
            if receipt.get("result_observation_id"):
                final_observation = receipt["result_observation_id"]
            pending = sink
            chunk_status = receipt.get("status")
            if execution_unconfirmed(receipt):
                stop, status = ("chunk_unknown", receipt.get("reason")), "unknown"
                break
            if harness.episode_done.is_set():
                stop = ("episode_ended", None)
                break
            if chunk_status != "completed":
                stop = (("safety_stop", receipt.get("reason")) if receipt.get("reason") == "ik_failure_stop"
                        else ("chunk_" + (chunk_status if chunk_status in ("rejected", "failed", "stopped") else "unknown"),
                              receipt.get("reason")))
                break
            chunks_since_check += 1
            robot_state = None
            if tracker is not None or kinematic_enabled:
                robot_state = _latest_robot_state(harness)
            if tracker is not None:
                tracker.record_aperture(steps, robot_state)
            chunk_health = None
            if kinematic_enabled:
                active_for_health = (
                    [s for s in SIDES if current["atom"].get(s) is not None]
                    if current is not None and isinstance(current.get("atom"), dict)
                    else list(SIDES)
                )
                chunk_health = assess_chunk_health(
                    rows[:executed] if isinstance(executed, int) and executed > 0 else rows,
                    active_for_health,
                    chunk_ik=receipt.get("ee_chunk_ik"),
                    robot_state_before=state_before_chunk,
                    robot_state_after=robot_state,
                    prev_q=prev_calibrated_p,
                    curr_q=last_calibrated_p,
                    q_raw=last_raw_q,
                    q_start_raw=first_raw_q,
                    prev_end_vel=prev_end_vel,
                    ode_vel_cv=ode_cv,
                    mc_logit_mean=haz_logit_mean,
                    mc_logit_std=haz_logit_std,
                    mc_drop_mean=haz_drop_mean,
                    mc_drop_std=haz_drop_std,
                )
                if chunk_health.get("ode_vel_cv") is not None:
                    ode_vel_cv_values.append(float(chunk_health["ode_vel_cv"]))
                prev_end_vel = chunk_health.get("end_velocities") or prev_end_vel
                last_chunk_vel_flip = bool(chunk_health.get("inter_chunk_vel_reversal"))
                flags = chunk_health.get("hazard_flags") or []
                if "ee_stall_3cm" in flags:
                    stalled_chunks += 1
                else:
                    stalled_chunks = 0
                if "inter_chunk_vel_reversal" in flags:
                    vel_flip_chunks += 1
                if "low_straightness" in flags:
                    low_straight_chunks += 1
                if "ik_stress" in flags:
                    ik_stress_chunks += 1
                if chunk_health.get("aperture_slip_detected"):
                    aperture_slip_any = True
                if chunk_health.get("empty_close_detected"):
                    empty_close_any = True
                if isinstance(chunk_health.get("p_hazard"), (int, float)):
                    max_p_hazard = max(max_p_hazard, float(chunk_health["p_hazard"]))
                for flag in flags:
                    if flag not in kinematic_warnings:
                        kinematic_warnings.append(flag)
            # M3.1: In-loop zero-token empty-close micro-recovery (open + lift +Z once before advancing to Place).
            if (empty_close_retry_max > 0 and tracker is not None
                    and post_close is None and hold_start is None):
                close_arms = [s for s in SIDES if ends[motion_index].get(s) == "close"]
                empty_fired = bool(chunk_health and chunk_health.get("empty_close_detected"))
                if not empty_fired and event is not None and close_arms and robot_state is not None:
                    for ev in event["events"]:
                        if ev.get("gripper") == "closed" and ev["arm"] in close_arms:
                            ap_m = _measured_aperture_m(robot_state, ev["arm"])
                            if ap_m is not None and (ap_m / ARX_MAX_OPENING_M) <= EMPTY_CLOSE_APERTURE_MAX_NORM:
                                empty_fired = True
                                break
                if (close_arms and empty_fired
                        and motion_empty_close_retries < empty_close_retry_max
                        and (budget - steps) >= EMPTY_CLOSE_MIN_BUDGET_REMAINING):
                    rec_poses = _capture_lock_targets(pending, harness)
                    if len(rec_poses) < 2 and last_row is not None:
                        for side in SIDES:
                            if side not in rec_poses and f"{side}_ee_pose" in last_row and f"{side}_ee_joint_state" in last_row:
                                rec_poses[side] = dict(
                                    ee_pose=[float(v) for v in last_row[f"{side}_ee_pose"]],
                                    ee_joint_state=[float(last_row[f"{side}_ee_joint_state"][0])],
                                )
                    if all(s in rec_poses for s in SIDES):
                        rec_steps_req = min(EMPTY_CLOSE_RECOVERY_STEPS, max(1, budget - steps))
                        rec_rows = _build_empty_close_recovery_rows(
                            rec_poses, motion_lock_targets, close_arms, motion_open_grippers,
                            empty_close_lift_m, rec_steps_req, lock_passive,
                        )
                        _discard_pending(pending)
                        rec_action_id = f"{delegation_id}-empty-retry-{empty_close_retries:02d}"
                        rec_action = dict(
                            schema_version="0.1", **harness.identity, world_kind="observed", type="EEChunkAction",
                            action_id=rec_action_id, based_on_observation_id=harness.latest["observation_id"],
                            frame_id=FRAME_ID, pose_convention=EE_CHUNK_POSE_CONVENTION, actions=rec_rows,
                            timeout_s=settings.chunk_timeout_s, policy_capture=True,
                            ik_failure_stop_steps=settings.ik_failure_stop_steps,
                            policy_provenance=dict(
                                delegation_id=delegation_id, generator="atom_empty_close_micro_recovery",
                                retry_index=empty_close_retries, lift_m=empty_close_lift_m, arms=list(close_arms),
                            ),
                        )
                        rec_sink = []
                        rec_result = harness.execute(rec_action, correlation, policy_capture=rec_sink)
                        chunk_ids.append(rec_action_id)
                        rec_receipt = rec_result["receipt"]
                        rec_executed = rec_receipt.get("executed_native_steps")
                        if type(rec_executed) is int and rec_executed >= 0:
                            steps += rec_executed
                        elif rec_receipt.get("status") != "rejected":
                            steps_known = False
                        if rec_executed and rec_executed > 0:
                            last_row = rec_rows[min(rec_executed, len(rec_rows)) - 1]
                        for side, counts in (rec_receipt.get("ee_chunk_ik") or {}).items():
                            if side in ik and type(counts.get("failed_steps")) is int:
                                ik[side] += counts["failed_steps"]
                        observer_chunks.append(dict(
                            action_id=rec_action_id, status=rec_receipt.get("status"),
                            reason=rec_receipt.get("reason"), executed_native_steps=rec_executed,
                            empty_close_recovery=True,
                            capture=[capture_summary(item) for item in rec_sink],
                        ))
                        if rec_receipt.get("result_observation_id"):
                            final_observation = rec_receipt["result_observation_id"]
                        motion_empty_close_retries += 1
                        empty_close_retries += 1
                        harness.store.event("policy_delegation.empty_close_retry", dict(
                            delegation_id=delegation_id, motion=motion_index + 1, policy_steps=steps,
                            arms=list(close_arms), lift_m=empty_close_lift_m,
                            executed_native_steps=rec_executed, retry_count=empty_close_retries,
                        ), correlation, source="policy_delegation")
                        pending = rec_sink
                        rec_status = rec_receipt.get("status")
                        if execution_unconfirmed(rec_receipt):
                            stop, status = ("chunk_unknown", rec_receipt.get("reason")), "unknown"
                            break
                        if harness.episode_done.is_set():
                            stop = ("episode_ended", None)
                            break
                        if rec_status != "completed":
                            stop = (("safety_stop", rec_receipt.get("reason"))
                                    if rec_receipt.get("reason") == "ik_failure_stop"
                                    else ("chunk_" + (rec_status if rec_status in ("rejected", "failed", "stopped")
                                                      else "unknown"), rec_receipt.get("reason")))
                            break
                        if not rec_sink:
                            stop = ("policy_input_unavailable", "empty_close_recovery_returned_no_policy_capture")
                            break
                        # Keep only the final lifted-open frame and reset recent short-term memory + gripper tracker
                        # so Atom re-grasps cleanly without stale failed-grasp frames.
                        pending = [keep_final_head(rec_sink[-1])]
                        if atom:
                            try:
                                ctx_key = "d" + digest(f"{delegation_id}-retry-{empty_close_retries}")[:24]
                                if memory == "delegation":
                                    policy.reset(task_id=task_id, context_key=ctx_key)
                                else:
                                    policy.reset(task_id=task_id, context_key=ctx_key, memory=memory,
                                                 episode_key=episode_key(harness, settings))
                            except Exception as error:
                                _discard_pending(pending)
                                stop = _stop_from_bridge(error)
                                break
                        for s in close_arms:
                            tracker.state[s] = "open"
                        tracker.begin(ends[motion_index], motion_index + 1, policy_step=steps)
                        tracker.record_aperture(steps, _latest_robot_state(harness))
                        chunks_since_check = 0
                        stalled_chunks = 0
                        prev_end_vel = None
                        continue
            if post_close is not None and steps - post_close["start_policy_step"] >= post_close["requested"]:
                post_close["ended_by"] = "elapsed"
                stop = post_close_stop
                break
            if hold_start is not None and steps - hold_start >= hold_steps:
                # Hold item elapsed (wall_oss.atom_l1_hold_steps): advance, or end the call after the last item. A hold
                # declares no end events, so ``event`` is always None here.
                held = steps - hold_start
                hold_log[-1].update(policy_steps=held, end="hold_elapsed")
                if motion_index + 1 >= len(motions):
                    stop = (MOTIONS_DONE, f"hold elapsed after {held} policy steps in the last motion "
                                          f"({motion_index + 1} of {len(motions)})")
                    break
                motion_index += 1
                start_motion()
                motion_empty_close_retries = 0
                coarse_transport_travel_m = 0.0
                coarse_transport_chunks = 0
                current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                       advance=dict(atom=motions[motion_index], motion=motion_index + 1,
                                                    trigger="hold_elapsed", hold_policy_steps=held,
                                                    **({"hold": True} if holds[motion_index] else {})))
                chunks_since_check = 0
            if event is not None and not physical_close_check:
                # wall_oss.atom_l1_physical_close_check = false (the default, as at 0a55aaf): a settled close advances
                # or returns without consulting the measured jaw; nothing is deferred, and the settle rows still follow
                # max_close_settle_rows. Evidence (0c08a93, two RoboDojo 10x5 runs on 2026-12-05): the call handed back
                # a median 11 policy steps after the close event, and part of that delay is this confirmation: a jaw not
                # yet confirmed costs 4-row re-plans up to max_close_settle_rows (0c08a93 smoke, 9 close checks: 5
                # confirmed nearly shut, 3 deferrals, 1 timeout; the organize_table alarm-clock grasp waited 12 rows).
                # Effect: runs with the check on and off separate the settle cut from the confirmation wait.
                if any(item.get("gripper") == "closed" for item in event["events"]):
                    inferences[-1]["physical_close_check"] = False
            elif event is not None:
                if any(item.get("gripper") == "closed" for item in event["events"]):
                    # Stopped jaws confirm a close: nearly shut, or stalled on a wide object (post-chunk snapshots);
                    # waiting is bounded by max_close_settle_rows extra rows across deferrals (gripper_events.py).
                    confirmed, physical_details = verify_physical_close(
                        robot_state, event["events"], history=tracker.apertures, policy_step=steps,
                        motion_start_step=tracker.motion_start_step, waited_rows=tracker.close_wait_rows(steps),
                        max_wait_rows=tracker.max_close_settle_rows)
                    if confirmed and any(info.get("aperture_normalized") is not None
                                         for info in physical_details.values()):
                        # Audit record (measured backends only; unmeasured ones keep their records unchanged).
                        inferences[-1]["physical_close"] = physical_details
                        event = dict(event, close_confirmation=physical_details)
                    if not confirmed:
                        inferences[-1]["physical_close_unconfirmed"] = physical_details
                        harness.store.event(
                            "policy_delegation.physical_close_unconfirmed",
                            dict(delegation_id=delegation_id, motion=motion_index + 1, policy_steps=steps,
                                 details=physical_details, **({"deferred": False} if settle_within_chunk else {})),
                            correlation,
                            source="policy_delegation",
                        )
                        if settle_within_chunk:
                            # wall_oss.atom_l1_settle_within_chunk: the close is not waited for on a further inference
                            # under the same motion text; the measurement stays on the advance record.
                            event = dict(event, close_unconfirmed=physical_details)
                        else:
                            tracker.defer_close_confirmation(event, policy_step=steps)
                            event = None
            if event is not None and (motion_index + 1 >= len(motions)
                                      or (delegation_mode == "coarse_handoff" and not synergy_v4)):
                arms = ", ".join(f"{item['arm']} gripper {item['gripper']} at policy step {item['policy_step']}"
                                 for item in event["events"])
                stop = (MOTIONS_DONE, f"{arms} in the last motion ({motion_index + 1} of {len(motions)})")
                if not (post_close_steps and any(item.get("gripper") == "closed" for item in event["events"])):
                    if (supervisor is not None and getattr(settings, "monitor_goal_aware", False)
                            and any(item.get("gripper") == "opened" for item in event["events"])
                            and delegation_mode != "coarse_handoff"):
                        chunks_since_check = 0
                        sup_public = dict(public, max_policy_steps=budget) if adaptive_budget_extended_steps else public
                        fired = _supervise(harness, supervisor, settings, sup_public, steps, head_history, monitor, correlation,
                                           instruction=(atom_levels.supervisor_instruction(
                                               current, "supervisor" if advance else "fixed") if current is not None else None),
                                           motions=atom_levels.atom_line(current["atom"]) if advance else None)
                        monitor.pop("next_motion", None)
                        last_mon = monitor.get("last") or {}
                        verdict = last_mon.get("verdict")
                        if fired is not None and fired[0] == "monitor_takeover":
                            stop = fired
                        elif verdict == "takeover":
                            if getattr(settings, "atom_pareto_tier", None) == "oneturn_vla":
                                # In 1-turn VLA mode (monitor_takeover_consecutive=99), do not abort remaining
                                # queued subtasks on a single terminal takeover verdict; allow at most one
                                # continuation or advance cleanly as MOTIONS_DONE.
                                if steps < budget and open_continuations < 1:
                                    open_continuations += 1
                                    stop = None
                                    tracker.begin(ends[motion_index], motion_index + 1, policy_step=steps)
                                else:
                                    stop = (MOTIONS_DONE, stop[1] + " (terminal check noted incomplete release; continuing oneturn_vla)")
                            else:
                                stop = ("monitor_takeover",
                                        f"terminal release check judged subgoal incomplete at policy step {steps}: "
                                        + str(last_mon.get("reason") or "unstable or unseated release"))
                        elif verdict == "normal" and steps < budget and open_continuations < 2:
                            open_continuations += 1
                            stop = None
                            tracker.begin(ends[motion_index], motion_index + 1, policy_step=steps)
                        elif verdict == "done":
                            stop = (MOTIONS_DONE, stop[1] + " (terminal check confirmed seated/done)")
                        elif verdict == "normal":
                            stop = (MOTIONS_DONE, stop[1] + " (terminal check noted subgoal still in progress)")
                    if stop is not None:
                        break
                else:
                    # The last motion ended on a close: continue under the same texts (see post_close_steps above).
                    post_close = dict(requested=post_close_steps, executed=0, start_policy_step=steps, ended_by=None,
                                      done_verdicts=0)
                    post_close_stop, stop = stop, None
            elif event is not None:
                motion_index += 1
                start_motion()
                motion_empty_close_retries = 0
                coarse_transport_travel_m = 0.0
                coarse_transport_chunks = 0
                if lock_passive or empty_close_retry_max > 0:
                    motion_lock_targets = _capture_lock_targets(pending, harness)
                if empty_close_retry_max > 0:
                    motion_open_grippers = _motion_open_grippers(harness, motion_lock_targets)
                # arm / gripper / event_policy_step: the event that completed the motion; arm_events: every required one.
                current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                       advance=dict(atom=motions[motion_index], motion=motion_index + 1, trigger="gripper_event",
                                                    arm=event["arm"], gripper=event["gripper"],
                                                    event_policy_step=event["policy_step"],
                                                    settled_by=event.get("settled_by"),
                                                    settled_policy_step=event.get("settled_policy_step"),
                                                    arm_events=[{key: item[key] for key in ("arm", "gripper", "policy_step")}
                                                                for item in event["events"]],
                                                    **({"close_confirmation": event["close_confirmation"]}
                                                       if "close_confirmation" in event else {}),
                                                    **({"close_unconfirmed": event["close_unconfirmed"]}
                                                       if "close_unconfirmed" in event else {}),
                                                    **({"hold": True} if hold_start is not None else {})))
                # The supervisor checks the new motion after its own cadence of chunks.
                chunks_since_check = 0
                stalled_chunks = 0
            # M3.2: 2-stage coarse_handoff motion 1 kinematic arrival settle (moved >= 0.05 m then decelerated < 0.02 m).
            if (synergy_v4 and delegation_mode == "coarse_handoff"
                    and tracker is not None and motions is not None and len(motions) == 2
                    and motion_index == 1 and event is None
                    and all(ends[motion_index].get(s, "none") == "none" for s in SIDES)):
                active_transport_arms = ([s for s in SIDES if current["atom"].get(s) is not None]
                                         if current is not None and isinstance(current.get("atom"), dict)
                                         else list(SIDES))
                exec_slice = effective_rows[:executed] if isinstance(executed, int) and executed > 0 else effective_rows
                chunk_disp_m = max((_chunk_arm_disp_m(exec_slice, s) for s in active_transport_arms), default=0.0)
                urgent_hazard = bool(chunk_health and any(
                    h in ("ik_stress", "aperture_slip") for h in (chunk_health.get("hazard_flags") or ())
                ))
                if (coarse_transport_chunks > 0
                        and coarse_transport_travel_m >= COARSE_TRANSPORT_MIN_TRAVEL_M
                        and chunk_disp_m < COARSE_TRANSPORT_SETTLE_DISP_M
                        and not urgent_hazard):
                    stop = (MOTIONS_DONE,
                            f"2-stage coarse_handoff transport settled kinematically at policy step {steps} "
                            f"(travel_m={coarse_transport_travel_m:.3f}, final_disp_m={chunk_disp_m:.3f})")
                    break
                coarse_transport_travel_m += chunk_disp_m
                coarse_transport_chunks += 1
            run_supervisor = False
            if supervisor is not None and steps < budget:
                if use_adaptive_supervision:
                    run_supervisor, sup_reason = should_run_adaptive_monitor(
                        chunks_since_check=chunks_since_check,
                        every=every,
                        steps=steps,
                        min_takeover_steps=min_takeover_steps,
                        budget=budget,
                        chunk_health=chunk_health,
                        stalled_chunks=stalled_chunks,
                        max_skip_chunks=max_skip_chunks,
                        calibrated_p=last_calibrated_p,
                        soft_warn_p=getattr(settings, "atom_mc_soft_warn_probability", None),
                        supervision_mode=supervision_mode,
                    )
                    if not run_supervisor and chunks_since_check >= every and sup_reason == "healthy_fast_path_skip":
                        monitor_skipped_chunks += 1
                else:
                    run_supervisor = chunks_since_check >= every
            if run_supervisor:
                chunks_since_check = 0
                sup_public = dict(public, max_policy_steps=budget) if adaptive_budget_extended_steps else public
                fired = _supervise(harness, supervisor, settings, sup_public, steps, head_history, monitor, correlation,
                                   instruction=(atom_levels.supervisor_instruction(
                                       current, "supervisor" if advance else "fixed") if current is not None else None),
                                   motions=atom_levels.atom_line(current["atom"]) if advance else None)
                proposal = monitor.pop("next_motion", None)
                if fired is not None and post_close is not None and fired[0] == "monitor_done":
                    # Continuation: a done verdict is only counted; a takeover ends the call below as usual.
                    post_close["done_verdicts"] += 1
                    fired = None
                if post_close is not None:
                    proposal = None
                if fired is not None and hold_start is not None and fired[0] == "monitor_done":
                    # A hold ends on its step count only; the done verdict is counted on the hold record.
                    hold_log[-1]["done_verdicts_ignored"] += 1
                    fired = None
                elif fired is not None and tracker is not None and fired[0] == "monitor_done" and motion_index + 1 < len(motions):
                    # The supervisor judged the current motion done: start the next one instead of ending the call.
                    motion_index += 1
                    start_motion()
                    motion_empty_close_retries = 0
                    coarse_transport_travel_m = 0.0
                    coarse_transport_chunks = 0
                    if lock_passive or empty_close_retry_max > 0:
                        motion_lock_targets = _capture_lock_targets(pending, harness)
                    if empty_close_retry_max > 0:
                        motion_open_grippers = _motion_open_grippers(harness, motion_lock_targets)
                    current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                           advance=dict(atom=motions[motion_index], motion=motion_index + 1, trigger="supervisor_done",
                                                        supervisor_reason=(monitor.get("last") or {}).get("reason"),
                                                        **({"hold": True} if hold_start is not None else {})))
                    fired = None
                    stalled_chunks = 0
                elif fired is not None:
                    stop = fired
                    break
                if proposal is not None:
                    current = _atom_update(harness, public, current, proposal, steps, atom_updates, monitor, correlation)
            if not sink:
                stop = ("policy_input_unavailable", "chunk_returned_no_policy_capture")
                break
        brake_on_takeover = bool(getattr(settings, "fusion_brake_on_takeover", True))
        if (last_predicted is not None and stop is not None
                and trajectory_fusion.brake_applies(fusion_mode, stop[0], brake_on_takeover=brake_on_takeover)):
            fusion = _fusion_brake(harness, settings, fusion_mode, delegation_id, last_predicted, last_executed,
                                   stop[0], correlation)
        loop_ended = True
    finally:
        tail = None
        if (atom and loop_ended and inferences and pending
                and stop is not None and stop[0] not in ("policy_timeout", "policy_error")):
            tail = _merge_tail_frames(policy, pending)
        for item in pending:
            discard_policy_capture(item)
    if post_close is not None:
        post_close["executed"] = steps - post_close["start_policy_step"]
        if post_close["ended_by"] is None:
            if stop[0] in ("max_policy_steps", "native_budget_exhausted"):
                # A budget ran out during the continuation: the motions are done, the call returns as motions_done.
                post_close.update(ended_by="budget", budget=stop[0])
                stop = post_close_stop
            else:
                post_close["ended_by"] = "takeover" if stop[0] == "monitor_takeover" else stop[0]
        if stop is post_close_stop:
            stop = (stop[0], stop[1] + f"; then {post_close['executed']} more policy steps after the close"
                    + ("" if post_close["ended_by"] == "elapsed" else
                       f" of {post_close['requested']} (step budget reached)"))
    reason, detail = stop
    if status is None:
        status = ("finished" if reason in FINISHED_STOP_REASONS else
                  "stopped" if reason in ("safety_stop", "cancelled", "chunk_stopped")
                               or (reason == "atom_low_confidence" and bool(chunk_ids)) else
                  "unknown" if reason == "chunk_unknown" else
                  "rejected" if not chunk_ids else "failed")
    receipt = dict(delegation_id=delegation_id, status=status, stop_reason=reason, stop_detail=detail,
                   policy_steps_used=steps if steps_known else None, max_policy_steps=budget, replan_steps=replan,
                   inference_calls=len(inferences), chunk_action_ids=chunk_ids, instruction=active_instruction,
                   instruction_source=public["instruction_source"], subtask_note=public["subtask_note"],
                   final_observation_id=final_observation, ik_failed_steps=ik, last_policy_action=_last_action(last_row))
    if arm_arbitration_record is not None:
        receipt["arm_arbitration"] = arm_arbitration_record
    if empty_close_retries > 0 or empty_close_retry_max > 0:
        receipt["empty_close_retries"] = empty_close_retries
    if adaptive_budget_extended_steps > 0:
        receipt["adaptive_budget_extended_steps"] = adaptive_budget_extended_steps
    if passive_lock_summary is not None:
        receipt["passive_arm_lock"] = passive_lock_summary
        if passive_lock_summary.get("suppressed_large_motion") and reason in ("monitor_takeover", "max_policy_steps"):
            locked_names = ",".join(passive_lock_summary["locked_arms"])
            delta_mm = round(passive_lock_summary["max_suppressed_pos_delta_m"] * 1000.0)
            note = (f" Note: locked passive arm ({locked_names}) had {delta_mm} mm motion suppressed; "
                    "retry with that arm active or lock_passive_arm=false if bimanual coordination is needed.")
            receipt["stop_detail"] = (receipt["stop_detail"] or "") + note
    if delegation_mode is not None:
        receipt["delegation_mode"] = delegation_mode
    if kinematic_enabled:
        kh = dict(
            stalled_chunks=stalled_chunks,
            vel_flip_chunks=vel_flip_chunks,
            low_straightness_chunks=low_straight_chunks,
            ik_stress_chunks=ik_stress_chunks,
            aperture_slip_detected=aperture_slip_any,
            empty_close_detected=empty_close_any,
            max_p_hazard=round(max_p_hazard, 4),
            warnings=kinematic_warnings,
            monitor_skipped_chunks=monitor_skipped_chunks,
        )
        if ode_vel_cv_values:
            kh["max_ode_vel_cv"] = round(max(ode_vel_cv_values), 5)
            kh["last_ode_vel_cv"] = round(ode_vel_cv_values[-1], 5)
        receipt["kinematic_health"] = kh
    if getattr(settings, "atom_synergy", False):
        handoff_state = extract_handoff_state(_latest_robot_state(harness))
        if handoff_state is not None:
            receipt["handoff_state"] = handoff_state
    if monitor is not None:
        receipt["monitor"] = {key: value for key, value in monitor.items() if key != "streak"}
    if mc_log is not None:
        scores = [item["q_l2"] for item in mc_log]
        mc_entry = dict(min_probability=settings.atom_mc_min_probability,
                        **({"gate_inferences": settings.atom_mc_gate_inferences}
                           if getattr(settings, "atom_mc_gate_inferences", None) is not None else {}),
                        prompt=getattr(settings, "atom_mc_prompt", "l2_only"), inferences=mc_log,
                        q_l2_first=scores[0] if scores else None, q_l2_min=min(scores) if scores else None,
                        q_l2_last=scores[-1] if scores else None)
        if calibrated_mode:
            cal_scores = [item["calibrated_confidence"] for item in mc_log if "calibrated_confidence" in item]
            mc_entry.update(
                calibrated_first=cal_scores[0] if cal_scores else None,
                calibrated_min=min(cal_scores) if cal_scores else None,
                calibrated_last=cal_scores[-1] if cal_scores else None,
                calibration=dict(temperature=cal_temp, logit_bias=cal_bias),
                remaining_steps_mode=mc_rem_mode,
            )
            if last_rejection_diag is not None:
                mc_entry["risk_factors"] = last_rejection_diag["risk_factors"]
                mc_entry["suggested_preconditioning"] = last_rejection_diag["suggested_preconditioning"]
        receipt["atom_mc"] = mc_entry
    if atom_updates is not None:
        receipt["atom_updates"] = atom_updates
    if tracker is not None:
        receipt["motions_given"], receipt["motion_reached"] = len(motions), motion_index + 1
        # The declared end events per motion, the required events that fired (motion, arm, gripper, policy_step) and the
        # transitions that ended nothing (reason other_direction / arm_none / after_arm_event).
        receipt["motion_ends"] = ends
        receipt["end_events"] = tracker.fired
        receipt["ignored_gripper_events"] = tracker.ignored
        if post_close is not None:
            receipt["post_close"] = post_close
    if hold_log is not None:
        # wall_oss.atom_l1_hold_steps > 0: hold items given and reached; each reached hold with its executed steps and
        # how it ended (hold_elapsed, or the stop reason of the call when it ended during the hold).
        if hold_log and hold_log[-1]["end"] is None:
            hold_log[-1].update(policy_steps=steps - hold_log[-1]["start_policy_step"], end=reason)
        receipt["holds_given"], receipt["holds_reached"] = sum(1 for hold in holds if hold), len(hold_log)
        receipt["holds"] = hold_log
    return receipt, dict(inferences=inferences, chunks=observer_chunks,
                         policy_client=getattr(policy, "metadata", None), **({"tail_frames": tail} if tail else {}),
                         **({"fusion": fusion} if fusion is not None else {}))


def _fusion_brake(harness, settings, mode, delegation_id, predicted, executed, stop_reason, correlation):
    """Brake tail at the hand-back (trajectory_fusion.brake_rows): recorded in shadow mode, executed in exec mode as one
    more EEChunkAction through Harness.execute. Never changes the call's stop reason or receipt; the brake's native
    steps are reported here and not counted as policy steps."""
    rows, info = trajectory_fusion.brake_rows(predicted, executed, getattr(settings, "fusion_brake_rows", 4))
    record = dict(mode=mode, stop_reason=stop_reason, executed_rows_of_last_chunk=executed, **info)
    if rows is not None and mode == "exec":
        native_remaining = harness.action_budget().get("native_steps_remaining")
        if harness.episode_done.is_set():
            record["skipped"] = "episode_ended"
        elif native_remaining is not None and native_remaining < len(rows):
            record["skipped"] = "native_budget"
        elif harness.latest is None:
            record["skipped"] = "current_observation_unavailable"
        else:
            action = dict(schema_version="0.1", **harness.identity, world_kind="observed", type="EEChunkAction",
                          action_id=f"{delegation_id}-brake", based_on_observation_id=harness.latest["observation_id"],
                          frame_id=FRAME_ID, pose_convention=EE_CHUNK_POSE_CONVENTION, actions=rows,
                          timeout_s=settings.chunk_timeout_s, policy_capture=False,
                          ik_failure_stop_steps=settings.ik_failure_stop_steps,
                          policy_provenance=dict(delegation_id=delegation_id, generator="trajectory_fusion.brake",
                                                 brake_rows=len(rows)))
            try:
                receipt = harness.execute(action, correlation)["receipt"]
            except Exception as error:  # the hand-back proceeds; the failure is recorded
                record.update(executed=False, error=str(error)[:300])
            else:
                record.update(executed=True, action_id=action["action_id"], status=receipt.get("status"),
                              reason=receipt.get("reason"), executed_native_steps=receipt.get("executed_native_steps"))
    elif rows is not None:
        record["executed"] = False
    if rows is not None:
        record["rows"] = rows
    harness.store.event("fusion.brake", dict(delegation_id=delegation_id, **{k: v for k, v in record.items() if k != "rows"}),
                        correlation, source="policy_delegation")
    return record


def _explicit_recent(policy):
    """True when the policy client runs its Atom session in explicit recent mode: the mode it resolved at start from
    the configuration and the server's hello capabilities, as reported in its ready line (``metadata``). Anything else
    (strict, legacy, a policy without that report) counts as strict."""
    metadata = getattr(policy, "metadata", None)
    return isinstance(metadata, dict) and metadata.get("recent_mode") == "explicit"


def _merge_tail_frames(policy, pending):
    """Call end (Atom): pass the final chunk's capture to the policy session before it is discarded.

    The capture of a chunk is consumed by the NEXT inference, so the rows executed after a call's last inference never
    reached the session. Evidence (2026-12-05 smoke, organize_table l1): the third call started with 11 recent frames
    instead of 15 because control steps 228 and 232 of the previous call's final chunk were missing, and the frame the
    session took for the hand-back was the start of that chunk, not the real last frame. The process policy only sends
    this in explicit recent mode (strict/legacy exchanges stay byte-identical). Best effort: a failure is recorded in
    the observer record and never changes the call's stop reason or status. Returns that record, or None."""
    merge = getattr(policy, "add_tail_frames", None)
    if not callable(merge):
        return None
    try:
        reply = merge([capture_path(item) for item in pending])
    except Exception as error:
        return dict(captures=len(pending), error=f"{type(error).__name__}: {error}"[:300])
    if not isinstance(reply, dict):
        return None
    return dict(captures=len(pending), **{key: reply[key] for key in ("added", "last_frame", "error") if key in reply})


def monitor_mode(settings):
    """'gpt' when calls at this run's gate run under the camera supervisor, else 'none'."""
    return "gpt" if supervised(settings.gate) else "none"


def _supervisor(harness, settings):
    """The camera supervisor of this run, created once per harness; tests inject delegate_monitor."""
    if monitor_mode(settings) != "gpt":
        return None
    if getattr(harness, "delegate_monitor", None) is None:
        harness.delegate_monitor = GptProgressMonitor.from_settings(settings)
    return harness.delegate_monitor


def _camera_bytes(harness, observation, cameras=CAMERA_IDS):
    """Stored RGB bytes of the requested cameras of an observation bundle (missing cameras are skipped)."""
    out = {}
    for camera in (observation or {}).get("cameras") or []:
        if camera.get("camera_id") in cameras and camera.get("rgb_ref"):
            try:
                out[camera["camera_id"]] = harness.store.resolve_artifact(camera["rgb_ref"],
                                                                         ("actor", "internal", "observer"))[1]
            except Exception:
                continue
    return out


def _atom_update(harness, public, current, proposal, steps, atom_updates, monitor, correlation, advance=None):
    """Apply a supervisor's next_motion (verdict normal): the new Atom Task with a new atom_key, logged and listed in the
    receipt; a malformed, all-still or unchanged proposal is logged and ignored. Returns the task levels sent next.

    ``advance`` (wall_oss.atom_level_updates = gripper): the next item of the call's motion list, validated at admission,
    as dict(atom={left, right}, motion=1-based item, trigger='gripper_event'|'supervisor_done', ...details); it is applied
    the same way (new atom_key, logged event, receipt entry) with the details in the record."""
    if advance is not None:
        details = dict(advance)
        atom = details.pop("atom")
        key = (current.get("atom_key") or 0) + 1
        record = dict(policy_steps=steps, atom_key=key, atom_task=atom_levels.atom_line(atom), **details)
        atom_updates.append(record)
        harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"], applied=True,
                                                                   atom=atom, **record), correlation,
                            source="policy_delegation")
        return dict(current, atom=atom, atom_key=key)
    try:
        atom = atom_levels.next_atom(current["atom"], proposal)
    except ValueError as error:
        harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"],
            policy_steps=steps, applied=False, error=str(error), proposal=proposal), correlation,
            source="policy_delegation")
        return current
    key = (current.get("atom_key") or 0) + 1
    record = dict(policy_steps=steps, atom_key=key, atom_task=atom_levels.atom_line(atom),
                  supervisor_reason=(monitor.get("last") or {}).get("reason"))
    atom_updates.append(record)
    harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"], applied=True,
                                                               atom=atom, **record), correlation, source="policy_delegation")
    return dict(current, atom=atom, atom_key=key)


def _supervise(harness, supervisor, settings, public, steps, head_history, monitor, correlation, instruction=None,
               motions=None):
    """One supervisor check after a chunk; returns (reason, detail) or None and appends the current head image to
    head_history (the start image, then one per check). ``instruction`` replaces the delegated instruction in the
    supervisor's question (atom_levels_v1: the level judged for done). ``motions`` (the current Atom Task line) also asks
    the supervisor for the next motions (wall_oss.atom_level_updates = supervisor); a proposal given with verdict
    normal is left in monitor['next_motion'] for the loop, any other is only logged."""
    images = _camera_bytes(harness, harness.latest)
    context = dict(task_instruction=(harness.latest or {}).get("task_instruction"),
                   instruction=instruction or public["instruction"],
                   note=public.get("subtask_note"), steps=steps)
    if getattr(settings, "monitor_goal_aware", False):
        context["goal_aware"] = True
    if motions is not None:
        context["addendum"] = atom_delegation_gate.supervisor_motions(motions)
    # The head camera at the call start and at up to SEQUENCE_HISTORY earlier checks, oldest first.
    shown = head_history[:1] + head_history[1:][-SEQUENCE_HISTORY:]
    if shown:
        images["history"] = [data for _, data in shown]
    context.update(budget=public["max_policy_steps"], history_steps=[step for step, _ in shown])
    if not any(name in images for name in CAMERA_IDS):
        result = dict(verdict=None, error="no_camera_images")
    else:
        try:
            result = supervisor.check(harness.actor_presentation.present(context), images)
        except Exception as error:  # a monitor never ends a call by failing
            result = dict(verdict=None, error=f"{type(error).__name__}: {error}"[:300])
    monitor["checks"] += 1
    usage = result.get("usage") or {}
    total = usage.get("total_tokens")
    if type(total) is int:
        monitor["total_tokens"] += total
    verdict = result.get("verdict")
    if verdict in monitor["verdicts"]:
        monitor["verdicts"][verdict] += 1
        monitor["streak"] = monitor["streak"] + 1 if verdict == "takeover" else 0
    else:
        monitor["errors"] += 1   # counted as normal
        monitor["streak"] = 0
    monitor["last"] = dict(policy_steps=steps, verdict=verdict, confidence=result.get("confidence"),
                           reason=result.get("reason"), error=result.get("error"))
    harness.store.event("policy_delegation.monitor", dict(delegation_id=public["delegation_id"], policy_steps=steps,
        verdict=verdict, confidence=result.get("confidence"), reason=result.get("reason"), error=result.get("error"),
        usage=usage or None, latency_s=result.get("latency_s"), attempts=result.get("attempts"),
        model=result.get("model"), takeover_streak=monitor["streak"], completed=result.get("completed"),
        history_steps=context.get("history_steps"), next_motion=result.get("next_motion")), correlation,
        source="policy_delegation")
    if motions is not None and verdict == "normal" and result.get("next_motion") is not None:
        monitor["next_motion"] = result["next_motion"]
    if images.get("cam_head"):
        head_history.append((steps, images["cam_head"]))
    if verdict == "done":
        return "monitor_done", f"supervisor at policy step {steps}: {result.get('reason') or 'subtask done'}"
    if verdict == "takeover" and monitor["streak"] >= settings.monitor_takeover_consecutive:
        return ("monitor_takeover", f"supervisor judged {monitor['streak']} checks in a row (last at policy step "
                                    f"{steps}) that the policy is not completing the instruction: "
                                    f"{result.get('reason') or ''}")
    return None


def run_zero_llm_l3_fallback(harness, *, correlation=None):
    """Zero-token Pure-VLA L3 closed-loop fallback when Pareto call-cap finalizer takes over."""
    from dataclasses import replace

    policy = getattr(harness, "delegate_policy", None)
    settings = getattr(harness.config, "wall_oss", None)
    if (policy is None or settings is None or getattr(settings, "adapter", "wallx") != "atom"
            or harness.latest is None or harness.native_ended() or not harness.accepting or harness.cancel.is_set()):
        return 0
    rem = harness.action_budget().get("native_steps_remaining")
    if not isinstance(rem, int) or rem <= 0:
        return 0
    native = harness.latest.get("task_instruction")
    native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
    if not native:
        return 0
    fb_settings = replace(
        settings,
        gate="none",
        replan_steps=16,
        atom_dynamic_replan_min_steps=None,
        atom_mc_min_probability=None,
        atom_mc_soft_warn_probability=None,
        atom_synergy=False,
        atom_synergy_v4=False,
        atom_synergy_v6=False,
        atom_mc_omit_l3_fallback=False,
        atom_max_non_progress_calls=None,
        atom_arm_arbitration=False,
        atom_lock_passive_arm=False,
        atom_empty_close_retry_max=0,
        atom_adaptive_budget_multiplier=1.0,
    )
    corr = dict(correlation or {})
    delegation_id = f"pareto-vla-fallback-{new_id('fb')[:10]}"
    public = dict(
        observation_id=harness.latest["observation_id"],
        based_on_observation_id=harness.latest["observation_id"],
        delegation_id=delegation_id,
        instruction=native,
        instruction_source="native_task_instruction",
        subtask_note=None,
        max_policy_steps=rem,
        replan_steps=16,
    )
    with harness.policy_lock:
        if harness.native_ended() or not harness.accepting or harness.cancel.is_set():
            return 0
        started = time.monotonic()
        tokens_before = harness.store.read_state("runtime", "token_usage")
        wired = (dict(global_task=native, sub_task=None, atom=None)
                 if getattr(settings, "instruction_levels", "l3_l2") == "model_choice" else None)
        receipt, observer = _closed_loop(
            harness, policy, fb_settings, public, harness.config.run.task, corr,
            task_instruction=native, atom=True, wired=wired,
        )
        receipt["action_budget"] = harness.action_budget()
        harness.store.save("policy_delegation_receipt", delegation_id, receipt)
        elapsed = time.monotonic() - started
        tokens_after = harness.store.read_state("runtime", "token_usage")
        call = gate_log(settings.gate, public, receipt, tokens_before, tokens_after, elapsed, corr)
        call["monitor"] = "none"
        call["monitor_summary"] = None
        call["pareto_vla_fallback"] = True
        harness.store.event(
            "policy_delegation.finished",
            dict(delegation_id=delegation_id, receipt=receipt, **observer, elapsed_s=elapsed,
                 token_usage=tokens_after, gate_log=call),
            corr,
            source="policy_delegation",
        )
        _update_episode_summary(harness.store, settings.gate, call)
        return int(receipt.get("policy_steps_used") or 0)


def delegation_response(runtime, args, correlation):
    """Tool handler: receipt first, then the final observation (images + measured state)."""
    result = runtime.policy_delegate(dict(args), correlation)
    content = [StructuredText(result, projection="owner_record")]
    response = ToolResponse(content, data=result, kind="delegation", data_projection="owner_record")
    receipt = result["receipt"]
    observation_id = receipt.get("final_observation_id")
    # 0-step pre-execution MC rejection or Chunk-0 conflict abort moved nothing; skip resending unchanged 3 images.
    skip_unchanged_obs = (receipt.get("policy_steps_used") == 0
                          and receipt.get("stop_reason") in ("atom_low_confidence", "passive_arm_conflict"))
    try:
        if observation_id and not skip_unchanged_obs:
            bundle = runtime.store.read("observation", observation_id)
            if (getattr(runtime, "image_settings", None) or {}).get("feedback_policy") == "adaptive":
                clean_finish = (receipt.get("status") == "finished"
                                and receipt.get("stop_reason") != "monitor_takeover")
                if clean_finish:
                    obs_kwargs = dict(feedback_context="post_action",
                                      feedback_receipt=dict(status="completed", reason=receipt.get("stop_reason")))
                else:
                    obs_kwargs = dict(feedback_context="post_action", feedback_receipt=receipt,
                                      full_view_reason=receipt.get("stop_reason") or receipt.get("status"))
                response.content += runtime.observation_content(bundle, correlation, structured=True, **obs_kwargs)
            else:
                response.content += runtime.observation_content(bundle, correlation, structured=True)
    except Exception:
        return output_contract_error(response, 'robot_policy_delegate', 'action_feedback_unavailable', '/content')
    return response
