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
import json
import math
import time

from ...core.contracts import canonical, digest
from ...core.presentation.feedback_delivery import execution_unconfirmed
from ...core.tool_output import StructuredText, ToolResponse, output_contract_error
from ...cortex.context import atom_delegation_gate
from ...cortex.context.delegation_gate import (atom_l1_monitor_every_chunks, atom_l1_whole_step,
                                                   atom_l1_whole_step_narrow_own, call_budget, fixed_budget,
                                                   level_fields, motions_only, replan_steps, requires_instruction,
                                                   supervised)
from . import atom_levels, trajectory_fusion
from .gripper_events import SIDES, GripperTracker, verify_physical_close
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


def _request(args, settings, native_remaining=None):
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
    max_next = atom_levels.MAX_NEXT_MOTIONS_SYNERGY if synergy else atom_levels.MAX_NEXT_MOTIONS
    following = (atom_levels.normalize_next_motions(args.get("next_motions"), holds=_holds(settings), max_items=max_next)
                 if listed else [])
    synergy_fields = ("delegation_mode", "lock_passive_arm", "supervision_mode", "min_confidence")
    if not synergy and any(args.get(name) is not None for name in synergy_fields):
        raise ValueError("synergy_fields_unavailable_at_this_setting")
    motions = 1 + len(following)
    fixed = call_budget(settings, native_remaining, motions) if listed else call_budget(settings, native_remaining)
    # At a supervised gate the run fixes the budget from the remaining native budget; a supplied value is ignored.
    budget = fixed if fixed is not None else args.get("max_policy_steps",
                                                      min(settings.default_policy_steps, settings.max_policy_steps))
    bound = settings.call_budget_max_steps * motions if fixed_budget(settings.gate) else settings.max_policy_steps
    if type(budget) is not int or not 1 <= budget <= bound:
        raise ValueError(f"invalid_max_policy_steps: expected integer 1..{settings.max_policy_steps}")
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
        if synergy:
            if args.get("delegation_mode") is not None:
                if args["delegation_mode"] not in atom_delegation_gate.DELEGATION_MODES:
                    raise ValueError("invalid_delegation_mode: expected whole_step or coarse_handoff")
                request["delegation_mode"] = args["delegation_mode"]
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
            if fixed_budget(settings.gate):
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
        receipt, observer = _closed_loop(harness, policy, settings, public, task_id, correlation,
                                         task_instruction=(levels or {}).get("task_instruction"), atom=levels is not None,
                                         wired=wired, motions=motions, ends=ends, holds=holds)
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
    return dict(delegation_id=public["delegation_id"], gate=gate, turn_id=correlation.get("turn_id"),
                tool_call_id=correlation.get("tool_call_id"), instruction=public["instruction"],
                instruction_source=public["instruction_source"], max_policy_steps=public["max_policy_steps"],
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
    if delegation_mode == "coarse_handoff":
        # Coarse handoff is bounded to a single-motion step budget so control returns promptly to System 2.
        budget = min(budget, settings.call_budget_max_steps)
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
                if lock_passive:
                    motion_lock_targets = _capture_lock_targets(pending, harness)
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
            try:
                paths = [capture_path(item) for item in pending]
                threshold = settings.atom_mc_min_probability if atom else None
                eff_threshold = (call_min_confidence if (threshold is not None and call_min_confidence is not None)
                                 else threshold)
                mc = {}
                if threshold is not None:
                    if type(native_remaining) is not int or native_remaining <= 0:
                        raise ValueError("atom_mc_requires_known_remaining_native_steps")
                    mc_rem_sent = compute_mc_remaining_steps(remaining, native_remaining,
                                                             mode=mc_rem_mode, cap=mc_rem_cap)
                    mc["mc_remaining_steps"] = mc_rem_sent
                    if getattr(settings, "atom_mc_prompt", "l2_only") == "as_sent":
                        mc["mc_prompt"] = "as_sent"
                if current is not None:
                    prediction = policy.infer(paths, public["instruction"], task_instruction, task_levels=current, **mc)
                elif atom:
                    prediction = policy.infer(paths, public["instruction"], task_instruction, **mc)
                else:
                    prediction = policy.infer(paths, public["instruction"])
                if threshold is not None:
                    q = prediction.get("q_l2")
                    if type(q) not in (int, float) or not 0 <= q <= 1:
                        raise ValueError("missing_or_invalid_atom_q_l2")
            except Exception as error:
                stop = _stop_from_bridge(error)
                break
            finally:
                for item in pending:
                    discard_policy_capture(item)
                pending = []
            index = len(inferences)
            prediction_ref = harness.store.put_artifact(canonical(dict(delegation_id=delegation_id,
                inference_index=index, policy=policy_identity(settings), instruction=public["instruction"],
                prediction=prediction)).encode(), "policy_prediction", "application/json", "observer")
            p_cal = None
            if threshold is not None:
                if first_raw_q is None:
                    first_raw_q = float(q)
                last_raw_q = float(q)
                p_cal = calibrate_probability(q, temperature=cal_temp, logit_bias=cal_bias)
                prev_calibrated_p = last_calibrated_p
                last_calibrated_p = p_cal
            if mc_log is not None:
                rec = _mc_record(index, prediction, current, settings, tracker, motion_index, atom_updates,
                                 calibrated_p=p_cal, remaining_steps=mc_rem_sent,
                                 calibrated_mode=calibrated_mode)
                if eff_threshold is not None and eff_threshold != threshold:
                    rec["below_threshold"] = (p_cal if p_cal is not None else q) < eff_threshold and _mc_gated(settings, index)
                mc_log.append(rec)
            ode_cv = _extract_ode_vel_cv(prediction)
            if eff_threshold is not None and p_cal < eff_threshold and _mc_gated(settings, index):
                inferences.append(dict(index=index, sim_frame=prediction.get("sim_frame"),
                                       chunk_length=prediction.get("chunk_length"), q_l2=q,
                                       **({"calibrated_confidence": round(p_cal, 6)} if calibrated_mode else {}),
                                       **({"ode_vel_cv": round(ode_cv, 5)} if ode_cv is not None else {}),
                                       executed_rows=0))
                final_observation = harness.latest["observation_id"]
                if calibrated_mode:
                    last_rejection_diag = build_rejection_diagnostics(
                        q, p_cal, eff_threshold, temperature=cal_temp, logit_bias=cal_bias,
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
            if event is not None and (motion_index + 1 >= len(motions) or delegation_mode == "coarse_handoff"):
                arms = ", ".join(f"{item['arm']} gripper {item['gripper']} at policy step {item['policy_step']}"
                                 for item in event["events"])
                stop = (MOTIONS_DONE, f"{arms} in the last motion ({motion_index + 1} of {len(motions)})")
                if not (post_close_steps and any(item.get("gripper") == "closed" for item in event["events"])):
                    if (supervisor is not None and getattr(settings, "monitor_goal_aware", False)
                            and any(item.get("gripper") == "opened" for item in event["events"])
                            and delegation_mode != "coarse_handoff"):
                        chunks_since_check = 0
                        fired = _supervise(harness, supervisor, settings, public, steps, head_history, monitor, correlation,
                                           instruction=(atom_levels.supervisor_instruction(
                                               current, "supervisor" if advance else "fixed") if current is not None else None),
                                           motions=atom_levels.atom_line(current["atom"]) if advance else None)
                        monitor.pop("next_motion", None)
                        last_mon = monitor.get("last") or {}
                        verdict = last_mon.get("verdict")
                        if fired is not None and fired[0] == "monitor_takeover":
                            stop = fired
                        elif verdict == "takeover":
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
                if lock_passive:
                    motion_lock_targets = _capture_lock_targets(pending, harness)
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
                fired = _supervise(harness, supervisor, settings, public, steps, head_history, monitor, correlation,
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
                    if lock_passive:
                        motion_lock_targets = _capture_lock_targets(pending, harness)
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
        if (last_predicted is not None and stop is not None
                and trajectory_fusion.brake_applies(fusion_mode, stop[0])):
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
                   inference_calls=len(inferences), chunk_action_ids=chunk_ids, instruction=public["instruction"],
                   instruction_source=public["instruction_source"], subtask_note=public["subtask_note"],
                   final_observation_id=final_observation, ik_failed_steps=ik, last_policy_action=_last_action(last_row))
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


def delegation_response(runtime, args, correlation):
    """Tool handler: receipt first, then the final observation (images + measured state)."""
    result = runtime.policy_delegate(dict(args), correlation)
    content = [StructuredText(result, projection="owner_record")]
    response = ToolResponse(content, data=result, kind="delegation", data_projection="owner_record")
    receipt = result["receipt"]
    observation_id = receipt.get("final_observation_id")
    # 0-step pre-execution MC rejection moved nothing; skip resending the unchanged observation & 3 images.
    skip_unchanged_obs = (receipt.get("policy_steps_used") == 0
                          and receipt.get("stop_reason") == "atom_low_confidence")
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
