"""Clean native-terminal finalizer for System 2 <-> Action Model Pareto tiers.

When a bounded Pareto tier (``balanced``, ``vla_primary``, ``oneturn_vla``) hits its
actor LLM-call cap before ``native_episode.ended == True`` (or when ``pure_vla``
exits cleanly with native steps remaining), this module advances physics through
``Harness.execute`` (the single physical entry point) until ``native_episode.ended``
becomes ``True`` and closes model admission so official RoboDojo scoring preserves
the true native ``normalized_score`` and ``task_success`` with zero ``task_limit``
penalties and zero additional LLM calls.
"""
from __future__ import annotations

import json
import math

from ..core.action_validation import MAX_HOLD_NATIVE_STEPS
from ..core.contracts import new_id
from ..core.presentation.feedback_delivery import execution_unconfirmed
from ..robot.model.arx_contract import EE_CHUNK_MAX_ROWS, EE_CHUNK_POSE_CONVENTION, FRAME_ID
from ..robot.motion.arx_actions import compile_action
from .policy.delegation import _is_passive_arm_holding
from .policy.gripper_events import SIDES

RETURN_HOME_MIN_DIST_M = 0.05
RETURN_HOME_STEPS = 25
MAX_FINALIZE_HOLD_CHUNKS = 200


def _read_robot_state(store, observation):
    ref = (observation or {}).get("robot_state_ref")
    if not ref:
        return None
    try:
        _, raw = store.resolve_artifact(ref, allowed_scopes=("actor", "internal", "observer"))
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def extract_arm_ee_poses(store, observation):
    """Extract per-arm native EE pose (``xyz_qwxyz``) and gripper command from an observation."""
    state = _read_robot_state(store, observation)
    if not isinstance(state, dict):
        return {}
    arms = state.get("arms") or {}
    poses = {}
    for side in SIDES:
        arm = arms.get(side) or {}
        ee = arm.get("ee_pose") or {}
        pos = ee.get("position_m")
        qxyzw = ee.get("quaternion_xyzw")
        if (not isinstance(pos, list) or len(pos) != 3
                or not isinstance(qxyzw, list) or len(qxyzw) != 4):
            continue
        vec = [float(pos[0]), float(pos[1]), float(pos[2]),
               float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])]
        if not all(math.isfinite(x) for x in vec):
            continue
        qnorm = math.sqrt(sum(x * x for x in vec[3:]))
        if qnorm <= 1e-6:
            continue
        vec[3:] = [x / qnorm for x in vec[3:]]
        grip = arm.get("gripper") or {}
        g_val = None
        for key in ("goal_normalized", "command_normalized", "opening_normalized"):
            cand = grip.get(key)
            if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(cand):
                g_val = float(cand)
                break
        if g_val is None:
            g_pos = grip.get("position_m")
            if isinstance(g_pos, list) and g_pos:
                g_val = sum(float(v) for v in g_pos) / len(g_pos) / 0.044
        if g_val is None:
            g_val = 1.0
        poses[side] = dict(ee_pose=vec, ee_joint_state=[min(1.0, max(0.0, float(g_val)))])
    return poses


def _euclid3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def build_return_home_rows(current_poses, target_poses, steps=RETURN_HOME_STEPS):
    """Build smooth ``steps``-row EEChunk interpolation from ``current_poses`` to ``target_poses``.

    Caller MUST verify both grippers are empty/open before invoking; grippers are kept open (>= 0.95).
    """
    n = max(1, min(int(steps), EE_CHUNK_MAX_ROWS))
    aligned = {}
    for side in SIDES:
        p0 = current_poses[side]["ee_pose"][:3]
        q0 = list(current_poses[side]["ee_pose"][3:])
        p1 = target_poses[side]["ee_pose"][:3]
        q1 = list(target_poses[side]["ee_pose"][3:])
        if sum(a * b for a, b in zip(q0, q1)) < 0.0:
            q1 = [-x for x in q1]
        g_open = min(1.0, max(0.95, float(current_poses[side]["ee_joint_state"][0])))
        aligned[side] = (p0, q0, p1, q1, g_open)
    rows = []
    for k in range(n):
        t = (k + 1) / float(n)
        row = {}
        for side in SIDES:
            p0, q0, p1, q1, g_open = aligned[side]
            pos = [p0[i] + (p1[i] - p0[i]) * t for i in range(3)]
            quat = [q0[i] + (q1[i] - q0[i]) * t for i in range(4)]
            qnorm = math.sqrt(sum(x * x for x in quat))
            quat = [x / qnorm for x in quat] if qnorm > 1e-6 else list(q1)
            row[f"{side}_ee_pose"] = pos + quat
            row[f"{side}_ee_joint_state"] = [g_open]
        rows.append(row)
    return rows


def build_stationary_ee_rows(current_poses, steps):
    """Build ``steps`` stationary rows holding both arms' exact measured EE poses and grippers."""
    n = max(1, min(int(steps), EE_CHUNK_MAX_ROWS))
    template = {}
    for side in SIDES:
        template[f"{side}_ee_pose"] = list(current_poses[side]["ee_pose"])
        template[f"{side}_ee_joint_state"] = list(current_poses[side]["ee_joint_state"])
    return [dict(template) for _ in range(n)]


def finalize_to_native_terminal(harness, *, reason="atom_pareto_call_cap", correlation=None):
    """Advance physics cleanly via ``Harness.execute`` until ``native_episode.ended == True``."""
    settings = getattr(harness.config, "wall_oss", None)
    tier = getattr(settings, "atom_pareto_tier", None)
    max_calls = getattr(settings, "atom_max_actor_calls", None)
    return_home_attempted = False
    return_home_skipped_holding = False
    return_home_steps = 0
    vla_fallback_attempted = False
    vla_fallback_steps = 0
    hold_chunks = 0
    hold_steps_executed = 0

    with harness._finalize_lock:
        if getattr(harness, "model_proxy", None) is not None and harness.model_admission_closure is None:
            harness._close_model_admission("atom_pareto_call_cap_finalized")
        if (not harness.native_ended() and harness.accepting
                and not harness.cancel.is_set() and harness.latest is not None):
            # Step 0 (optional zero-LLM Pure-VLA L3 fallback on call-cap): continue manipulation via native Global Task
            # before settling any residual tail steps.
            if (getattr(settings, "atom_finalize_vla_fallback", False)
                    and reason == "atom_pareto_call_cap"
                    and not getattr(harness, "_pareto_vla_fallback_attempted", False)):
                harness._pareto_vla_fallback_attempted = True
                vla_fallback_attempted = True
                try:
                    from .policy.delegation import run_zero_llm_l3_fallback
                    vla_fallback_steps = int(run_zero_llm_l3_fallback(harness, correlation=correlation) or 0)
                except Exception as exc:
                    vla_fallback_steps = 0
                    harness.store.event("pareto.vla_fallback_error", dict(error=f"{type(exc).__name__}: {exc}"[:300]),
                                        correlation or {}, world_kind="internal", source="pareto_finalizer")
            # Step 1 (oneturn_vla only): optional smooth return-home strictly when BOTH arms are empty/open.
            initial_poses = getattr(harness, "_initial_arm_poses", None)
            if (tier == "oneturn_vla" and harness.native_action_count > 0
                    and isinstance(initial_poses, dict) and set(initial_poses) == set(SIDES)):
                robot_state = _read_robot_state(harness.store, harness.latest)
                left_holding, _ = _is_passive_arm_holding(robot_state, None, "left")
                right_holding, _ = _is_passive_arm_holding(robot_state, None, "right")
                if left_holding or right_holding:
                    return_home_skipped_holding = True
                else:
                    current_poses = extract_arm_ee_poses(harness.store, harness.latest)
                    if set(current_poses) == set(SIDES):
                        max_dist = max(
                            _euclid3(current_poses[side]["ee_pose"][:3], initial_poses[side]["ee_pose"][:3])
                            for side in SIDES
                        )
                        rem = harness.action_budget().get("native_steps_remaining")
                        if max_dist >= RETURN_HOME_MIN_DIST_M and (rem is None or rem >= RETURN_HOME_STEPS):
                            n_rows = (min(RETURN_HOME_STEPS, EE_CHUNK_MAX_ROWS, rem)
                                      if isinstance(rem, int) and rem > 0 else RETURN_HOME_STEPS)
                            return_action = dict(
                                schema_version="0.1",
                                **harness.identity,
                                world_kind="observed",
                                type="EEChunkAction",
                                action_id=f"pareto-home-{new_id('h')[:10]}",
                                based_on_observation_id=harness.latest["observation_id"],
                                frame_id=FRAME_ID,
                                pose_convention=EE_CHUNK_POSE_CONVENTION,
                                actions=build_return_home_rows(current_poses, initial_poses, n_rows),
                                timeout_s=60.0,
                                policy_capture=False,
                                policy_provenance=dict(generator="atom_pareto_return_home", reason=reason),
                            )
                            return_home_attempted = True
                            try:
                                res = harness.execute(return_action, correlation)
                                rec = (res or {}).get("receipt") or {}
                                executed = rec.get("executed_native_steps")
                                if type(executed) is int and executed > 0:
                                    return_home_steps = executed
                            except Exception:
                                pass

            # Step 2: stationary hold chunks until native_episode.ended == True.
            while (hold_chunks < MAX_FINALIZE_HOLD_CHUNKS
                   and not harness.native_ended()
                   and harness.accepting
                   and not harness.cancel.is_set()
                   and harness.latest is not None):
                rem = harness.action_budget().get("native_steps_remaining")
                bounded_wait = (harness.capabilities or {}).get("bounded_wait")
                path_kinds = (harness.capabilities or {}).get("path_kinds") or ()
                if isinstance(bounded_wait, dict) and "hold" in path_kinds and harness.enable_wait:
                    cap = min(MAX_HOLD_NATIVE_STEPS, int(bounded_wait.get("max_native_steps") or MAX_HOLD_NATIVE_STEPS))
                    step_chunk = min(cap, rem) if isinstance(rem, int) and rem > 0 else cap
                    hold_action = compile_action(
                        "wait",
                        dict(
                            observation_id=harness.latest["observation_id"],
                            native_steps=max(1, step_chunk),
                            action_id=f"pareto-hold-{hold_chunks:03d}-{new_id('h')[:8]}",
                            timeout_s=60.0,
                        ),
                        harness.identity,
                        harness.capabilities,
                    )
                else:
                    current_poses = extract_arm_ee_poses(harness.store, harness.latest)
                    if set(current_poses) != set(SIDES):
                        break
                    step_chunk = min(EE_CHUNK_MAX_ROWS, rem) if isinstance(rem, int) and rem > 0 else EE_CHUNK_MAX_ROWS
                    hold_action = dict(
                        schema_version="0.1",
                        **harness.identity,
                        world_kind="observed",
                        type="EEChunkAction",
                        action_id=f"pareto-hold-{hold_chunks:03d}-{new_id('h')[:8]}",
                        based_on_observation_id=harness.latest["observation_id"],
                        frame_id=FRAME_ID,
                        pose_convention=EE_CHUNK_POSE_CONVENTION,
                        actions=build_stationary_ee_rows(current_poses, max(1, step_chunk)),
                        timeout_s=60.0,
                        policy_capture=False,
                        policy_provenance=dict(
                            generator="atom_pareto_stationary_hold",
                            reason=reason,
                            chunk_index=hold_chunks,
                        ),
                    )
                res = harness.execute(hold_action, correlation)
                rec = (res or {}).get("receipt") or {}
                executed = rec.get("executed_native_steps")
                if type(executed) is int and executed > 0:
                    hold_steps_executed += executed
                hold_chunks += 1
                if (execution_unconfirmed(rec)
                        or rec.get("status") in ("rejected", "unknown", "status_unknown")
                        or not (type(executed) is int and executed > 0)):
                    break

        if getattr(harness, "model_proxy", None) is not None and harness.model_admission_closure is None:
            harness._close_model_admission("atom_pareto_call_cap_finalized")

        summary = dict(
            reason=reason,
            pareto_tier=tier,
            completed_actor_calls=harness.completed_actor_calls(),
            max_actor_calls=max_calls,
            vla_fallback_attempted=vla_fallback_attempted,
            vla_fallback_steps=vla_fallback_steps,
            return_home_attempted=return_home_attempted,
            return_home_skipped_holding=return_home_skipped_holding,
            return_home_steps=return_home_steps,
            hold_chunks=hold_chunks,
            hold_steps_executed=hold_steps_executed,
            native_episode_ended=harness.native_ended(),
        )
        harness.store.event(
            "pareto.call_cap_finalized",
            summary,
            correlation or {},
            world_kind="internal",
            source="pareto_finalizer",
        )
        return summary
