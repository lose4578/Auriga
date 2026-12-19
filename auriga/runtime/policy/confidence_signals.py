"""Universal confidence calibration, dynamic horizon control, and online kinematic health signals.

Task-agnostic physics, kinematics, and probability calibration for closed-loop VLA delegation
(runtime/policy/delegation.py). Contains zero task-specific logic or hardcoded object names.
"""
import math

_PROB_EPS = 1e-6
# Matches gripper_events.CLOSED_AT_MOST: ARX close commands span [0.0, 0.80].
_CLOSE_CMD_MAX = 0.80
# Calibrated S3b active-arm logistic hazard score coefficients (validated LOTO + 5F-TGCV + OOD).
_HAZARD_WAKE_THRESHOLD = 0.22


def _sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p):
    clipped = min(1.0 - _PROB_EPS, max(_PROB_EPS, float(p)))
    return math.log(clipped / (1.0 - clipped))


def calibrate_probability(q_raw, *, temperature=1.0, logit_bias=0.0):
    """Post-hoc Platt / temperature scaling on a raw probability in [0, 1].

    Returns ``sigmoid((logit(q_raw) + logit_bias) / temperature)``.
    With default ``temperature=1.0, logit_bias=0.0``, returns ``float(q_raw)`` unchanged.
    """
    q = float(q_raw)
    if temperature == 1.0 and logit_bias == 0.0:
        return q
    scaled = (_logit(q) + float(logit_bias)) / float(temperature)
    return _sigmoid(scaled)


def compute_mc_remaining_steps(call_remaining, native_remaining, *, mode="native", cap=500):
    """Compute the ``remaining_steps`` conditioning value passed to MCJudge.

    * ``native`` (default): returns ``native_remaining`` (legacy episode budget behavior).
    * ``call_budget_capped``: returns ``min(call_remaining, native_remaining, cap)`` (>= 1),
      preventing out-of-distribution conditioning when episode budgets are 1100-2000 steps.
    """
    if mode == "call_budget_capped":
        return max(1, min(int(call_remaining), int(native_remaining), int(cap)))
    return int(native_remaining)


def select_replan_steps(base_replan, remaining, *, dynamic_min_steps=None, calibrated_p=None,
                        soft_warn_p=None, last_chunk_ik_failed=0, max_consecutive_ik=0,
                        last_chunk_vel_flip=False):
    """Confidence-, IK-, and reversal-modulated chunk execution horizon (M3).

    Returns ``min(base_replan, remaining)`` when ``dynamic_min_steps`` is None or healthy.
    Shrinks execution horizon down to ``dynamic_min_steps`` (e.g. 14 < 16 ik_failure_stop_steps)
    whenever active IK failures >= 2, calibrated confidence falls below ``soft_warn_p`` (e.g. 0.45),
    or an inter-chunk velocity reversal occurred.
    """
    horizon = min(int(base_replan), int(remaining))
    if dynamic_min_steps is None or dynamic_min_steps >= base_replan:
        return max(1, horizon)
    stressed = (
        int(max_consecutive_ik) >= 2
        or int(last_chunk_ik_failed) >= 2
        or bool(last_chunk_vel_flip)
        or (calibrated_p is not None and soft_warn_p is not None and float(calibrated_p) < float(soft_warn_p))
    )
    if stressed:
        return max(1, min(int(dynamic_min_steps), int(remaining)))
    return max(1, horizon)


def _euclid3(a, b):
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _vec_sub3(a, b):
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def _vec_norm3(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cos_sim3(u, v):
    nu, nv = _vec_norm3(u), _vec_norm3(v)
    if nu < 1e-5 or nv < 1e-5:
        return None
    return (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (nu * nv)


def _jaw_aperture_normalized(robot_state, side):
    """Extract normalized jaw opening in [0, 1] if present in robot_state, else None."""
    if not isinstance(robot_state, dict):
        return None
    arm = (robot_state.get("arms") or {}).get(side)
    if not isinstance(arm, dict):
        return None
    gripper = arm.get("gripper")
    if not isinstance(gripper, dict):
        return None
    norm = gripper.get("opening_normalized")
    if isinstance(norm, (int, float)) and not isinstance(norm, bool) and math.isfinite(norm):
        return float(norm)
    opening_m = gripper.get("opening_m")
    if isinstance(opening_m, (int, float)) and not isinstance(opening_m, bool) and math.isfinite(opening_m):
        return min(1.0, max(0.0, float(opening_m) / 0.088807166))
    pos = gripper.get("position_m")
    if isinstance(pos, list) and pos and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos):
        # ARX-X5 max single-finger travel is ~0.044 m (total aperture 0.088 m).
        return min(1.0, max(0.0, (sum(float(v) for v in pos) / len(pos)) / 0.044))
    return None


def _measured_ee_position(robot_state, side):
    if not isinstance(robot_state, dict):
        return None
    arm = (robot_state.get("arms") or {}).get(side)
    if not isinstance(arm, dict):
        return None
    ee = arm.get("ee_pose")
    if not isinstance(ee, dict):
        return None
    pos = ee.get("position_m")
    if isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos):
        return [float(v) for v in pos]
    return None


def extract_handoff_state(robot_state):
    """Extract measured per-arm TCP pose (m) and gripper aperture (m) for System 2 handoff."""
    if not isinstance(robot_state, dict):
        return None
    arms = robot_state.get("arms")
    if not isinstance(arms, dict):
        return None
    out = {}
    for side in ("left", "right"):
        arm = arms.get(side)
        if not isinstance(arm, dict):
            continue
        entry = {}
        ee_pos = _measured_ee_position(robot_state, side)
        if ee_pos is not None:
            entry["tcp_pose_m"] = [round(v, 5) for v in ee_pos]
        ap_norm = _jaw_aperture_normalized(robot_state, side)
        if ap_norm is not None:
            entry["measured_aperture_m"] = round(ap_norm * 0.088, 5)
            entry["opening_normalized"] = round(ap_norm, 4)
        if entry:
            out[side] = entry
    return out or None


def assess_chunk_health(rows, active_arms, *, chunk_ik=None, robot_state_before=None,
                        robot_state_after=None, prev_q=None, curr_q=None,
                        q_raw=None, q_start_raw=None, prev_end_vel=None, ode_vel_cv=None,
                        mc_logit_mean=0.9817, mc_logit_std=2.1920,
                        mc_drop_mean=0.0984, mc_drop_std=0.1993):
    """Compute universal zero-cost kinematic health metrics, hazard flags, and S3b hazard probability.

    Monitors:
    * ``inter_chunk_vel_reversal``: cosine similarity < -0.2 between previous chunk's final 3D EE
      velocity and current chunk's initial 3D EE velocity.
    * ``low_straightness``: net_disp / (path_len + 1e-6) < 0.35 when path_len > 0.04 m.
    * ``ee_tracking_residual``: commanded vs measured final active-arm EE position error > 0.014 m.
    * ``ee_stall_3cm``: active-arm displacement < 0.030 m (over >=16 steps; < 0.015 m over 8..15 steps)
      without a gripper transition.
    * ``ik_stress``: active-arm IK failed >= 4 steps or >= 4 consecutive steps in the chunk.
    * ``aperture_slip``: jaw measured opening dropped from holding (>=0.08) to empty (<=0.025)
      while commanded jaw stayed closed (<= 0.80).
    * ``empty_close``: soft hazard when commanded jaw closed (<= 0.80) but measured aperture <= 0.025
      (~2.2 mm); wakes VLM monitor without hard-aborting (safe for thin cloth).
    * ``confidence_drop``: calibrated confidence dropped by >= 0.25 in a single chunk.
    * ``p_hazard``: calibrated 7-feature S3b logistic hazard probability in [0, 1].
    """
    sides = tuple(s for s in active_arms if s in ("left", "right")) or ("left", "right")
    hazards = []
    net_disps = {}
    straightnesses = {}
    end_velocities = {}
    vel_flip = False
    gripper_span = 0.0

    if rows:
        for side in sides:
            pose_key = f"{side}_ee_pose"
            grip_key = f"{side}_ee_joint_state"
            if pose_key not in rows[0] or pose_key not in rows[-1]:
                continue
            net = _euclid3(rows[0][pose_key], rows[-1][pose_key])
            path_len = 0.0
            for idx in range(1, len(rows)):
                path_len += _euclid3(rows[idx - 1][pose_key], rows[idx][pose_key])
            net_disps[side] = round(net, 5)
            straight = net / (path_len + 1e-6) if path_len > 1e-5 else 1.0
            straightnesses[side] = round(straight, 4)
            if path_len > 0.04 and straight < 0.35:
                if "low_straightness" not in hazards:
                    hazards.append("low_straightness")
            if len(rows) >= 2:
                k = min(4, len(rows) - 1)
                start_v = _vec_sub3(rows[k][pose_key], rows[0][pose_key])
                end_v = _vec_sub3(rows[-1][pose_key], rows[-1 - k][pose_key])
                end_velocities[side] = end_v
                if isinstance(prev_end_vel, dict) and side in prev_end_vel:
                    sim = _cos_sim3(prev_end_vel[side], start_v)
                    if sim is not None and sim < -0.2:
                        vel_flip = True
            if grip_key in rows[0]:
                g_vals = [float(r[grip_key][0]) for r in rows if grip_key in r]
                if g_vals:
                    gripper_span = max(gripper_span, max(g_vals) - min(g_vals))

    if vel_flip:
        hazards.append("inter_chunk_vel_reversal")

    max_net_disp = max(net_disps.values()) if net_disps else None
    stall_thresh = 0.030 if len(rows) >= 16 else 0.015
    stalled_3cm = False
    if len(rows) >= 8 and max_net_disp is not None and max_net_disp < stall_thresh and gripper_span < 0.15:
        stalled_3cm = True
        hazards.append("ee_stall_3cm")

    meas_err_m = None
    if rows and robot_state_after is not None:
        errs = []
        for side in sides:
            pose_key = f"{side}_ee_pose"
            meas_pos = _measured_ee_position(robot_state_after, side)
            if pose_key in rows[-1] and meas_pos is not None:
                errs.append(_euclid3(rows[-1][pose_key], meas_pos))
        if errs:
            meas_err_m = round(max(errs), 5)
            if meas_err_m > 0.014:
                hazards.append("ee_tracking_residual")

    ik_failed_active = 0
    max_consec_active = 0
    if isinstance(chunk_ik, dict):
        for side in sides:
            entry = chunk_ik.get(side)
            if isinstance(entry, dict):
                f_steps = int(entry.get("failed_steps") or 0)
                c_steps = int(entry.get("max_consecutive_failed_steps") or 0)
                ik_failed_active += f_steps
                max_consec_active = max(max_consec_active, c_steps)
    if ik_failed_active >= 4 or max_consec_active >= 4:
        hazards.append("ik_stress")

    aperture_slip = False
    empty_close = False
    if rows and robot_state_after is not None:
        for side in sides:
            grip_key = f"{side}_ee_joint_state"
            if grip_key not in rows[-1]:
                continue
            cmd_end = float(rows[-1][grip_key][0])
            after_ap = _jaw_aperture_normalized(robot_state_after, side)
            before_ap = _jaw_aperture_normalized(robot_state_before, side) if robot_state_before is not None else None
            if cmd_end <= _CLOSE_CMD_MAX and after_ap is not None:
                if before_ap is not None and before_ap >= 0.08 and after_ap <= 0.025 and (before_ap - after_ap) >= 0.055:
                    aperture_slip = True
                elif after_ap <= 0.025 and gripper_span >= 0.10:
                    empty_close = True
    if aperture_slip:
        hazards.append("aperture_slip")
    elif empty_close:
        hazards.append("empty_close")

    delta_q = None
    if curr_q is not None and prev_q is not None:
        delta_q = round(float(curr_q) - float(prev_q), 5)
        if delta_q <= -0.25:
            hazards.append("confidence_drop")

    # S3b compact 7-feature active-arm hazard probability (falls back to neutral MC means if unscored -> S2b physics).
    # Clip q_drop_start at 0.0 (matching S3b training definition max(0, q_start - q)): rising confidence never inflates hazard.
    l_mean = float(mc_logit_mean)
    l_std = max(0.05, float(mc_logit_std))
    d_mean = float(mc_drop_mean)
    d_std = max(0.01, float(mc_drop_std))
    logit_q_val = _logit(q_raw) if q_raw is not None else l_mean
    q_drop_start = (max(0.0, float(q_start_raw) - float(q_raw))
                    if (q_start_raw is not None and q_raw is not None) else d_mean)
    min_straight = min(straightnesses.values()) if straightnesses else 0.6297
    jaw_anom = 1.0 if (aperture_slip or empty_close) else 0.0
    err_val = meas_err_m if meas_err_m is not None else 0.0091
    z_hazard = (
        -1.9835
        - 0.4163 * ((logit_q_val - l_mean) / l_std)
        - 0.1242 * ((q_drop_start - d_mean) / d_std)
        + 0.1660 * (((1.0 - min_straight) - 0.3703) / 0.2569)
        + 0.2682 * (((1.0 if vel_flip else 0.0) - 0.1613) / 0.3678)
        + 0.2717 * (((1.0 if stalled_3cm else 0.0) - 0.1035) / 0.3046)
        + 0.0772 * ((jaw_anom - 0.0605) / 0.2384)
        + 0.2928 * ((err_val - 0.0091) / 0.0052)
    )
    p_hazard = round(_sigmoid(z_hazard), 4)

    return dict(
        active_ee_disp_m=net_disps,
        straightness=straightnesses,
        ee_tracking_residual_m=meas_err_m,
        inter_chunk_vel_reversal=vel_flip,
        end_velocities=end_velocities,
        ik_failed_active=ik_failed_active,
        max_consecutive_ik_active=max_consec_active,
        aperture_slip_detected=aperture_slip,
        empty_close_detected=empty_close,
        delta_q=delta_q,
        ode_vel_cv=(round(float(ode_vel_cv), 5)
                    if not isinstance(ode_vel_cv, bool) and isinstance(ode_vel_cv, (int, float))
                    and math.isfinite(ode_vel_cv) else None),
        p_hazard=p_hazard,
        hazard_flags=hazards,
        healthy=not hazards and p_hazard < _HAZARD_WAKE_THRESHOLD,
    )


def should_run_adaptive_monitor(*, chunks_since_check, every, steps, min_takeover_steps, budget,
                                chunk_health=None, stalled_chunks=0, max_skip_chunks=4,
                                calibrated_p=None, soft_warn_p=None, supervision_mode="adaptive"):
    """Decide whether to invoke the VLM supervisor after the latest executed chunk.

    * Never runs when ``steps >= budget`` (the call is ending anyway).
    * Urgent physical anomalies (``ik_stress``, ``aperture_slip``) wake VLM immediately.
    * Non-urgent hazards (``p_hazard >= 0.22``, ``inter_chunk_vel_reversal``, ``low_straightness``,
      ``ee_tracking_residual``, ``empty_close``, ``confidence_drop``, or ``stalled_chunks >= 2``)
      wake VLM once ``steps >= min_takeover_steps``.
    * Under ``every_chunk``: checks every ``every`` chunks once ``steps >= min_takeover_steps``.
    * Under ``terminal_only``: skips mid-flight checks unless urgent hazard or sustained stall.
    * Under ``adaptive``: skips redundant mid-flight VLM calls during healthy high-confidence progress
      up to ``max(every, max_skip_chunks)`` chunks (e.g. 96 steps at replan=24, max_skip=4).
    """
    if steps >= budget:
        return False, "budget_reached"
    health = chunk_health or {}
    hazards = list(health.get("hazard_flags") or ())
    urgent = [h for h in hazards if h in ("ik_stress", "aperture_slip")]
    if urgent:
        return True, "urgent_hazard:" + ",".join(urgent)
    if min_takeover_steps > 0 and steps < min_takeover_steps:
        return False, "below_min_takeover_steps"
    p_hazard = health.get("p_hazard")
    non_urgent = [h for h in hazards if h in (
        "inter_chunk_vel_reversal", "low_straightness", "ee_tracking_residual",
        "empty_close", "confidence_drop")]
    if non_urgent or stalled_chunks >= 2 or (isinstance(p_hazard, (int, float)) and p_hazard >= _HAZARD_WAKE_THRESHOLD):
        parts = list(non_urgent)
        if stalled_chunks >= 2:
            parts.append("sustained_stall")
        if isinstance(p_hazard, (int, float)) and p_hazard >= _HAZARD_WAKE_THRESHOLD:
            parts.append(f"p_hazard={p_hazard:.2f}")
        return True, "kinematic_hazard:" + ",".join(parts)
    if supervision_mode == "terminal_only":
        return False, "terminal_only_deferred"
    if supervision_mode == "every_chunk":
        if chunks_since_check >= every:
            return True, "scheduled_cadence"
        return False, "awaiting_cadence"
    marginal_conf = (calibrated_p is not None and soft_warn_p is not None
                     and float(calibrated_p) < float(soft_warn_p))
    if marginal_conf and chunks_since_check >= every:
        return True, "marginal_confidence"
    heartbeat = max(int(every), int(max_skip_chunks))
    if chunks_since_check >= heartbeat:
        return True, "adaptive_heartbeat"
    return False, "healthy_fast_path_skip"


def build_rejection_diagnostics(q_raw, calibrated_p, threshold, *, temperature=1.0, logit_bias=0.0,
                                remaining_steps=None, remaining_steps_mode="native"):
    """Transparent diagnostics explaining a pre-execution or mid-call low-confidence stop."""
    risks = ["calibrated_confidence_below_threshold"]
    if q_raw < 0.25:
        risks.append("very_low_raw_mc_score")
    return dict(
        q_l2_raw=round(float(q_raw), 6),
        calibrated_confidence=round(float(calibrated_p), 6),
        threshold=round(float(threshold), 6),
        calibration=dict(temperature=round(float(temperature), 4), logit_bias=round(float(logit_bias), 4)),
        remaining_steps_conditioned=remaining_steps,
        remaining_steps_mode=remaining_steps_mode,
        risk_factors=risks,
        expected_cost_note=(
            "Calibrated completion probability is below the economic break-even threshold "
            "(~0.25: failed delegations incur takeover + recovery overhead)."
        ),
        suggested_preconditioning=(
            "Zero policy steps were spent if chunk_action_ids is empty. Inspect the current RGB/geometry: "
            "either precondition the arm/object pose with robot_action and re-delegate, override min_confidence, "
            "or complete this step directly with robot_action."
        ),
    )
