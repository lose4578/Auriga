"""Shadow Atom inference at the actor's grasps and releases (wall_oss.shadow_grasp): data for a stage-2 refiner.

When the actor submits a BatchAction with a gripper stage that closes an open gripper (or opens a closed one), the
Atom policy is asked, before the action runs, what it would do from the same state with a templated atom text
("Grasp the object on the table." / "Place the object."). Nothing it predicts is executed. Each call uses a separate
policy client process (harness.shadow_policy) and a fresh Atom session, so the delegation's own policy session and
memory are untouched.

Recorded per (action, arm, event): an observer artifact ``shadow_prediction`` with every seed's full prediction and
the server's memory fields, the full policy-input capture (copied to private/shadow_captures/ and kept, so inference
can be redone offline with other texts or checkpoints), and an event ``fusion.shadow_grasp``. Failures are recorded
and never block the action. The actor sees nothing of it.
"""
import json
import shutil

from ...core.contracts import canonical, digest
from . import atom_levels
from .policy_capture import capture_path, discard_policy_capture

CLOSE_AT_MOST, OPEN_AT_LEAST = 0.1, 0.9
TEMPLATES = {"close": "Grasp the object on the table.", "open": "Place the object."}


def gripper_events(action, robot_state):
    """[(arm, 'close' | 'open', stage_id)] for gripper stages of ``action`` that change the arm's current gripper
    (close: goal <= 0.1 from a command >= 0.9; open: goal >= 0.9 from a command <= 0.1). The first such stage per arm."""
    if not isinstance(action, dict) or action.get("type") != "BatchAction":
        return []
    current = {}
    for side in ("left", "right"):
        try:
            current[side] = float(robot_state["arms"][side]["gripper"]["command_normalized"])
        except (KeyError, TypeError, ValueError):
            current[side] = None
    found, seen = [], set()
    for stage in action.get("stages") or []:
        if stage.get("kind") != "gripper":
            continue
        for event in (stage.get("action") or {}).get("gripper_events") or []:
            side, goal = event.get("arm"), event.get("goal_normalized")
            if side not in current or side in seen or not isinstance(goal, (int, float)) or current[side] is None:
                continue
            kind = ("close" if goal <= CLOSE_AT_MOST and current[side] >= OPEN_AT_LEAST else
                    "open" if goal >= OPEN_AT_LEAST and current[side] <= CLOSE_AT_MOST else None)
            if kind is not None:
                found.append((side, kind, stage.get("id")))
                seen.add(side)
    return found


def _levels(native, side, kind):
    text = TEMPLATES[kind]
    return atom_levels.wire(native, {"sub_task": text, f"{side}_arm_motion": text,
                                     f"{'right' if side == 'left' else 'left'}_arm_motion": "Keep still"})


def run(harness, action, correlation, robot_state):
    """Shadow inference for every gripper event of ``action``; returns the event payloads (also stored)."""
    policy = getattr(harness, "shadow_policy", None)
    settings = harness.config.wall_oss
    events = gripper_events(action, robot_state)
    if policy is None or not events:
        return []
    native = harness.latest.get("task_instruction") if harness.latest else None
    native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
    root = harness.store.root
    out_dir = root / "private" / "shadow_captures"
    payloads = []
    for side, kind, stage_id in events:
        key = f"{action['action_id']}-{side}-{kind}"
        payload = dict(action_id=action["action_id"], arm=side, event_type=kind, stage_id=stage_id,
                       sim_step=(harness.latest or {}).get("sim_step"),
                       native_step=(robot_state or {}).get("native_step"), state=robot_state)
        captures = []
        try:
            if not native:
                raise ValueError("native_task_instruction_unavailable")
            wired = _levels(native, side, kind)
            instruction = atom_levels.render(wired)
            obs_capture = harness.policy_observation()
            ring = getattr(harness, "ik_head_ring", None)
            if ring is not None and len(ring) > 0 and (policy.metadata or {}).get("recent_mode") == "explicit":
                ring_capture = ring.write_history_capture(capture_path(obs_capture).parent,
                                                          before_sim_step=obs_capture.get("final_sim_step"),
                                                          exclude_steps=obs_capture.get("sim_steps") or (),
                                                          step_ticks=obs_capture.get("step_ticks"))
                if ring_capture is not None:
                    captures.append(ring_capture)
            captures.append(obs_capture)
            kept = []
            out_dir.mkdir(parents=True, exist_ok=True)
            for index, item in enumerate(captures):
                target = out_dir / f"{key}-{index}.npz"
                shutil.copyfile(capture_path(item), target)
                kept.append(str(target.relative_to(root)))
            predictions = []
            for seed in range(max(1, int(getattr(settings, "shadow_grasp_seeds", 2)))):
                policy.reset(task_id=harness.config.run.task, context_key="s" + digest(f"{key}-{seed}")[:24])
                prediction = policy.infer([capture_path(item) for item in captures], instruction, native,
                                          task_levels=wired)
                predictions.append(prediction)
            payload.update(task_levels=wired, instruction=instruction, captures=kept,
                           predictions=[p.get("actions") for p in predictions],
                           prediction_meta=[{k: p.get(k) for k in ("recent_frame_ids", "long_term_frames", "atom_index",
                                                                   "inference_seconds", "chunk_length", "sim_frame",
                                                                   "step_ticks")} for p in predictions],
                           server=(policy.metadata or {}))
        except Exception as error:  # recorded; the actor's action runs regardless
            payload["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        finally:
            for item in captures:
                discard_policy_capture(item)
        ref = harness.store.put_artifact(canonical(payload).encode(), "shadow_prediction", "application/json", "observer")
        summary = {k: v for k, v in payload.items() if k not in ("predictions", "state", "server", "prediction_meta")}
        harness.store.event("fusion.shadow_grasp", dict(summary, prediction_ref=ref,
                                                        seeds=len(payload.get("predictions") or [])),
                            correlation, source="policy_delegation")
        payloads.append(payload)
    return payloads
