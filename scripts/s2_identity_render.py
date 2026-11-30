"""Season II identity gate (round 2): render the model-visible start payload of Season II tasks with any
source tree, so two trees can be compared byte for byte.

For every task name and configuration it runs the real Workbench start path against an in-memory fake
native request (the W4 workbench test fixture: no simulator, model, GPU or network) and records the task
prompt, the developer instructions (the per-run temporary path scrubbed) and the tool definitions sent
to the session. The tree under test is selected only by ``PYTHONPATH``; this script never inserts its
own checkout, so the same file renders any revision:

    PYTHONPATH=<tree>/tests:<tree> python scripts/s2_identity_render.py --out <tree-label>.json
    python scripts/s2_identity_render.py --compare a.json b.json

``--compare`` exits 1 on the first difference and prints which (config, task, field) differs.

Flags-on gates (iteration 2): ``--overlay JSON`` merges a ``robocoliseum`` override object over every
configuration before rendering (the default render is unchanged without it), and ``--compare-all a.json b.json``
lists every differing (config, field) with its task count instead of stopping at the first:

    PYTHONPATH=<tree>/tests:<tree> python scripts/s2_identity_render.py --out on.json --overlay '{"step_economy": "v1"}'
    python scripts/s2_identity_render.py --compare-all off.json on.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile

ROBOTS = ("g2op", "g1op", "arxone", "agilex")
CRSEMB = ("hang_cups_on_cup_tree", "keyboard_keycap_swap", "open_short_trash_can_and_throw_garbage",
          "pour_50ml_into_graduated_cylinder", "scrape_chicken_bone_into_bin", "write_uppercase_letter_with_pen")
FINEMANIP = ("insert_building_block", "insert_coin_into_money_box", "insert_ethernet_cable",
             "insert_straw_into_milk_tea_cup", "install_bearing_shaft_seat5mm", "phone_packaging",
             "plug_charging_cable_into_phone", "put_the_cap_on_the_pen_new")
WBC = ("deliver_tissues", "clean_the_blackboard", "match_and_pick_from_conveyor", "open_the_door",
       "open_the_roller_shutter", "pick_up_trash", "put_the_plates_on_the_shelf", "transport_cartons_to_table")
DEXMANIP = ("cover_cup_lid", "pick_up_a_package", "stack_bowls", "take_the_book", "take_the_scissors", "fold_cloth",
            "cloth_hanger", "drawstring_bag", "rubik_cube_solve")
# 24 crsemb + 8 finemanip + 8 wbc + 9 dexmanip + 1 Season I control = 50 names. Only the prefix families
# select model-visible text, so names outside the G2 prefixes check that nothing is added for them.
TASKS = ([f"{robot}_crsemb_{skill}" for robot in ROBOTS for skill in CRSEMB]
         + [f"g2crsb90d_finemanip_{skill}" for skill in FINEMANIP]
         + [f"g2crsb90dwbc_wbc_{skill}" for skill in WBC]
         + [f"g2crsbwuji_dexmanip_{skill}" for skill in DEXMANIP]
         + ["g2op_manip_sorting_packages"])
# Embodiment base (s2-emb-base): the Genie 3.6 preset names of the G1 crsemb and wbc tasks (the list above spells
# them g1op_/g2crsb90dwbc_) and the tenth dexmanip task, so every Season II task name renders once.
TASKS += ([f"g1_crsemb_{skill}" for skill in CRSEMB] + [f"g2crsb90d_wbc_{skill}" for skill in WBC]
          + ["g2crsbwuji_dexmanip_wok_flip"])
# p2c: the Genie 3.6 alias of deliver_tissues (task_entry_names.json g2crsb90d_wbc_sending_food).
TASKS += ["g2crsb90d_wbc_sending_food"]
# The s2-r1 candidate arm (tests/test_robocoliseum_season2_r1_candidate.py, omnipicker) as the runner sends it,
# with the r1 run's base switches.
R1_CANDIDATE = {
    "chunk_dispatch": True, "finalize_episode_done": True, "hold_chunk_rows": 60, "keepalive_hold_s": 110,
    "evaluator_semantics_notes": True, "evaluator_notes_g2_liftup": True, "evaluator_notes_season2": True,
    "forward_segments": True, "task_mechanism_notes": True, "keepalive_notice": True,
    "keepalive_hold_gripper": "commanded", "s2_manipulation_guidance": True, "keepalive_notice_version": "v2",
    "s2_manipulation_guidance_version": "v2", "task_mechanism_notes_version": "v3",
    "evaluator_notes_season2_finemanip": True, "evaluator_notes_season2_finemanip_version": "v2",
    "program_run_libraries_note": True, "grasp_settle_rows": 60, "grasp_outcome_receipts": True,
    "grasp_outcome_version": "v2", "grasp_empty_gap_rad": 0.003, "motion_risk_report": True,
    "motion_risk_near_reference": "descent", "ik_jaw_symmetry": "report", "ik_jaw_symmetry_after_preview": True,
    "jaw_axis_report": True, "blocked_contact_receipts": True, "stage_budget": "official_step_limits",
    "stage_step_limits": "[450,750]", "w34_profile": "v4a", "wait_until_check": True, "ik_seeds": "multi",
    "ik_alternatives": True,
}
# The round-4 c2 arm as the runner sent it (texts plus the motion block), with the smoke launcher's stage budget.
R4_C2 = {
    "chunk_dispatch": True, "finalize_episode_done": True, "hold_chunk_rows": 60, "keepalive_hold_s": 110,
    "dispatch_accounting": True, "evaluator_semantics_notes": True, "evaluator_notes_season2": True,
    "forward_segments": True, "task_mechanism_notes": True, "keepalive_notice": True,
    "keepalive_hold_gripper": "commanded", "s2_manipulation_guidance": True, "keepalive_notice_version": "v2",
    "s2_manipulation_guidance_version": "v3", "task_mechanism_notes_version": "v4",
    "evaluator_notes_season2_finemanip": True, "evaluator_notes_season2_finemanip_version": "v2",
    "program_run_libraries_note": True, "grasp_settle_rows": 60, "grasp_outcome_receipts": True,
    "grasp_outcome_version": "v2", "grasp_empty_gap_rad": 0.003, "motion_risk_report": True,
    "motion_risk_near_reference": "descent", "ik_jaw_symmetry": "report", "ik_jaw_symmetry_after_preview": True,
    "jaw_axis_report": True, "blocked_contact_receipts": True, "evaluator_notes_season2_version": "v2",
    "inference_physics_note": True, "stage_clock": True, "stage_budget": "official_step_limits",
    "stage_step_limits": "[450,750]",
}
# Final configuration F as the round 7/8 runs sent it (local RC2 runs r8-hang-FH-* for the OmniPicker crsemb arm,
# r7-*-F-* for the CTEK 90d finemanip arm; deployment paths, ports and the SAM endpoint left out).
F_CRSEMB = {
    "ack_grace_s": 5, "chunk_dispatch": True, "confirm_loop_head_stop": True, "contact_geometry": "registered",
    "dispatch_accounting": True, "evaluator_notes_g2_liftup": True, "evaluator_notes_season2": True,
    "evaluator_notes_season2_finemanip": True, "evaluator_notes_season2_finemanip_version": "v2",
    "evaluator_notes_season2_version": "v3", "evaluator_semantics_notes": True, "finalize_episode_done": True,
    "forward_segments": True, "hang_grasp_hint": True, "hang_thread_protocol": True, "ik_alternatives": True,
    "ik_seeds": "multi", "inference_physics_note": True, "keepalive_hold_gripper": "commanded",
    "keepalive_hold_s": 110.0, "keepalive_notice": True, "keepalive_notice_version": "v2",
    "program_run_libraries_note": True, "s2_manipulation_guidance": True, "s2_manipulation_guidance_version": "v3",
    "stage_budget": "official_step_limits", "stage_clock": True, "stage_step_limits": "[450,750]",
    "task_mechanism_notes": True, "task_mechanism_notes_version": "v5", "w34_profile": "v4a", "wait_until_check": True,
}
F_FINEMANIP = {
    "ack_grace_s": 5, "blocked_contact_receipts": True, "chunk_dispatch": True, "confirm_loop_head_stop": True,
    "dispatch_accounting": True, "embodiment_profile": "g2_crsb_90d", "evaluator_notes_g2_liftup": True,
    "evaluator_notes_season2": True, "evaluator_notes_season2_finemanip": True,
    "evaluator_notes_season2_finemanip_version": "v2", "evaluator_notes_season2_version": "v3",
    "evaluator_semantics_notes": True, "finalize_episode_done": True, "forward_segments": True,
    "grasp_empty_gap_rad": 0.003, "grasp_outcome_receipts": True, "grasp_outcome_version": "v2",
    "grasp_settle_rows": 60, "gripper_center_offset_m": 0.185, "hang_grasp_hint": True, "ik_alternatives": True,
    "ik_jaw_symmetry": "report", "ik_jaw_symmetry_after_preview": True, "ik_seeds": "multi",
    "inference_physics_note": True, "jaw_axis_report": True, "keepalive_hold_gripper": "commanded",
    "keepalive_hold_s": 110.0, "keepalive_notice": True, "keepalive_notice_version": "v2",
    "motion_risk_near_reference": "descent", "motion_risk_report": True, "native_robot_config": "G2_crsB_90d.json",
    "pinch_point": True, "program_run_libraries_note": True, "s2_manipulation_guidance": True,
    "s2_manipulation_guidance_version": "v3", "stage_budget": "official_step_limits", "stage_clock": True,
    "stage_step_limits": "[450,600,600]", "task_mechanism_notes": True, "task_mechanism_notes_version": "v5",
    "w34_profile": "v4a", "wait_until_check": True,
}
# p2a review (2026-11-19): the robot-module note paths. F_CRSEMB with s2_robot_notes_scope='all' maps the g1/arxone/
# agilex crsemb names to the g2op notes; the Wuji profile renders the dexmanip evaluator/mechanism notes
# (embodiments/wuji.py), which no other configuration reaches.
S2_ALL_SCOPE = dict(F_CRSEMB, s2_robot_notes_scope="all")
WUJI_NOTES = {
    "embodiment_profile": "g2_crsb_wuji", "native_robot_config": "G2_crsB_wuji.json", "s2_robot_notes_scope": "all",
    "evaluator_semantics_notes": True, "evaluator_notes_season2": True, "evaluator_notes_season2_version": "v3",
    "forward_segments": True, "task_mechanism_notes": True, "task_mechanism_notes_version": "v5",
}
# p2c (2026-11-19): the wbc robot with base control as the p2cov-wbc-* runs sent it (the local RC2 runs' smoke.json
# rc_overrides plus embodiment g2_crsb_90d_wbc_chassis; deployment paths, ports and the SAM endpoint left out), so
# the robot_base_move tool, the base-move contract paragraph and the wbc notes are part of the gate.
WBC_CHASSIS = {
    "embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d_wbc.json", "chunk_dispatch": True,
    "chassis_control": True, "chassis_engage_hold": True, "finalize_episode_done": True, "hold_chunk_rows": 60,
    "dispatch_accounting": True, "evaluator_semantics_notes": True, "evaluator_notes_season2": True,
    "forward_segments": True, "task_mechanism_notes": True, "keepalive_notice": True,
    "keepalive_hold_gripper": "commanded", "s2_manipulation_guidance": True, "keepalive_notice_version": "v2",
    "s2_manipulation_guidance_version": "v3", "task_mechanism_notes_version": "v5",
    "evaluator_notes_season2_finemanip": True, "evaluator_notes_season2_finemanip_version": "v2",
    "program_run_libraries_note": True, "evaluator_notes_season2_version": "v3", "inference_physics_note": True,
    "stage_clock": True, "stage_budget": "official_step_limits", "stage_step_limits": "[1500,1500,1500,3600]",
    "hang_grasp_hint": True, "grasp_settle_rows": 60, "grasp_outcome_receipts": True, "grasp_outcome_version": "v2",
    "grasp_empty_gap_rad": 0.003, "motion_risk_report": True, "motion_risk_near_reference": "descent",
    "ik_jaw_symmetry": "report", "ik_jaw_symmetry_after_preview": True, "jaw_axis_report": True,
    "blocked_contact_receipts": True, "pinch_point": True, "s2_robot_notes_scope": "all",
    "gripper_center_offset_m": 0.185, "keepalive_hold_s": 110.0, "w34_profile": "v4a", "wait_until_check": True,
}
CONFIGS = {"defaults": {}, "r1_candidate": R1_CANDIDATE, "r4_c2": R4_C2, "f_crsemb": F_CRSEMB,
           "f_finemanip": F_FINEMANIP, "s2_all_scope": S2_ALL_SCOPE, "wuji_notes": WUJI_NOTES,
           "wbc_chassis": WBC_CHASSIS}


def render(task, robocoliseum):
    from auriga.apps.gateway.workbench import Workbench
    from auriga.core.config import Config
    from auriga.robot.backends.robocoliseum import RobotBackend
    from auriga.robot.backends.robocoliseum.protocol import Bridge
    from test_robocoliseum_backend import Kinematics
    from test_robocoliseum_protocol import request

    class Reached(Exception):
        pass
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
            'run': {'task': task, 'benchmark': True, 'run_dir': str(root / 'run')},
            'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                         'self_briefing': False, 'object_table': False, 'scene3d': False,
                         'completion_guidance': 'none', 'default_task_notes': False},
            'robocoliseum': robocoliseum})
        payload = request()
        payload['params']['prompt'] = 'Complete the task.'
        bridge = Bridge(); bridge.connect(); bridge.receive(payload)
        backend = RobotBackend(config=config, run_dir=root / 'robot', bridge=bridge, kinematics=Kinematics())
        workbench = Workbench(root / 'run', robot=backend, config=config)
        captured = {}

        def session_start(tools, instructions, *rest):
            captured.update(tools=tools, instructions=instructions)
            raise Reached()
        workbench.session.start = session_start
        try:
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
            record = [item for item in workbench.store.records("configuration") if "prompt" in item][0]
        finally:
            workbench.store.close()
            backend.close()
        scrub = lambda text: re.sub(re.escape(str(root)), "<root>", text)  # noqa: E731
        tools = json.loads(scrub(json.dumps(captured["tools"], sort_keys=True, default=repr)))
        return dict(prompt=scrub(record["prompt"]), instructions=scrub(captured["instructions"]), tools=tools)


def compare(first, second):
    a, b = json.loads(Path(first).read_text()), json.loads(Path(second).read_text())
    if sorted(a) != sorted(b):
        print("config sets differ", sorted(a), sorted(b))
        return 1
    for name in sorted(a):
        for task in sorted(set(a[name]) | set(b[name])):
            left, right = a[name].get(task), b[name].get(task)
            for field in ("prompt", "instructions", "tools", "error"):
                if (left or {}).get(field) != (right or {}).get(field):
                    print(f"DIFF config={name} task={task} field={field}")
                    return 1
    print(f"identical: {sum(len(value) for value in a.values())} renders")
    return 0


def compare_all(first, second):
    """Every differing (config, field) with the number of tasks; exit 0 (a report, not a gate)."""
    from collections import Counter
    a, b = json.loads(Path(first).read_text()), json.loads(Path(second).read_text())
    counts, total = Counter(), 0
    for name in sorted(set(a) | set(b)):
        for task in sorted(set(a.get(name, {})) | set(b.get(name, {}))):
            left, right = a.get(name, {}).get(task), b.get(name, {}).get(task)
            total += 1
            for field in ("prompt", "instructions", "tools", "error"):
                if (left or {}).get(field) != (right or {}).get(field):
                    counts[(name, field)] += 1
    for (name, field), count in sorted(counts.items()):
        print(f"DIFF config={name} field={field} tasks={count}")
    print(f"compared {total} renders; {len(counts)} (config, field) pairs differ")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2)
    parser.add_argument("--compare-all", nargs=2)
    parser.add_argument("--overlay", help="JSON object of robocoliseum overrides merged over every configuration")
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if args.compare_all:
        return compare_all(*args.compare_all)
    overlay = json.loads(args.overlay) if args.overlay else {}
    if not isinstance(overlay, dict):
        parser.error("--overlay must be a JSON object")
    result = {}
    for name, robocoliseum in CONFIGS.items():
        robocoliseum = {**robocoliseum, **overlay}
        result[name] = {}
        for task in TASKS:
            try:
                result[name][task] = render(task, robocoliseum)
            except Exception as error:  # recorded, compared like any field
                result[name][task] = dict(error=f"{type(error).__name__}: {error}")
    text = json.dumps(result, sort_keys=True, indent=1)
    if re.search(r" at 0x[0-9a-f]+", text):
        print("warning: object addresses in the render", file=sys.stderr)
    Path(args.out).write_text(text)
    errors = sum("error" in value for item in result.values() for value in item.values())
    print(f"rendered {sum(len(item) for item in result.values())} ({errors} errors) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
