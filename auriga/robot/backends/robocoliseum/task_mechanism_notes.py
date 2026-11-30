"""Curated public asset-mechanism notes for Season II tasks (``robocoliseum.task_mechanism_notes``).

Some Season II tasks hinge on how a scripted or articulated asset behaves, which the
RGB-D observation cannot show. Each note states only what the public Genie Sim 3.6
release ships as task configuration or asset description: ``description.py`` text,
USD ``userProperties`` and joint drive attributes, and the instance ``scene.usda``.
It never states per-episode runtime state, scores or checker progress. Sources (paths
relative to the Genie 3.6 package ``source/geniesim_benchmark/src/geniesim_benchmark``
= PKG, or to the Genie 3.6 asset release = ASSETS) are kept in ``NOTES`` and not sent.

Notes are keyed by the Season II skill name inside the task name, so one note covers
all instances of that skill on the G2 omnipicker (``g2op_crsemb_<skill>``).
"""
from __future__ import annotations

HEADER = ("Public asset mechanics for this task (from the simulator's published task configuration and asset "
          "descriptions, not from live state):")

# skill -> (text, [source, ...])
NOTES = {
    "keyboard_keycap_swap": (
        "The keyboard is a standard 17-key numpad with 21 mm key pitch: rows Num / * -, then 7 8 9 with a "
        "double-height + at the end, 4 5 6, 1 2 3 with a double-height Enter at the end, and a double-width 0 "
        "then '.'; the long 0, + and Enter keys mark the bottom row and the last column whatever the keyboard's "
        "yaw. Only the keycap named by the task's step descriptions can be detached; all "
        "other caps are locked to the board, so pulling them can never succeed. A cap sits on a vertical spring "
        "slide with 6 mm of travel, resting at 4.8 mm; it detaches only when pulled up past 95% of that travel, "
        "about 1 mm above its rest height, against a few newtons of spring force, and must then be raised "
        "further. Caps are 8 mm tall, about 12 mm wide at the top and 18 mm at the bottom. The puller stands "
        "tips-down in a passive tool rack: an 18 x 12 mm handle with 60 mm of flat grip, and two 8 mm wide "
        "claws with 2.3 mm inward hooks and a 14 mm gap when closed, which contact with the cap pushes open. "
        "Lifting the puller straight up out of the rack keeps it tips-down. To pull a cap, centre the puller "
        "over it with the claws on two opposite sides of the cap along a key row, lower it vertically until the "
        "hooks pass below the cap's lower edge, then lift straight up without turning. The replacement cap "
        "with the same legend is placed onto the emptied socket.",
        ["PKG/benchmark/config/llm_task/keyboard_keycap_swap_g2_omnipicker/0/scene.usda:539 "
         "(userProperties:allowDetach = 1 on the target key only; :578 sets it for key == target)",
         "PKG/benchmark/config/llm_task/keyboard_keycap_swap_g2_omnipicker/0/scene.usda:682-685,764-784 "
         "(threshold = lower + releaseFraction * (upper - lower); release only on an upward crossing, if allowed)",
         "ASSETS/objects/benchmark/keyboard/benchmark_keyboard_002/Aligned.usd /World userProperties "
         "(layout 'ANSI 17-key numpad', keyPitch 0.021) and /World/part_NN userProperties (label, travel 0.006, "
         "restFraction 0.8, releaseFraction 0.95); /World/part_11/PrismaticJoint (axis Z, limits 0..0.006, "
         "target 0.0048, stiffness 3000, maxForce 35)",
         "ASSETS/objects/benchmark/keycap/benchmark_keycap_002/description.py "
         "('nominal 12 mm top, 18 mm bottom, 8 mm height')",
         "ASSETS/objects/benchmark/keycap_puller/benchmark_keycap_puller_003/description.py "
         "('18 x 12 mm handle with 60 mm flat gripping length', '8 mm wide claws; 14 mm closed hook gap; 2.3 mm "
         "inward hooks', 'Contact opens driven claws; hooks support the keycap')",
         "ASSETS/objects/benchmark/keycap_swap_fixture/benchmark_keycap_swap_fixture_001/description.py "
         "('Passive tool rack, old-cap collection tray with stripper, and new-cap pedestal')",
         "PKG/benchmark/config/llm_task/keyboard_keycap_swap_g2_omnipicker/0/instructions.json subtask_steps"]),
    "open_short_trash_can_and_throw_garbage": (
        "The short trash can's lid is opened by its foot pedal. The pedal joint has a return drive towards its "
        "rest position, so the lid closes again as soon as the pedal is released: keep the pressing arm in "
        "place until the object is inside the can and that stage has passed, and recover a dropped object with "
        "the other arm. Pressing the pedal can push or turn the light can, so re-measure the opening after it "
        "opens.",
        ["ASSETS/objects/benchmark/trash_can/benchmark_trash_can_015_short/description.py "
         "('Short dark-red pedal trash can with original lid, pedal and textures')",
         "ASSETS/objects/benchmark/trash_can/benchmark_trash_can_015_short/Aligned.usd "
         "/World/part_00/RevoluteJoint (axis Y, limits -5.3..37.4 deg, drive targetPosition 0, stiffness 0.1, "
         "maxForce inf)",
         "PKG/benchmark/config/llm_task/open_short_trash_can_and_throw_garbage_multi_robot/0/instructions.json "
         "subtask_steps ('presses the pedal down to open the lid, and keeps holding it')"]),
}
PREFIXES = ("g2op_crsemb_",)

# robocoliseum.task_mechanism_notes_version='v2'. Facts come only from the public Genie 3.6 release (checkout
# 083793f; PKG as above) and its asset release (ASSETS = the asset root holding objects/), never from live state.
# A fact that varies between the 20 instances of a task is not stated (scrape: some instances check only the
# bone; straw: which end carries the checked point). ``V2_ANCHORS`` holds the verifiable (root, path, first line,
# last line, text) citations of the new notes; tests/test_robocoliseum_season2_r1_texts.py
# (test_anchors_match_genie36_release) checks them against AURIGA_GENIE36_ROOT and AURIGA_GENIE36_ASSETS. Paths below are relative to PKG/ASSETS.
_TASKS = "benchmark/config/llm_task"
_OBJ = "objects/benchmark"
V2_ANCHORS = {
    "scrape_chicken_bone_into_bin": [
        ("ASSETS", f"{_OBJ}/scraper/benchmark_scraper_000/description.py", 2, 2, "T-shaped scraper with a flat rectangular blade"),
        ("ASSETS", f"{_OBJ}/scraper/benchmark_scraper_000/object_parameters.json", 10, 12, "0.2526256591081619"),
        ("ASSETS", f"{_OBJ}/trash_can/benchmark_trash_can_017/description.py", 2, 2, "rectangular plastic trash can"),
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/scene_info.json", 70, 70, '"mass_kg": 0.05'),
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/scene_info.json", 112, 112, '"mass_kg": 0.01'),
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/scene_info.json", 147, 147, "below_table_edge"),
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/scene_info.json", 148, 165, '"kinematic": true'),
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/problems.json", 32, 32, "trash_apple_000|trash_can_000|1.0"),
    ],
    "insert_coin_into_money_box": [
        ("ASSETS", f"{_OBJ}/coin/benchmark_coin_w000/object_parameters.json", 10, 11, "0.002063345285"),
        ("ASSETS", f"{_OBJ}/coin_box/benchmark_coin_box_000/description.py", 2, 2, "grid of 16 compartments"),
        ("ASSETS", f"{_OBJ}/money_box/benchmark_money_box_000/description.py", 3, 3, "a vertical slot on the top lid"),
        ("ASSETS", f"{_OBJ}/money_box/benchmark_money_box_000/object_parameters.json", 10, 11, "0.18722152709960938"),
        ("PKG", f"{_TASKS}/insert_coin_into_money_box/0/problems.json", 19, 19, '\\"height_from_bottom\\":0.04'),
        ("PKG", f"{_TASKS}/insert_coin_into_money_box/0/instructions.json", 22, 22, "upright coin from the coin tray"),
    ],
    "insert_straw_into_milk_tea_cup": [
        ("ASSETS", f"{_OBJ}/straw/benchmark_straw_001/description.py", 2, 2, "hollow cylindrical tube"),
        ("ASSETS", f"{_OBJ}/straw/benchmark_straw_001/object_parameters.json", 11, 11, "0.15054312348365784"),
        ("ASSETS", f"{_OBJ}/cup/benchmark_cup_132/description.py", 2, 2, "white plastic lid featuring a drinking"),
        ("ASSETS", f"{_OBJ}/cup/benchmark_cup_132/object_parameters.json", 11, 11, "0.13675951957702637"),
        ("PKG", f"{_TASKS}/insert_straw_into_milk_tea_cup/0/problems.json", 28, 31, "-0.06395581364631653"),
        ("PKG", f"{_TASKS}/insert_straw_into_milk_tea_cup/0/problems.json", 456, 456, '"hold_seconds": 1.0'),
        ("PKG", "plugins/ader/action/custom/point_in_volume.py", 59, 65, "Sampling never latches an earlier pass"),
    ],
    "insert_ethernet_cable": [
        ("ASSETS", f"{_OBJ}/network_device/benchmark_network_device_001/network_device_plug_attractor.py", 15, 16,
         "self.perpendicular_threshold_m = 0.005"),
        ("ASSETS", f"{_OBJ}/network_device/benchmark_network_device_001/network_device_plug_attractor.py", 328, 333,
         "self._attach(device, connector_body, connector_world, port_world)"),
        ("ASSETS", f"{_OBJ}/network_device/benchmark_network_device_001/Aligned.usda", 53, 53, "(0.3712619"),
        ("ASSETS", f"{_OBJ}/network_device/benchmark_network_device_000/object_parameters.json", 10, 10, "0.3570058047771454"),
        ("PKG", "plugins/ader/action/custom/plug_inserted.py", 26, 31, "The attractor never detaches once attached"),
    ],
    "insert_building_block": [
        ("ASSETS", f"{_OBJ}/building_blocks/benchmark_building_blocks_000/description.py", 11, 11, "multiple geometric cutouts"),
        ("PKG", f"{_TASKS}/insert_building_block/0/problems.json", 19, 19, "0.744|0.16,0.16,0.16"),
        ("PKG", f"{_TASKS}/insert_building_block/0/instructions.json", 28, 28, "matching five-pointed star hole"),
    ],
    "install_bearing_shaft_seat5mm": [
        ("ASSETS", f"{_OBJ}/gearing_20261020/assets/gearing/gear/benchmark_gear_004/description.py", 3, 3, "central keyway slot"),
        ("ASSETS", f"{_OBJ}/gearing_20261020/assets/gearing/gearbox/benchmark_gearbox_001/description.py", 2, 2,
         "two upright cylindrical"),
        ("PKG", f"{_TASKS}/install_bearing_shaft_seat5mm/0/problems.json", 46, 50, '"radial_tolerance": 0.0015'),
        ("PKG", f"{_TASKS}/install_bearing_shaft_seat5mm/0/problems.json", 48, 48, '"min_overlap": 0.003'),
        ("PKG", f"{_TASKS}/install_bearing_shaft_seat5mm/0/problems.json", 94, 97, '"orient_tol": 3.141593'),
        ("PKG", f"{_TASKS}/install_bearing_shaft_seat5mm/0/problems.json", 97, 97, '"still_steps": 10'),
    ],
    "phone_packaging": [
        ("PKG", f"{_TASKS}/phone_packaging/0/instructions.json", 944, 944, "Right arm closes the lid onto the base."),
        ("PKG", "plugins/ader/action/custom/precise.py", 53, 54, "Contain supplied local collision samples"),
    ],
    "plug_charging_cable_into_phone": [
        ("ASSETS", f"{_OBJ}/plug/benchmark_plug_017/phone_plug_attractor.py", 7, 7, "it must not pull the connector inward"),
        ("ASSETS", f"{_OBJ}/plug/benchmark_plug_017/phone_plug_attractor.py", 18, 18, "5.500 mm long, 7.329 x 1.560 mm"),
        ("ASSETS", f"{_OBJ}/plug/benchmark_plug_017/phone_plug_attractor.py", 27, 27, "leave a 10.0 x 4.2 mm bore"),
        ("ASSETS", f"{_OBJ}/plug/benchmark_plug_017/phone_plug_attractor.py", 35, 42, "self.stable_time_s = 0.1"),
        ("ASSETS", f"{_OBJ}/plug/benchmark_plug_017/phone_plug_attractor.py", 40, 41, "math.cos(math.radians(15.0))"),
        ("PKG", f"{_TASKS}/plug_charging_cable_into_phone/0/instructions.json", 26, 26, "left arm picks up the phone"),
    ],
    "put_the_cap_on_the_pen_new": [
        ("ASSETS", f"{_OBJ}/cap/benchmark_cap_w002/pen_cap_attractor.py", 74, 75, "self.cap_mouth_x = 0.02127"),
        ("ASSETS", f"{_OBJ}/cap/benchmark_cap_w002/pen_cap_attractor.py", 86, 86, "self.thresh_axial = 0.004"),
        ("ASSETS", f"{_OBJ}/cap/benchmark_cap_w002/pen_cap_attractor.py", 91, 95, "self._trans_start = 0.02336"),
        ("ASSETS", f"{_OBJ}/cap/benchmark_cap_w002/pen_cap_attractor.py", 100, 100, "self.axis_align_min = 0.966"),
        ("ASSETS", f"{_OBJ}/cap/benchmark_cap_w002/pen_cap_attractor.py", 294, 294, "return self._bore_r - self._tip_half_w"),
        ("PKG", f"{_TASKS}/put_the_cap_on_the_pen_new/0/problems.json", 29, 29, "|PenAttachJoint"),
    ],
}
V2_TEXT = {
    "open_short_trash_can_and_throw_garbage": (
        "The short trash can's lid is opened by its foot pedal, which has a return drive: the lid closes again when "
        "the pedal is released. Press the pedal from the front at pedal height, not top-down under the rim. A press "
        "that stops with a large tracking residual was blocked and has not opened the lid. Confirm in a fresh view "
        "that the lid is raised before holding the pressing arm in place until the object is inside the can and "
        "that stage has passed. Pressing can push or turn the light can, so re-measure the opening after it opens."),
    "scrape_chicken_bone_into_bin": (
        "The scraper is a light, flat T-shaped plastic tool (blade about 16 cm wide, about 25 cm long overall) with "
        "an integrated handle; the trash items are light too (about 10 g each, the scraper about 50 g). The trash "
        "can is fixed in place, so it cannot be pushed or moved, and stands beside the table edge with its open top "
        "below the tabletop: the trash is swept along the tabletop and off that edge into the can, not lifted over "
        "a rim. Keep the blade edge down on the tabletop behind each item and push towards the can. The step "
        "descriptions say which items must end inside the can; each counts once its centre is within the can's "
        "bounds."),
    "insert_coin_into_money_box": (
        "The coin is a thin metal disc about 39 mm across and 2 mm thick, standing upright in one cell of a red "
        "16-cell coin tray, so only its upper edge is exposed. The money box is a blue drum about 13.5 cm across "
        "and 19 cm tall with a narrow vertical slot in its top lid. The coin counts as inside only when its centre "
        "is within the lowest 4 cm of the box, so it has to pass through the slot and fall in: hold it upright with "
        "its face along the slot's long direction, lower its bottom edge into the slot and release it there. A "
        "coin resting on the lid, wedged in the slot or released beside it does not count."),
    "insert_straw_into_milk_tea_cup": (
        "The straw is a hollow tube about 15 cm long lying flat on the table; the cup is a paper cup about 9 cm "
        "across and 14 cm tall with a plastic lid that has a drinking hole. The checker follows one point of the "
        "straw about 1 cm from one particular end (the two ends look alike) and needs that point inside the cup's "
        "body below the lid continuously for 1 s of simulated time; leaving it for a moment restarts the count. "
        "Push one end through the lid hole until most of the straw is inside the cup and keep it there; if the "
        "stage has not passed after two checks with the straw deep in the cup, the tracked point is probably near "
        "the other end."),
    "insert_ethernet_cable": (
        "The Ethernet plug and its cable stub are one rigid part whose bounds span about 37 cm, mostly cable; the "
        "router is a flat box about 36 cm square with its ports in the side panels. The plug locks into the port by "
        "itself, and stays locked for the rest of the episode, once the plug's contact point is within 1 mm of the "
        "port's insertion point along the plug's insertion direction and within 5 mm across it. The lock does not "
        "check the plug's rotation, but the port walls still collide, so align the plug with the port opening and "
        "push it straight in."),
    "insert_building_block": (
        "The target is a five-pointed star block; the shape sorter box is a 14 cm cube with differently shaped holes "
        "in its faces, and the other blocks are distractors. The block counts only once its centre is inside a "
        "16 cm cube centred horizontally on the box and reaching only about 2 cm above the box's mid-height, on two "
        "consecutive checks, so a block lying on the box's top does not count: put it in through the matching "
        "star-shaped hole."),
    "install_bearing_shaft_seat5mm": (
        "The loose gear is a white plastic gear about 6 cm across and 2 cm thick with a keyway slot in its central "
        "bore; the base plate has upright grooved shafts, and the gear goes onto the central shaft and down to the "
        "support disc. The insertion stage passes once the bore overlaps the shaft by at least 3 mm along its axis, "
        "the axes are within 5 degrees, and the shaft fits within the bore (bore radius 16.5 mm, shaft 15.8 mm, "
        "plus a 1.5 mm allowance, so the centres must agree to about 2 mm). The seating stage needs the gear within "
        "5 mm of its seated height and 2 cm of its seated position, nearly at rest, on 10 consecutive checks (about "
        "300 native steps); the gear's rotation about the shaft is not checked. Keep the gear flat with its bore "
        "vertical, centred over the shaft, and lower it straight down."),
    "phone_packaging": (
        "The right arm does all six stages: lift the phone, place it into the open base box, lift the small "
        "accessory box, place it onto the phone, lift the lid, and close the lid onto the base. Each placement is "
        "judged from sample points of the placed part's collision shape, expressed in the base box's own frame, "
        "which must lie within that stage's bounds on two consecutive checks: the part has to sit fully inside or "
        "on the base and square with its sides, not merely near it."),
    "plug_charging_cable_into_phone": (
        "The left arm first lifts the phone; the right arm then lifts the charging plug and inserts it into the "
        "phone's charging port. The plug's metal tip is 5.5 mm long with a 7.3 x 1.6 mm cross-section, and the port "
        "is a 10 x 4.2 mm bore. The plug locks only when the whole tip face is at least 4.8 mm inside the bore "
        "without the connector shoulder entering it, the plug axis is within 10 degrees of the bore axis and its "
        "flat side within 15 degrees of the bore's flat side (either way up), held for 0.1 s. The lock keeps the "
        "reached pose and does not pull the plug in, so push it fully home."),
    "put_the_cap_on_the_pen_new": (
        "One arm holds the pen and the other the cap (the step descriptions say which). The cap locks onto the "
        "pen, and stays locked, only when the pen tip is about 31.5 mm inside the cap mouth (within 4 mm), within "
        "4.7 mm of the cap's axis, with the two axes within 15 degrees and the cap's open end facing the tip. About "
        "23 mm from the tip the pen widens to nearly the cap's bore, so the last part of the push is a tight fit: "
        "push firmly along the shared axis. The capped pen is then laid back on the table."),
}
NOTES_V2 = dict(NOTES)
NOTES_V2.update({key: (text, NOTES[key][1] if key in NOTES else
                       [f"{root}/{path}:{first}-{last} ({anchor})" for root, path, first, last, anchor in V2_ANCHORS[key]])
                 for key, text in V2_TEXT.items()})

# robocoliseum.task_mechanism_notes_version='v3': v2 with the 2026-11-15 review corrections. Inside and InBBox
# test the object's origin (not a centre); the scrape items must be inside at the same judgement (MixedRules
# 'and'); the straw stage also needs ThroughOpening and the phone placements CoverPrecise (all 20 instances,
# strict 'and'); the trash-can press advice comes from Auriga runs and is labelled so. Checked point at the
# straw's end: the collision samples of ThroughOpening span y -0.064..0.087 in the same body frame, and the
# point is at y -0.0640. ``V3_ANCHORS`` adds the citations of the new facts to V2_ANCHORS.
V3_ANCHORS = {
    "scrape_chicken_bone_into_bin": [
        ("PKG", f"{_TASKS}/scrape_chicken_bone_into_bin_g2_omnipicker/0/problems.json", 24, 24, '"mode": "and"'),
        ("PKG", "plugins/ader/action/custom/mixed_rules.py", 272, 274, "force_update=True"),
        ("PKG", "plugins/ader/action/custom/inside.py", 119, 119, "self.aabb_contains_point(pos_A, (aa_new, bb_new))"),
    ],
    "insert_coin_into_money_box": [
        ("PKG", "plugins/ader/action/custom/inside.py", 113, 119, "self.aabb_contains_point(pos_A, (aa_new, bb_new))"),
    ],
    "insert_straw_into_milk_tea_cup": [
        ("PKG", f"{_TASKS}/insert_straw_into_milk_tea_cup/0/problems.json", 20, 21, '"strict": true'),
        ("PKG", f"{_TASKS}/insert_straw_into_milk_tea_cup/0/problems.json", 461, 461, '"name": "ThroughOpening"'),
        ("PKG", "plugins/ader/action/custom/opening_geometry.py", 94, 94,
         "spans = minimum < lower - 1e-12 and maximum > upper + 1e-12"),
        ("PKG", "plugins/ader/action/custom/opening_geometry.py", 113, 113, "clearance >= -tolerance"),
    ],
    "insert_building_block": [
        ("PKG", "plugins/ader/action/custom/inbbox.py", 113, 131, "if self._pass_frame > 1:"),
    ],
    "phone_packaging": [
        ("PKG", f"{_TASKS}/phone_packaging/0/problems.json", 508, 508, '"name": "CoverPrecise"'),
        ("PKG", f"{_TASKS}/phone_packaging/0/problems.json", 554, 554, '"target_object": "benchmark_phone_000"'),
        ("PKG", f"{_TASKS}/phone_packaging/0/problems.json", 638, 638, '"threshold": 0.75'),
        ("PKG", f"{_TASKS}/phone_packaging/0/problems.json", 717, 720, '"max_gap": 0.015'),
        ("PKG", f"{_TASKS}/phone_packaging/0/problems.json", 504, 504, '"quantifier": "any"'),
        ("PKG", "plugins/ader/action/custom/precise_geometry.py", 111, 116, "ratio >= threshold"),
        ("PKG", "plugins/ader/action/custom/precise.py", 36, 38, "if self._pass_frame >= 2:"),
    ],
}
V3_TEXT = {
    "open_short_trash_can_and_throw_garbage": (
        "The short trash can's lid is opened by its foot pedal, which has a return drive: the lid closes again when "
        "the pedal is released. Confirm in a fresh view that the lid is raised before holding the pressing arm in "
        "place until the object is inside the can and that stage has passed. Pressing can push or turn the light "
        "can, so re-measure the opening after it opens. From earlier Auriga runs, not from the asset: pressing the "
        "pedal from the front at pedal height worked better than pressing top-down under the rim."),
    "scrape_chicken_bone_into_bin": (
        "The scraper is a light, flat T-shaped plastic tool (blade about 16 cm wide, about 25 cm long overall) with "
        "an integrated handle; the trash items are light too (about 10 g each, the scraper about 50 g). The trash "
        "can is fixed in place, so it cannot be pushed or moved, and stands beside the table edge with its open top "
        "below the tabletop: the trash is swept along the tabletop and off that edge into the can, not lifted over "
        "a rim. Keep the blade edge down on the tabletop behind each item and push towards the can. The step "
        "descriptions say which items must end inside the can. An item counts when its origin is within the can's "
        "bounds on two consecutive checks, and when two items are required both must be inside at the same "
        "judgement: an item that got in earlier but has left the can again does not count."),
    "insert_coin_into_money_box": (
        "The coin is a thin metal disc about 39 mm across and 2 mm thick, standing upright in one cell of a red "
        "16-cell coin tray, so only its upper edge is exposed. The money box is a blue drum about 13.5 cm across "
        "and 19 cm tall with a narrow vertical slot in its top lid. The coin counts as inside only when its origin "
        "is within the lowest 4 cm of the box on two consecutive checks, so it has to pass through the slot and "
        "fall in: hold it upright with its face along the slot's long direction, lower its bottom edge into the "
        "slot and release it there. A coin resting on the lid, wedged in the slot or released beside it does not "
        "count."),
    "insert_straw_into_milk_tea_cup": (
        "The straw is a hollow tube about 15 cm long lying flat on the table; the cup is a paper cup about 9 cm "
        "across and 14 cm tall with a plastic lid that has a drinking hole. Two rules must hold at the same "
        "check. First, the straw must pass through the lid's drinking hole: it has to reach both above and below "
        "the lid, and where it crosses the lid it must lie inside the hole. Second, a point at one particular end "
        "of the straw (the two ends look alike) must stay inside the cup's body below the lid continuously for "
        "1 s of simulated time; leaving it for a moment restarts the count. Push one end down through the lid hole "
        "until most of the straw is inside the cup, leave its other end sticking out above the lid, and keep it "
        "there. If the stage has not passed after two checks with the straw through the hole, its top above the "
        "lid and its lower end deep in the cup, the checked end is probably the one above the lid."),
    "insert_building_block": (
        "The target is a five-pointed star block; the shape sorter box is a 14 cm cube with differently shaped holes "
        "in its faces, and the other blocks are distractors. The block counts only once its origin is inside a "
        "16 cm cube centred horizontally on the box and reaching only about 2 cm above the box's mid-height, on two "
        "consecutive checks, so a block lying on the box's top does not count: put it in through the matching "
        "star-shaped hole."),
    "phone_packaging": (
        "The right arm does all six stages: lift the phone, place it into the open base box, lift the small "
        "accessory box, place it onto the phone, lift the lid, and close the lid onto the base. Each placement is "
        "judged in the base box's own frame by several rules that must all hold at the same check, on two "
        "consecutive checks. Sample points of the placed part's collision shape must lie within that stage's "
        "bounds (for some bounds every point, for others one point is enough), so the part has to sit inside or on "
        "the base and square with its sides, not merely near it. Seen along the base box's up axis, the accessory "
        "box must also cover at least 75% of the phone's outline, so it goes on top of the phone, not beside it; "
        "the lid must cover at least 85% of the base's outline, right side up, with its top no more than 1.5 cm "
        "above the base's top."),
}
NOTES_V3 = dict(NOTES_V2)
NOTES_V3.update({key: (text, NOTES[key][1] if key in NOTES else
                       [f"{root}/{path}:{first}-{last} ({anchor})"
                        for root, path, first, last, anchor in V2_ANCHORS[key] + V3_ANCHORS.get(key, [])])
                 for key, text in V3_TEXT.items()})
FINEMANIP = ("insert_building_block", "insert_coin_into_money_box", "insert_ethernet_cable",
             "insert_straw_into_milk_tea_cup", "install_bearing_shaft_seat5mm", "phone_packaging",
             "plug_charging_cable_into_phone", "put_the_cap_on_the_pen_new")
V2_PREFIXES = {"g2op_crsemb_": ("keyboard_keycap_swap", "open_short_trash_can_and_throw_garbage",
                                "scrape_chicken_bone_into_bin"),
               "g2crsb90d_finemanip_": FINEMANIP}

# robocoliseum.task_mechanism_notes_version='v4' (round 2, 2026-11-16): v3 plus hang and pour. The Hang run length
# is not stated as a number (each G2 problem sets 8 checks, about 240 native steps of its 750-step stage); the note
# gives a fraction of the stage limit instead. The pour cavity (inner radius 21.05 mm in 7 of the 8 local pour
# runs, 20.94 mm in one; floor 13 mm and rim 200.25 mm above the cylinder's origin) is what PourVolume derives
# from the cylinder's collision walls at run time (pour_volume.py _receiver_cavity, logged as "[PourVolume]
# receiver cavity" in native-process.log); V4_ANCHORS cites the code that derives it. 50 ml in a 42.1 mm bore is a
# 35.9 mm column; the +-5 ml band is +-3.6 mm. The write note is not added (write gets no episodes this round).
V4_ANCHORS = {
    "hang_cups_on_cup_tree": [
        ("PKG", f"{_TASKS}/hang_cups_on_cup_tree_g2_omnipicker/0/problems.json", 22, 22, '"Hang": "benchmark_cup_'),
        ("PKG", "plugins/ader/action/custom/hang.py", 97, 101, "self._heights.clear()"),
    ],
    "pour_50ml_into_graduated_cylinder": [
        ("PKG", f"{_TASKS}/pour_50ml_into_graduated_cylinder_g2_omnipicker/0/problems.json", 19, 19,
         '"PourVolume": "liquid/entity/Particles|cylinder|jug|10080|12320|22500|6|10|5.0"'),
        ("PKG", "plugins/ader/action/custom/pour_volume.py", 159, 166, "def _receiver_cavity(self):"),
    ],
}
V4_TEXT = {
    "hang_cups_on_cup_tree": (
        "The cup counts as hung only after a long run of consecutive checks in which it stays put above a minimum "
        "height with every gripper near it fully open, and that run must fit inside the hanging stage's step limit. "
        "Plan the hang so that the cup is hanging free and the gripper is fully open and still before about two "
        "thirds of that stage's step limit has passed. After releasing, never touch the cup again: do not re-close "
        "the gripper near it, do not nudge it to adjust it, and move the open gripper away without dragging it; "
        "any contact that moves the cup by about 1 cm or closes a nearby gripper restarts the run. Keep the other "
        "arm away from the cup as well."),
    "pour_50ml_into_graduated_cylinder": (
        "The graduated cylinder's cavity, as the checker measures it, is a bore of about 42 mm inner diameter "
        "running from about 13 mm above the cylinder's base to its rim about 200 mm up (about 187 mm deep). 50 ml "
        "fills about 36 mm of that bore (1 ml is about 0.72 mm of column), and the accepted band of about plus or "
        "minus 5 ml is only about plus or minus 3.6 mm of column height. Liquid that lands outside the cylinder or "
        "on its outside wall, or stays in the air or on the rim, prevents a pass, and spilled liquid is never "
        "recovered; the cylinder must stay upright."),
}
NOTES_V4 = dict(NOTES_V3)
NOTES_V4.update({key: (text, [f"{root}/{path}:{first}-{last} ({anchor})" for root, path, first, last, anchor in
                              V4_ANCHORS[key]])
                 for key, text in V4_TEXT.items()})
V4_PREFIXES = {"g2op_crsemb_": V2_PREFIXES["g2op_crsemb_"] + tuple(V4_TEXT),
               "g2crsb90d_finemanip_": FINEMANIP}


# robocoliseum.task_mechanism_notes_version='v5' (round 5, 2026-11-17): v4 with the hang note rewritten. Round 3/4
# hang runs: after the cup fell on release, the model quoted "never touch the cup again" and gave up in 7 runs; in
# 6 of 7 r4 falls the handle had not seated on the branch before the gripper opened. Hang clears its run on any
# failed check and passes at the check that completes one (hang.py 91-112), so a re-hang within the stage counts;
# a gripper near the cup must read at least 90% of its open angle (hang.py 67-89, open_ratio=0.9).
V5_ANCHORS = {
    "hang_cups_on_cup_tree": V4_ANCHORS["hang_cups_on_cup_tree"] + [
        ("PKG", "plugins/ader/action/custom/hang.py", 45, 50, "open_ratio=0.9"),
        ("PKG", "plugins/ader/action/custom/hang.py", 67, 89,
         "if any(states.get(j, side_open) < self.open_ratio * side_open for j in side_joints):"),
    ],
}
V5_TEXT = {
    "hang_cups_on_cup_tree": (
        "The cup counts as hung only after a long run of consecutive checks in which it stays put above a minimum "
        "height with every gripper near it fully open, and that run must fit inside the hanging stage's step limit. "
        "Plan the hang so that the cup is hanging free and the gripper is fully open and still before about two "
        "thirds of that stage's step limit has passed. Before opening, lower the handle onto the branch and check "
        "in a fresh view that the branch passes through the handle, so the cup cannot fall when it is let go. Then "
        "command the gripper fully open (-0.785): every jaw joint near the cup must read at least 90% of its open "
        "angle, and a jaw stopped against the cup short of that counts as still holding. Move the open gripper "
        "away without dragging the cup, and keep the other arm away from it; contact that moves the cup by about "
        "1 cm, or a nearby gripper that is not fully open, restarts the run. A restart does not lose the stage: if "
        "the cup falls or ends badly placed while steps remain, grasp it again, hang it again and release it fully "
        "open."),
}
NOTES_V5 = dict(NOTES_V4)
NOTES_V5.update({key: (text, [f"{root}/{path}:{first}-{last} ({anchor})" for root, path, first, last, anchor in
                              V5_ANCHORS[key]])
                 for key, text in V5_TEXT.items()})

# robocoliseum.task_mechanism_notes_version='v6' (p2c, 2026-11-19): v5 plus the wbc tasks (prefix g2crsb90d_wbc_;
# v5 has no wbc entry, so every v5 note is unchanged). Facts come from the Genie 3.6 wbc problems.json (identical in
# all 20 instances of each task except the plates task, whose rack box centre moves with the rack; the sizes stated
# below are the same in all 20), the checker sources under PKG/plugins/ader/action and the asset descriptions; the
# run experience comes from the p2cov-wbc-* runs (local RC2 runs, Auriga 34fd504, 2026-11-19) and is labelled so:
# cartons 0/3 loaded (the cart tipped in all 3 runs while the robot positioned itself or lowered parcels beside
# it), conveyor 0/3 pick-ups (in i0 a closed gripper held a carton from native step 60 while none of the three
# checked red cartons rose at all; they were 11-13 m from both grippers when the 900-step stage ended), plates 3/6
# pick-ups (i0 left and right, i2 left; the right-hand pick-up of i0 came after pushing the plate until its
# rim overhung the table edge; in i1 the robot tipped over after a deep crouch), tissues 2/2 lifts but 0/2
# deliveries (a tissue box was knocked off during the two-hand rim grasp in both runs), door 1/3 closed,
# blackboard 2/3 fully erased, trash 2/3.
# The general block applies to every wbc task: pi_env.py reports states['chassis'] = [0, 0, 0] (:889-892).
# V6_ANCHORS: (root, path, first line, last line, text), checked like V2_ANCHORS by tests/test_robocoliseum_p2c.py.
_CK = "plugins/ader/action/custom"
V6_ANCHORS = {
    "general": [
        ("PKG", "benchmark/envs/pi_env.py", 889, 892, 'states["chassis"] = [0.0, 0.0, 0.0]'),
        ("PKG", f"{_CK}/chassis_at_target.py", 68, 68, "is_ok = (x_diff < self.x_thresh) and (y_diff < self.y_thresh)"),
        ("PKG", f"{_CK}/robot_near_object.py", 17, 17, "_REQUIRED_CONSECUTIVE = 5"),
    ],
    "transport_cartons_to_table": [
        ("PKG", f"{_TASKS}/transport_cartons_to_table_wbc/0/problems.json", 16, 17, "collider_body_008"),
        ("PKG", f"{_TASKS}/transport_cartons_to_table_wbc/0/problems.json", 37, 37, '"minimum": 4'),
        ("PKG", f"{_TASKS}/transport_cartons_to_table_wbc/0/problems.json", 49, 49, "-0.343,2.75,0.50|5.10,1.50,1.60"),
        ("PKG", f"{_TASKS}/transport_cartons_to_table_wbc/0/problems.json", 61, 64, "-1.7846,3.5568,0.93|2.09,0.82,0.20"),
        ("PKG", f"{_TASKS}/transport_cartons_to_table_wbc/0/problems.json", 67, 70, "1.0985,3.5568,0.93|2.09,0.82,0.20"),
        ("PKG", f"{_CK}/ontop_count.py", 33, 42, '"passed": abs(gap) <= 0.02 and ratio >= threshold'),
        ("PKG", f"{_CK}/ontop_count.py", 106, 106, "self._done_flag = len(matched) >= self.minimum"),
        ("PKG", f"{_CK}/inbbox.py", 82, 84, "is_inside = self.aabb_contains_point(pos, (self.bbox_min, self.bbox_max))"),
        ("PKG", "plugins/ader/action/common_actions.py", 635, 635, "return all(action.is_finished() for action in self._actions)"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_061/description.py", 2, 2, "A brown rectangular cardboard box"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_062/description.py", 2, 2, "A brown rectangular cardboard box"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_063/description.py", 2, 2, "A white rectangular cardboard box"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_064/description.py", 2, 2, "A white rectangular cardboard box"),
        ("ASSETS", f"{_OBJ}/luggage_cart/benchmark_luggage_cart_002/description.py", 3, 3, "upright handle frame"),
    ],
    "put_the_plates_on_the_shelf": [
        ("PKG", f"{_TASKS}/put_the_plates_on_the_shelf/0/problems.json", 9, 9, "|left_gripper"),
        ("PKG", f"{_TASKS}/put_the_plates_on_the_shelf/0/problems.json", 19, 19, "|right_gripper"),
        ("PKG", f"{_TASKS}/put_the_plates_on_the_shelf/0/problems.json", 29, 29, '"RobotNearObject": "benchmark_dish_rack_001|1.0"'),
        ("PKG", f"{_TASKS}/put_the_plates_on_the_shelf/0/problems.json", 41, 44, "|0.35,0.35,0.3"),
        ("PKG", f"{_CK}/pickup_on_gripper.py", 63, 64, "self.distance_threshold = 0.2"),
        ("PKG", f"{_CK}/pickup_on_gripper.py", 114, 114, "if name not in picked"),
        ("PKG", f"{_CK}/robot_near_object.py", 84, 84, "in_front = forward_axis[0] * dx"),
        ("ASSETS", f"{_OBJ}/plate/benchmark_plate_019/object_parameters.json", 11, 11, "0.007993966341018677"),
        ("ASSETS", f"{_OBJ}/plate/benchmark_plate_012/object_parameters.json", 11, 11, "0.022918053902685642"),
    ],
    "match_and_pick_from_conveyor": [
        ("PKG", f"{_TASKS}/match_and_pick_from_conveyor/0/problems.json", 9, 12,
         "benchmark_carton_022_02,benchmark_carton_022_03,benchmark_carton_022_04"),
        ("PKG", f"{_TASKS}/match_and_pick_from_conveyor/0/problems.json", 15, 15, '"StepOut": 900'),
        ("PKG", f"{_TASKS}/match_and_pick_from_conveyor/0/problems.json", 22, 22, "|1.4"),
        ("PKG", f"{_TASKS}/match_and_pick_from_conveyor/0/problems.json", 32, 32,
         "{@placeholder_str1}|-1.712385,1.340943,1.26|1.8,0.6,0.2"),
        ("PKG", f"{_CK}/pickup_on_gripper.py", 251, 252, 'self.env.update_place_holder("placeholder_str1", matched)'),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_022/description.py", 4, 4, "pinkish-red"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_019/description.py", 4, 4, "transparent plastic film"),
        ("ASSETS", f"{_OBJ}/carton/benchmark_carton_016/description.py", 4, 4, "brown cardboard box"),
    ],
    "deliver_tissues": [
        ("PKG", f"{_TASKS}/sending_food/0/problems.json", 9, 9, '"LiftUp": "benchmark_delivery_plate_000|0.05"'),
        ("PKG", f"{_TASKS}/sending_food/0/problems.json", 21, 21, "[-0.3997,-1.6017,0]|[0.5,0.35,180]"),
        ("PKG", f"{_TASKS}/sending_food/0/problems.json", 24, 27, "|benchmark_delivery_plate_000|active|0.8"),
        ("PKG", f"{_CK}/liftup.py", 38, 44, "if z_diff >= self.lift_threshold:"),
        ("PKG", f"{_CK}/ontop.py", 42, 42, "z_ok = abs(z_gap) <= 0.02"),
        ("PKG", f"{_CK}/ontop.py", 72, 85, "ratio_ok = area_denom_val > 0 and ratio >= self.threshold"),
        ("PKG", f"{_CK}/chassis_at_target.py", 77, 77, "return yaw_diff < self.yaw_thresh, yaw_diff"),
        ("ASSETS", f"{_OBJ}/delivery_plate/benchmark_delivery_plate_000/description.py", 3, 3, "side cutout handles"),
    ],
    "open_the_door": [
        ("PKG", f"{_TASKS}/open_the_door/0/problems.json", 9, 9, "[1.23,-0.9537,0]|[0.95,0.15,15]"),
        ("PKG", f"{_TASKS}/open_the_door/0/problems.json", 19, 19, "benchmark_door_002|0.5235987755982988|3.141593|0"),
        ("PKG", f"{_TASKS}/open_the_door/0/problems.json", 29, 29, "[1.9,-0.9537,180]|[0.4,0.3,90]"),
        ("PKG", f"{_TASKS}/open_the_door/0/problems.json", 39, 39, "benchmark_door_002|0|0.1745|0"),
        ("PKG", f"{_CK}/push_pull.py", 35, 40, "if self._pass_frame > 1:"),
    ],
    "clean_the_blackboard": [
        ("PKG", f"{_TASKS}/clean_the_blackboard/0/problems.json", 31, 31, "benchmark_blackboard_eraser_000/entity|1.0"),
        ("PKG", f"{_TASKS}/clean_the_blackboard/0/problems.json", 41, 41, '"Onfloor": "benchmark_blackboard_eraser_000/entity/body|0"'),
        ("PKG", f"{_TASKS}/clean_the_blackboard/0/problems.json", 44, 44, '"StepOut": 6000'),
        ("PKG", f"{_CK}/onfloor.py", 22, 22, "self.z_threshold = 0.3"),
        ("PKG", f"{_CK}/onfloor.py", 45, 60, "self.env.cancel_eval()"),
    ],
    "pick_up_trash": [
        ("PKG", f"{_TASKS}/pick_up_trash_wbc/0/problems.json", 69, 72, '"StepOut": 300'),
        ("PKG", f"{_TASKS}/pick_up_trash_wbc/0/problems.json", 69, 69, "benchmark_trash_can_015|0.01|1|0"),
        ("PKG", f"{_CK}/push_pull.py", 35, 40, "self._pass_frame += 1"),
    ],
}
V6_GENERAL = (
    "Whole-body base: the simulator reports no base pose (chassis_states is always zero), so a base move is "
    "commanded, not measured. Contact with furniture, a door, a cart or a held load can stop the base short or turn "
    "it, so take a fresh camera view after every base move and re-measure targets before using any coordinate. "
    "Base checks (RobotNearObject, ChassisAtTarget) read the world pose of base_link; RobotNearObject needs 5 "
    "consecutive passing checks, so stand still afterwards. When base motion is available, one robot_action "
    "dispatch can carry wheels together with JOINT_ABS arm rows (to push or carry while driving); EEF_ABS targets "
    "cannot be combined with wheels.")
V6_TEXT = {
    "transport_cartons_to_table": (
        "Loading (OnTopCount, 3000 native steps per stage): a parcel counts as on the cart when, at that check, the "
        "bottom of its world-axis bounding box is within 2 cm of the top of the cart's load-surface collider and, "
        "seen from above, at least half of the parcel's largest face overlaps that surface. The first stage needs 2 "
        "parcels counted at the same check, the second all 4 at the same check: a parcel that has fallen off since "
        "does not count, so keep earlier parcels in place while loading the rest. Then the cart's origin must be "
        "inside a large world box in front of the sorting tables on two consecutive checks (3600 steps). In the last "
        "stage (6000 steps) each parcel's origin must be inside its table box on two consecutive checks: the two brown "
        "parcels (the instruction's 'yellow' ones) in one box, the two white parcels in the other. Each parcel "
        "latches once it has passed, so they can be placed one at a time. A table box is about 2.1 m wide and 0.8 m "
        "deep but only 0.2 m tall (origin between about 0.83 and 1.03 m world height), so the parcel must rest on "
        "the table top: one held higher or dropped beside the table does not count. The cart is a wheeled "
        "luggage cart with a low flat platform and an upright handle frame with two bars. From earlier Auriga runs, "
        "not from the task files: in all three runs the cart tipped over onto its handle or side while the robot "
        "positioned itself or lowered the held parcels beside it (base or arm contact with the cart), and it was "
        "never righted, so nothing was loaded. Keep the base and both arms clear of the handle frame while loading, "
        "come to the platform from a side away from the handle, lower each parcel onto the platform from just above "
        "it without pressing on the cart, and touch the handle bars only to push, with both hands."),
    "put_the_plates_on_the_shelf": (
        "The first pick-up counts only for the left gripper and the second only for the right gripper (either plate "
        "first; the plate already counted is excluded from the second), 1500 native steps each. A pick-up passes when "
        "the plate's origin is more than 2 cm above its height at the stage's first check while that gripper's centre "
        "link is within 0.2 m of the plate's origin. Then the base must stand within 1.0 m (horizontal) of the dish "
        "rack's bounding-box centre with the rack in front of it for 5 consecutive checks (3000 steps); this check "
        "reads only the base position and heading, so keep holding both plates yourself for the last stage. Last "
        "(1800 steps): each plate's origin inside a 0.35 x 0.35 x 0.3 m world box at the rack on two consecutive "
        "checks; each plate latches separately. The plates are thin and lie flat on the table (asset "
        "heights about 8 mm and 23 mm), so jaws closing from above slide over the rim or close on the tabletop. From "
        "earlier Auriga runs, not from the task files: top-down and angled rim pinches failed repeatedly; pushing the "
        "plate with the closed fingers until part of its rim overhung the table edge, then pinching that overhang "
        "from above and below, produced the right-hand pick-up. In one run the robot tipped over after a deep waist "
        "crouch with the arms extended; recover a dropped plate only with a posture that keeps the robot balanced."),
    "match_and_pick_from_conveyor": (
        "Only the three pinkish-red cartons (one carton model) count for the pick-up; the other cartons on the belt "
        "(brown, or wrapped in clear film) do not count, even when lifted. The pick-up passes when one of the red "
        "cartons is more than 2 cm above its height at the stage's first check with the left or right gripper's "
        "centre within 0.2 m of it, and the stage has only 900 native steps (about 30 s of simulated time). The "
        "picked carton is then followed by the later checks: the base within 1.4 m of the checked shelf, facing it, "
        "for 5 consecutive checks (1500 steps), then that same carton's origin inside a 1.8 x 0.6 x 0.2 m box on the "
        "shelf's third level from the bottom (origin between about 1.16 and 1.36 m above the floor) on two "
        "consecutive checks (600 steps). If no red carton was counted, the placing stage cannot pass. From earlier "
        "Auriga runs, not from the task files: no run got the pick-up counted; in one a gripper held a carton for "
        "most of the stage while none of the three red cartons rose at all (when the stage ended they were still at "
        "their starting height, 11 to 13 m from both grippers), so confirm the colour of the carton between the jaws "
        "before lifting, and first find a red carton within the arms' reach."),
    "deliver_tissues": (
        "Stage 1 (1500 native steps): the delivery plate's origin at least 5 cm above its height at the stage's first "
        "check, at any single check. Stage 2 (1500 steps) needs three checks, each of which latches once it passes: "
        "base_link within 0.5 m along world x and 0.35 m along world y of the delivery point (any heading), and each "
        "tissue box on top of the plate: the bottom of the tissue box's world bounding box within 2 cm of the top of "
        "the plate's bounding box, and seen from above at least 80% of the tissue box's largest face over the plate's "
        "bounding box. The boxes are world-axis aligned, so a tilted plate raises the top of its box and can fail the "
        "2 cm test even with the tissues still on it: carry the plate level. A tissue box knocked off is checked only "
        "in stage 2, so it must be back on the plate then. The plate is a wooden tray with raised edges and two "
        "side cutout handles. From earlier Auriga runs, not from the task files: both runs lifted the plate but "
        "knocked a tissue box off while grasping the rim, and neither reached the delivery point; grasp at the side "
        "handles away from the tissues. While driving through the aisle (the step descriptions turn right, line up "
        "with the aisle exit, raise the waist and pass through), keep the plate low and close to the body with the "
        "arms drawn in, so that neither the arms nor the plate touch the aisle's sides."),
    "open_the_door": (
        "Stage 1 (1500 native steps): base_link within 0.95 m along world x and only 0.15 m along world y of a point "
        "in front of the door, heading within 15 degrees of the target heading, at a single check. Stage 2 (1500): "
        "the door's hinge angle between 30 and 180 degrees at two checks. Stage 3 (1500): the base inside the room, "
        "within 0.4 m (x) and 0.3 m (y) of a point past the doorway, heading within 90 degrees of the reverse "
        "heading. Stage 4 (3600): the door's angle at most 10 degrees at two checks. From earlier Auriga runs, not "
        "from the task files: closing from inside failed in 2 of 3 runs when the base or the pulling arm was blocked "
        "by the door leaf or the room's furniture and moved less than commanded; keep the base outside the door's "
        "swing and push or pull near the leaf's free edge."),
    "clean_the_blackboard": (
        "The eraser counts only in the right gripper (900 native steps); then the base within 1.0 m of the "
        "whiteboard, facing it, for 5 consecutive checks (1200); then the wipe passes only when the whole board is "
        "erased (fraction 1.0; 4800 steps), and its score is the fraction reached. The whole episode ends at 6000 "
        "native steps, fewer than the three stage limits together (6900), so steps spent before the wipe shorten "
        "it. The episode also ends at once when the eraser's origin comes within 0.3 m of the floor height, even "
        "while it is held: keep it well above that height."),
    "pick_up_trash": (
        "The lid stage (the trash can's first joint between 0.01 and 1 at two checks) starts as soon as the base has "
        "stood within 1.0 m of the can, facing it, for 5 consecutive checks, and has only 300 native steps (about 10 "
        "s): prepare a free hand for the lid before the base settles near the can. A lid already open when the stage "
        "starts passes after two checks."),
    "open_the_roller_shutter": "",
}
V6_ALIASES = {"sending_food": "deliver_tissues"}  # task_entry_names.json: alias g2crsb90d_wbc_sending_food
WBC_PREFIX = "g2crsb90d_wbc_"
NOTES_V6 = dict(NOTES_V5)
NOTES_V6.update({key: ((text + "\n- " if text else "") + V6_GENERAL,
                       [f"{root}/{path}:{first}-{last} ({anchor})" for root, path, first, last, anchor in
                        V6_ANCHORS.get(key, []) + V6_ANCHORS["general"]])
                 for key, text in V6_TEXT.items()})
NOTES_V6.update({alias: NOTES_V6[key] for alias, key in V6_ALIASES.items()})
V6_PREFIXES = dict(V4_PREFIXES, **{WBC_PREFIX: tuple(V6_TEXT) + tuple(V6_ALIASES)})

# robocoliseum.hang_grasp_hint (round 5): a generic grasp preference for tasks with a Hang stage. Every G2 hang
# instance's public step text says the cup is picked up "by its handle" (instructions.json subtask_steps, whose
# step metadata names PickUpOnGripper "<cup>|any_gripper"), but the scored pick-up check in every problems.json is an
# ActionSetWaitAny of PickUpOnGripper "<cup>|left_gripper", PickUpOnGripper "<cup>|right_gripper" and StepOut 450
# (pickup_on_gripper.py: the object lifted above 0.02 m with that gripper link within 0.2 m), i.e. a lift in either
# gripper, wherever it is held. Round 3/4:
# runs with the step texts (forward_segments) grasped the handle and passed 1 of 12; runs without them grasped the
# body and passed 2 of 3 (confounded with the other text switches).
HANG_GRASP_HINT = (
    "Grasp preference for hanging (a preference, not a rule): when an object must end up hanging by one of its "
    "features (a cup by its handle on a branch or peg, a loop or ring on a hook), hold it by its body, not by that "
    "feature, so the feature stays free to pass over the support and the gripper can open without touching it. "
    "Step descriptions that say to pick the object up by that feature describe one demonstration, not a checked "
    "rule: the pick-up check only tests that the object is lifted in a gripper. Choose the body grasp so that the "
    "feature already faces the support when the object is carried there, with little wrist rotation on the way.")
HANG_GRASP_SKILLS = ("hang_cups_on_cup_tree",)
HANG_GRASP_PREFIXES = ("g2op_crsemb_",)


def hang_grasp_hint_text(task):
    """``robocoliseum.hang_grasp_hint``: the hint for tasks with a Hang stage, else ''."""
    if not isinstance(task, str):
        return ""
    return HANG_GRASP_HINT if any(task.startswith(prefix) and task[len(prefix):] in HANG_GRASP_SKILLS
                                  for prefix in HANG_GRASP_PREFIXES) else ""


# robocoliseum.hang_thread_protocol (round 6, 2026-11-18): how to thread the handle onto a branch and how to prove it
# before opening, for the cup-tree hang task only. Round 5-7 diagnosis (30 MUZE runs): under the body-grasp configs
# (H/F) all 9 failures opened the gripper on one 2D view that seemed to show the branch through the handle and the
# cup fell at once; a reconstruction of the flange and jaw traces put the branch outside the opening in every one
# (yaw beyond the opening's tolerance 2, handle released below the branch 3, lateral miss 2, at the limit 3), and no
# run that dropped the cup on its first release went on to score (re-grasp and re-hang took 200-400 stage steps). All
# 3 H/F successes corrected the pose after a depth measurement before their first release. Public asset facts
# (assets-v36): objects/benchmark/cup_holder/benchmark_cup_holder_000/Aligned.usda is a dynamic rigid body
# (PhysicsRigidBodyAPI, physics:mass about 4.79 kg, convexDecomposition collision), 0.162 x 0.162 x 0.350 m with six
# straight 12 mm rods in three opposite pairs, tips about 0.07 m from the trunk axis and about 0.17, 0.235 and 0.30 m
# above the base's underside, each rising about 18-20 degrees from trunk to tip; cups benchmark_cup_116/117/118:
# handle along the cup's +x, opening axis along its y, opening 21-28 mm radially by 33-42 mm vertically, bar 12-15 mm
# (radial slack for a 12 mm rod about 4.5-8 mm; yaw tolerance about 30-40 degrees, estimated from the visual mesh).
# Hang check timing: hang.py 91-112 with problems.json "<cup>|0.82..0.825|8|0.01", StepOut 750.
HANG_THREAD_PROTOCOL = (
    "Threading protocol for hanging a cup on the cup tree (public asset geometry and run experience; a guide, not a "
    "checked rule). The tree is a loose rigid body of about 4.8 kg, not fixed to the table: finger, cup or arm "
    "contact can slide or tip it and so move every branch you measured, so measure again after any contact and "
    "approach from outside the tree, never sweeping the arm or the other hand through it. Its six branches are "
    "straight round rods about 12 mm thick in three opposite pairs; their tips sit about 7 cm from the trunk axis "
    "and about 17, 23.5 and 30 cm above the tree's base underside (the table top), and each rod rises about 18 "
    "degrees from the trunk to its tip, so a hung handle slides inward toward the trunk. The handle's opening is "
    "small: about 21-28 mm across by 33-42 mm tall, which leaves the rod only about 4-8 mm of sideways slack. The "
    "rod must pass through the opening along the opening's axis, which is perpendicular to the plane containing the "
    "cup's axis and its handle: seen from above, the line from the cup's axis to its handle must be within about 25 "
    "degrees of perpendicular to the branch, with the cup body beside the branch. Recipe: (1) choose the branch that "
    "needs the least wrist yaw for that alignment and that the arm reaches from outside the tree; (2) measure the "
    "branch's tip and a point near the trunk in 3D (depth_query depth_points on the rod, or geometry_query "
    "triangulate across two views) to get the branch line; (3) set the yaw, put the opening's centre on that line "
    "3-4 cm beyond the tip and slightly above it, move along the line toward the trunk until the opening is at "
    "least 3 cm past the tip, then lower 1-1.5 cm so the handle's top inner edge rests on the rod. (4) Before "
    "opening, establish the threading in 3D, not from one picture: in every run where the cup fell when the "
    "gripper opened, the gripper had opened on a single camera view that seemed to show the branch through the "
    "handle, while the rod was really in front of, behind, beside or above the opening. Require measured rod "
    "points at the handle to lie inside the opening: between the handle's near and far sides in depth and below "
    "its top inner edge, for example by projecting the measured branch line into a wrist view (geometry_query "
    "project_points) and taking depth_points from a view that looks roughly along the branch (the idle arm's "
    "wrist camera can be raised for this). If a lowering stops short of its target, the cup or the handle's bar is "
    "probably resting on top of the rod rather than around it: back out and thread again. (5) Then open fully and "
    "withdraw the open gripper the way its fingers came onto the cup, then upward, clear of the branches above. "
    "A cup that falls at the first release is rarely hung again in time (re-grasping and re-threading took 200-400 "
    "stage steps, and the cup must be hanging free by about step 510 of the 750-step stage), so one or two more "
    "measurements before the first release are cheaper than a retry.")


def hang_thread_protocol_text(task):
    """``robocoliseum.hang_thread_protocol``: the protocol for the G2 omnipicker cup-tree hang task, else ''."""
    if not isinstance(task, str):
        return ""
    return HANG_THREAD_PROTOCOL if any(task.startswith(prefix) and task[len(prefix):] in HANG_GRASP_SKILLS
                                       for prefix in HANG_GRASP_PREFIXES) else ""


# Season II p2a (2026-11-19): two default-off task notes for the crsemb pour and write tasks. Like the hang notes
# they match the notes task name (Workbench._notes_task of their own kind): g2op_crsemb_<skill>, which the g1, arx and
# agilex crsemb tasks map to under s2_robot_notes_scope='all' unless their spec's crsemb_note_skip lists the kind.
P2A_PREFIXES = ("g2op_crsemb_",)

# robocoliseum.pour_spawn_frame_note. Sources (PKG = Genie 3.6 package, ASSETS = assets-v36):
# - PKG/plugins/ader/action/custom/pour_volume.py:139-157,295-297: the receiver (cylinder) and source (jug) matrices
#   are UsdGeom ComputeLocalToWorldTransform of self._prim_path(obj) = /Workspace/Objects/<obj> (common_actions.py
#   _analyze_obj_name:199-206), the root Xform; ASSETS measuring_jug/benchmark_measuring_jug_001 and
#   graduated_cylinder/benchmark_graduated_cylinder_001 Aligned.usd put PhysicsRigidBodyAPI on <root>/entity, so
#   physics moves <obj>/entity and the root stays at the scene placement (contrast app/controllers/api_core.py
#   get_obj_world_pose:1026-1051, which reads <obj>/entity). Cavity (:257-263, :333-337), envelope (:76-77,
#   :324-330) and tilt (:304-310) all use those fixed matrices.
# - pour_volume.py:324-353: stray = outside both the cavity and the envelope at that update only (no latch; a
#   particle in the air or on the rim may still end in the cavity); pass = count in [min,max] and settled (last
#   settle_checks counts within settle_tol) and total == expected and upright and stray == 0, all on one update;
#   :411-412 CANCELED (StepOut) scores 0.
# - PKG/benchmark/config/llm_task/pour_50ml_into_graduated_cylinder_{g2_omnipicker,g1,arxone,agilex}/*/problems.json
#   (80 instances): "PourVolume": "liquid/entity/Particles|cylinder|jug|10080|12320|22500|6|10|5.0" with StepOut 2700
#   (10080-12320 particles = 45-55 ml at 224/ml); every scene uses those two assets. Checks run every 30 native steps
#   (benchmark/envs/pi_env.py:1036-1041). Asset bounds (pxr BBoxCache, implementer's reading; object_parameters.json
#   jug 0.1515 x 0.1043 x 0.09 m agrees): cylinder 0.12 x 0.12 x 0.20 m; jug body within 52 mm of its axis except
#   the handle, 90 mm tall, so "within about 2 cm" of the start is advice that keeps the jug's liquid inside the
#   75 mm envelope, not a checker number.
POUR_SPAWN_FRAME_NOTE = (
    "Pour checker frames (public checker source and asset structure; the same in every pour instance). PourVolume "
    "does not follow the containers as they move: it places the graduated cylinder's cavity and the jug's envelope "
    "(75 mm around the jug's axis, from 15 mm below to 130 mm above its base) at the two containers' starting poses, "
    "read from their scene placements, which the physics never moves, and every check counts the liquid's particles "
    "against those fixed volumes. (1) Never touch, push or tip the graduated cylinder: once it has moved, liquid "
    "really inside it is counted as outside its cavity and the stage cannot pass. Pour from above its mouth (about "
    "20 cm up) without contact. (2) Every particle not in the cylinder must be inside the jug's starting envelope: "
    "liquid left in a jug that is still held in the air, or set down elsewhere, counts as spilled. After pouring, set "
    "the jug back down upright on its starting spot (within about 2 cm), then release it and move the hand away. "
    "(3) Spill is judged at each check on its own, with nothing carried over: drops still in the air or on the "
    "cylinder's rim fail only the checks that see them and may still fall into the cylinder, but liquid on the table "
    "or on the cylinder's outer wall stays there and keeps every later check from passing. (4) The stage passes only "
    "at one check (every 30 native steps) where the cylinder holds 45-55 ml, its count has stayed within 10 particles "
    "(about 0.05 ml) over the last 6 checks, the total is unchanged and nothing is stray, so leave at least about 200 "
    "native steps of the stage's step limit after the jug is back in place. A stage that reaches its step limit "
    "scores 0.")
POUR_SKILLS = ("pour_50ml_into_graduated_cylinder",)

# robocoliseum.ink_overlap_note. Sources:
# - ASSETS/objects/benchmark/pen/benchmark_pen_009/pen_writer.py (the only pen in the 80 write scenes):
#   CONTACT_DISTANCE 0.005, FULL_WIDTH_DISTANCE 0.004, MIN_INK_WIDTH 0.0002, MAX_INK_WIDTH 0.0015 (:14-18); ink is
#   drawn only while the tip-to-paper-bbox distance <= 0.005 (:152-159), at the nearest bbox point (:166-168),
#   joined to the previous point while touching (:178-193); width full at <= 4 mm, linear to 0.2 mm at 5 mm
#   (_width_from_distance :543-556); the ink mesh vertices are the segment end caps (:437-474).
# - PKG/plugins/ader/action/custom/ink_overlap.py: precision = mean exp(-d^2/(2 sigma^2)) over ink vertices, d =
#   distance to the guide centreline minus guide_half_width (:349-350); coverage = per-stroke mean of a ramp
#   (full at nearest-ink distance - ink_half_width <= cov_full_dist, zero at cov_zero_dist), then mean over strokes
#   (:358-363); score = (precision*coverage)**quality_exponent (:365); latches at >= pass_score (:368-369, :336).
#   Guide points come from the authored writing_guide.json world transform, not the paper body (:219-222, :305-314).
# - problems.json of write_uppercase_letter_with_pen_{g2_omnipicker,g1,arxone,agilex} (80 instances):
#   "InkOverlap": "Ink/strokes|paper/entity/writing_template_<L>|0.85|0.002|0|0.0025|0.00075|0.0004|1.2|0.001";
#   the letters are T, G, B, O, A, I (16/16/16/8/16/8), with 1-3 strokes each, so a skipped stroke leaves coverage
#   <= 2/3 and the score <= 0.62.
# - Offline replay of the formula (fact review 2026-11-19, writing_guide.json of the 6 letters, pen end-cap
#   vertices at 0.8 mm spacing): every stroke offset along its own normal (sideways) scores 0.95 at 1.0 mm,
#   0.89-0.90 at 1.2 mm, 0.72-0.75 at 1.5 mm (precision ~0.90, coverage ~0.85), 0.45-0.52 at 2.0 mm. A stray dash
#   2 cm from a perfect T: 0.96 for 5 mm, 0.85 for 20 mm, 0.79 for 30 mm. A T offset 1.5 mm (0.73) with a second
#   pass on the centreline: coverage 1.0, score 0.94.
INK_OVERLAP_NOTE = (
    "Pen ink and the writing check (public pen asset script and checker source; the same in every write instance). "
    "The pen lays ink only while its tip is within 5 mm of the paper: full 1.5 mm width at 4 mm or closer, narrowing "
    "to 0.2 mm at 5 mm. Ink lands on the paper directly below the tip, and moving within that range draws a "
    "continuous line, including between strokes. The check compares this episode's ink with the guide strokes' "
    "centrelines: precision is the average, over all ink, of a Gaussian (sigma 2 mm) of its distance outside the "
    "1.5 mm guide band; coverage is, per stroke and then averaged over strokes, the share of the centreline with ink "
    "within about 0.4 mm (no credit beyond about 2.9 mm); score = (precision x coverage)^1.2. The stage passes at the "
    "first check (every 30 native steps) with score >= 0.85 and then stays passed. Replaying the formula offline on "
    "the guide letters, a trace whose every stroke is offset sideways by 1.0 mm scores about 0.95, by 1.2 mm about "
    "0.89 (barely passing) and by 1.5 mm about 0.73 (a clear fail): coverage drops fast once the ink is more than "
    "about 1 mm off the centreline. Every letter has at most 3 strokes, so a skipped stroke fails. Ink off the band "
    "lowers precision in proportion to its share of all ink: a short stray mark costs little, a long one (a few cm) "
    "can fail the check. So trace each stroke's centreline within about 1 mm with the tip at most 4 mm above the "
    "paper (touching is fine), cover the whole stroke, and lift the tip more than 5 mm between strokes and while "
    "repositioning. Going over a stroke that is already on its centreline adds nothing; a stroke drawn off the "
    "centreline regains its coverage from a second pass along the centreline, while the off-line ink still counts "
    "against precision. The scored guide is fixed in the world where the scene placed it, so do not push the paper.")
INK_SKILLS = ("write_uppercase_letter_with_pen",)


# robocoliseum.pour_primitive (p2b, 2026-11-19): one guidance line for the robocoliseum_pour tool on the crsemb pour
# notes task (matched like POUR_SPAWN_FRAME_NOTE, kind 'pour_primitive'). Asset facts (ASSETS
# objects/benchmark/measuring_jug/benchmark_measuring_jug_001/Aligned.usd and graduated_cylinder/
# benchmark_graduated_cylinder_001/Aligned.usd, collider bounds read with pxr, implementer's reading): the jug's
# upper shell flares to a lip at 47-68 mm from its axis on local +x at z 0.09 m, its lower shell's outer face is at
# ~54 mm and its base at z 0, so the spout-side wall is ~1-1.5 cm behind the lip and the base 9 cm below it; the
# handle is on local -x (x -0.0875..-0.043). The cylinder's wall colliders reach 28 mm from its axis up to the rim
# (z 0.2002); PourVolume measures inner_r 21.05 mm (run logs), so the keep-out default 0.04 m is the rim's outer
# radius plus 12 mm. No pour stopping angle is given: the initial particles fill the jug to 22.5 mm (r <= 40.3 mm,
# 1.32 mm spacing) but the fluid's rest offset (1 mm, i.e. 2 mm rest spacing) and mass (0.18 kg) imply a larger
# settled volume, and the quasi-static half-pour angle over that range is ~51-66 deg, too wide for a 45-55 ml window.
POUR_PRIMITIVE_NOTE = (
    "Pour tool (robocoliseum_pour): once the jug is lifted upright in the hand, measure its spout lip point and the "
    "graduated cylinder's mouth centre (rim top) in base_link from the current observation and preview "
    "robocoliseum_pour; it keeps the spout above the mouth while it tilts and tilts back, then moves away from the "
    "cylinder before lowering. The jug's wall is only about 1-1.5 cm behind its spout lip and its base about 9 cm "
    "below it, so give measured points on the jug's lower spout-side wall as held_points_m and raise "
    "descent_tilt_deg until the preview's keep-out margins are positive. The cylinder's rim is about 28 mm in "
    "outer radius. The poured volume is not measured: choose tilt_deg and hold_rows, then check the receipt and a "
    "fresh observation.")


def _crsemb_skill_note(task, skills, text):
    if not isinstance(task, str):
        return ""
    return text if any(task.startswith(prefix) and task[len(prefix):] in skills for prefix in P2A_PREFIXES) else ""


def pour_spawn_frame_note_text(task):
    """``robocoliseum.pour_spawn_frame_note``: the note for the crsemb pour notes task, else ''."""
    return _crsemb_skill_note(task, POUR_SKILLS, POUR_SPAWN_FRAME_NOTE)


def pour_primitive_note_text(task):
    """``robocoliseum.pour_primitive``: the robocoliseum_pour line for the crsemb pour notes task, else ''."""
    return _crsemb_skill_note(task, POUR_SKILLS, POUR_PRIMITIVE_NOTE)


def ink_overlap_note_text(task):
    """``robocoliseum.ink_overlap_note``: the note for the crsemb write-letter notes task, else ''."""
    return _crsemb_skill_note(task, INK_SKILLS, INK_OVERLAP_NOTE)


def skill(task, version="v1"):
    """The curated skill key of a task name, or None. ``version`` is ``robocoliseum.task_mechanism_notes_version``."""
    if not isinstance(task, str):
        return None
    if version in ("v2", "v3", "v4", "v5", "v6"):
        prefixes = V6_PREFIXES if version == "v6" else V4_PREFIXES if version in ("v4", "v5") else V2_PREFIXES
        return next((task[len(prefix):] for prefix, keys in prefixes.items()
                     if task.startswith(prefix) and task[len(prefix):] in keys), None)
    for prefix in PREFIXES:
        if task.startswith(prefix) and task[len(prefix):] in NOTES:
            return task[len(prefix):]
    return None


def notes_text(task, version="v1"):
    """Model-visible mechanism note for the task; '' when none is curated."""
    key = skill(task, version)
    notes = {"v2": NOTES_V2, "v3": NOTES_V3, "v4": NOTES_V4, "v5": NOTES_V5, "v6": NOTES_V6}.get(version, NOTES)
    return f"{HEADER}\n- {notes[key][0]}" if key else ""
