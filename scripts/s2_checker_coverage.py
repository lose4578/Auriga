"""Report-only: Season II checker kinds per prefix family and the evaluator notes that cover them.

Offline developer tool (round 2); never imported at runtime and never fails on gaps. Checker kinds such as
InkOverlap or the Wuji checkers have no notes by design, so a gap is listed, not an error.

Usage (Auriga environment):
    python scripts/s2_checker_coverage.py --genie36-root <genie_sim_v36 checkout> [--json]

For each covered Season II family (crsemb: ``<skill>_g2_omnipicker`` and the shared trash-can layout;
finemanip: the eight CTEK 90d layouts) it reads every instance's ``problems.json``, collects the checker
kinds the parser knows (``key == "<Kind>"`` in ``plugins/ader/action/action_parsing.py``), and lists, for the
newest notes family of that prefix, which kinds have a note and which do not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auriga.robot.backends.robocoliseum.evaluator_notes import S2_FAMILIES  # noqa: E402

PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")
CRSEMB_SKILLS = ("hang_cups_on_cup_tree", "keyboard_keycap_swap", "pour_50ml_into_graduated_cylinder",
                 "scrape_chicken_bone_into_bin", "write_uppercase_letter_with_pen")
CRSEMB_SHARED = {"open_short_trash_can_and_throw_garbage": "open_short_trash_can_and_throw_garbage_multi_robot"}
FINEMANIP = ("insert_building_block", "insert_coin_into_money_box", "insert_ethernet_cable",
             "insert_straw_into_milk_tea_cup", "install_bearing_shaft_seat5mm", "phone_packaging",
             "plug_charging_cable_into_phone", "put_the_cap_on_the_pen_new")
# Checker kind -> note keys that describe it (any one is enough).
KIND_NOTES = {
    "StepOut": ("stepout",), "ActionList": ("stages",), "ActionSetWaitAny": ("stages",), "PickUpOnGripper": ("pickup", "pickup_latched"), "LiftUp": ("liftup",),
    "Inside": ("inside",), "PushPull": ("pushpull",), "MixedRules": ("mixed",), "PlaceOnRivet": ("rivet",),
    "Hang": ("hang",), "PourVolume": ("pour_volume",), "InBBox": ("inbbox",), "PlugInserted": ("plug",),
    "ShaftInserted": ("shaft",), "InsidePrecise": ("inside_precise",), "CoverPrecise": ("cover_precise",),
    "PointInVolume": ("point_in_volume",), "Ontop": ("ontop",), "ThroughOpening": ("through_opening",),
}
# Stated by the dispatch-budget paragraph (dispatch_budget.py), not by a checker note.
OUTSIDE_NOTES = {"PolicyDispatchBudget": "dispatch_budget paragraph (robocoliseum.chunk_dispatch)"}
FAMILY_OF = {"crsemb": ("crsemb", "crsemb_v2"), "finemanip": ("finemanip", "finemanip_v2")}


def known_kinds(package):
    text = (package / "plugins/ader/action/action_parsing.py").read_text()
    return set(re.findall(r'key == "([A-Za-z]+)"', text))


def kinds_in(problem_text, kinds):
    return {kind for kind in kinds if re.search(rf'"{kind}"\s*:', problem_text)
            or re.search(rf'"(checker|name)"\s*:\s*"{kind}"', problem_text)}


def layouts(package):
    tasks = package / "benchmark/config/llm_task"
    result = {}
    for skill in CRSEMB_SKILLS:
        result[("crsemb", skill)] = tasks / f"{skill}_g2_omnipicker"
    for skill, directory in CRSEMB_SHARED.items():
        result[("crsemb", skill)] = tasks / directory
    for skill in FINEMANIP:
        result[("finemanip", skill)] = tasks / skill
    return result


def report(root):
    root = Path(root)
    package = root / PACKAGE if (root / PACKAGE).is_dir() else root
    kinds = known_kinds(package)
    families = {}
    for (prefix, skill), directory in layouts(package).items():
        found = set()
        problems = sorted(directory.glob("*/problems.json"))
        for path in problems:
            found |= kinds_in(path.read_text(), kinds)
        entry = families.setdefault(prefix, {})
        entry[skill] = dict(instances=len(problems), kinds=sorted(found))
    out = {}
    for prefix, skills in families.items():
        all_kinds = sorted({kind for value in skills.values() for kind in value["kinds"]})
        per_family = {}
        for name in FAMILY_OF[prefix]:
            notes = set(S2_FAMILIES[name])
            per_family[name] = dict(
                covered=[kind for kind in all_kinds if set(KIND_NOTES.get(kind, ())) & notes],
                without_note=[kind for kind in all_kinds if not set(KIND_NOTES.get(kind, ())) & notes
                              and kind not in OUTSIDE_NOTES],
                stated_elsewhere={kind: OUTSIDE_NOTES[kind] for kind in all_kinds if kind in OUTSIDE_NOTES})
        out[prefix] = dict(skills=skills, kinds=all_kinds, families=per_family)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--genie36-root", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = report(args.genie36_root)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    for prefix, value in result.items():
        print(f"[{prefix}] checker kinds: {', '.join(value['kinds'])}")
        for skill, entry in value["skills"].items():
            print(f"  {skill} ({entry['instances']} instances): {', '.join(entry['kinds'])}")
        for name, entry in value["families"].items():
            print(f"  notes family {name}: without note: {', '.join(entry['without_note']) or 'none'}")
    return 0  # report-only: gaps never fail


if __name__ == "__main__":
    raise SystemExit(main())
