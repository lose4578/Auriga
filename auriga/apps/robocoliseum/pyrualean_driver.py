"""Use PyRUA's public session injection with trusted local native process liveness."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from auriga.apps.robocoliseum.policy_lifecycle import OwnedBenchmark
from auriga.apps.robocoliseum.protocol import load_case


def run_public_episode(play, host, args, case: dict):
    """Keep parser/options/prompt/tool loop native; own one external simulator session."""
    cell = host.cell_from_args(args)
    options = play.episode_options(args, "robocoliseum", host)
    session = host.Session(cell, args.out.resolve(), **host.boot_options(args))
    session.benchmark = OwnedBenchmark(session.benchmark, case, case["run_dir"])
    try:
        # This is the same public boot_options session injection used by
        # PyRUA's online host. No planner option or budget is rewritten.
        return play.play_episode(cell, args.out.resolve(), **dict(options, boot_options={"session": session}))
    finally:
        # Public stop_all suppresses daemon stop errors after recording results.
        with contextlib.suppress(Exception):
            session.stop()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    separator = argv.index("--") if "--" in argv else len(argv)
    wrapper = argparse.ArgumentParser(description=__doc__)
    wrapper.add_argument("--case-file", required=True)
    options = wrapper.parse_args(argv[:separator])
    case = load_case(options.case_file, check_paths=False)
    if case["condition"] != "pyrualean":
        raise ValueError("pyrualean_driver_requires_pyrualean_case")
    from pyrualean import play
    parser, host = play.build_parser("robocoliseum")
    args = parser.parse_args(argv[separator + 1:])
    if (args.robot != "robocoliseum" or args.task != case["task"]
            or args.out.resolve() != Path(case["run_dir"]).resolve() / "policy"
            or args.port != case["policy"]["port"]):
        raise ValueError("pyrualean_driver_case_mismatch")
    result = run_public_episode(play, host, args, case)
    print(json.dumps({key: result.get(key) for key in (
        "arm", "status", "environment_success", "finish", "tool_turns", "stateful_calls", "env_steps", "policy_wall_s")},
        ensure_ascii=False))
    return 0 if result["status"] not in ("boot_error", "error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
