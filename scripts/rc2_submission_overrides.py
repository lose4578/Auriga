"""Print the robocoliseum overrides that make a local RC2 runner job submission-compliant.

The operator-side RC2 runner (``rc2_smoke.py``, not part of this repository) merges ``RC2_RC_OVERRIDES`` (a JSON
object) into the ``robocoliseum`` section of its Level-C template case, then applies the ``embodiments.d/<emb>.json``
entry (``rc``, then the ``keep_overrides`` keys of the overrides again). Its ``features`` and ``model`` sections are
the template's (actor unsandboxed, ``model.native_memories=false``) and the runner gives every case a fresh
``<run>/memory`` grasp-memory directory. This script builds, per coverage short name of a ``coverage_tasks.json``
file (``{"tasks": [{"short", "genie_task", "sub_task", "embodiment", "coverage_instances", ...}]}``):

1. the ``robocoliseum`` section of ``configs/robocoliseum-submission-s2.json`` without deployment bindings
   (``host``, ``port``, ``ik_solver_config``, ``control_binding``: the runner and the entry set them);
2. the robot's overlay from ``configs/robocoliseum-submission-s2-profiles.json`` (same keys left out);
3. the off value of every option ``auriga/core/submission_compliance.FORBIDDEN_OPTIONS`` lists, because the
   template turns some of them on (``stage_budget``, ``wait_until_check``, Season I evaluator notes);
4. ``submission_compliance: true`` and, unless ``--no-waiver`` (a host where the sandbox starts),
   ``submission_allow_unsandboxed_actor: true``: the explicit local-estimation waiver, which the runner records in
   ``smoke.json`` (``rc_overrides``) and Auriga in the run manifest (``submission_file_access``).

``--embodiments-dir`` compares the result with the runner's entries and reports every key the entry would set to a
different value (the entry wins unless the key is in ``keep_overrides``); ``blocking`` ones make the compliant launch
fail (a forbidden option on, or ``keepalive_hold_s`` above the 85 s hosted answer budget: the libuipc and Newton
entries set 100 and 110). The exit code is 2 when any job has a blocking conflict.

Usage (from an Auriga checkout; never edits runner files):

    python scripts/rc2_submission_overrides.py --coverage coverage_tasks.json g2op-hang      # one JSON object
    python scripts/rc2_submission_overrides.py --coverage coverage_tasks.json --all --summary
    python scripts/rc2_submission_overrides.py --coverage coverage_tasks.json --jobs --batch sub1 \\
        --rev <rev> --worktree <worktree> --route primary [--instances 0,1,2] [--embodiments-dir DIR] g2op-hang
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/robocoliseum-submission-s2.json"
PROFILES = ROOT / "configs/robocoliseum-submission-s2-profiles.json"
# Deployment bindings the runner or its embodiment entry sets (relative paths in the shipped files).
DEPLOYMENT_KEYS = ("host", "port", "ik_solver_config", "control_binding", "ik_sdk")
WAIVER = "submission_allow_unsandboxed_actor"


def _forbidden():
    sys.path.insert(0, str(ROOT))
    from auriga.core.submission_compliance import FORBIDDEN_OPTIONS, HOSTED_ANSWER_BUDGET_S
    return FORBIDDEN_OPTIONS, HOSTED_ANSWER_BUDGET_S


def overrides_for(embodiment, *, waiver=True):
    """RC2_RC_OVERRIDES object for one runner embodiment name; KeyError when no profile matches."""
    forbidden, _ = _forbidden()
    base = json.loads(BASE.read_text())
    profiles = json.loads(PROFILES.read_text())["profiles"]
    name = embodiment
    if name not in profiles:
        raise KeyError(f"no submission profile for runner embodiment {embodiment!r} (profiles: {sorted(profiles)})")
    rc = dict(base["robocoliseum"])
    rc.update(profiles[name]["robocoliseum"])
    for key in DEPLOYMENT_KEYS:
        rc.pop(key, None)
    rc.update({option: off for option, off in forbidden})
    rc["submission_compliance"] = True
    if waiver:
        rc[WAIVER] = True
    return dict(sorted(rc.items())), name


def entry_conflicts(overrides, entry):
    """Keys the runner entry sets after the overrides to another value: [{key, override, entry, blocking}]."""
    forbidden, budget = _forbidden()
    off = dict(forbidden)
    keep = set(entry.get("keep_overrides") or ())
    found = []
    for key, value in sorted((entry.get("rc") or {}).items()):
        if key in keep or (isinstance(value, str) and "{" in value):
            continue  # re-applied from the overrides, or a deployment path template
        mine = overrides.get(key)
        blocking = (key in off and value != off[key]) or (key == "keepalive_hold_s" and float(value) > budget)
        if key in overrides and mine != value or blocking:
            found.append({"key": key, "override": mine, "entry": value, "blocking": bool(blocking)})
    return found


def build(task, *, waiver=True, embodiments_dir=None):
    overrides, profile = overrides_for(task["embodiment"], waiver=waiver)
    item = {"short": task["short"], "task": task["genie_task"], "sub": task["sub_task"], "emb": task["embodiment"],
            "profile": profile, "keepalive_s": overrides["keepalive_hold_s"], "overrides": overrides}
    if embodiments_dir is not None:
        path = Path(embodiments_dir) / (task["embodiment"] + ".json")
        item["entry_conflicts"] = entry_conflicts(overrides, json.loads(path.read_text())) if path.is_file() else [
            {"key": None, "override": None, "entry": f"missing {path}", "blocking": True}]
    return item


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coverage", required=True, help="coverage_tasks.json (runner format)")
    parser.add_argument("shorts", nargs="*", help="coverage short names (e.g. g2op-hang)")
    parser.add_argument("--all", action="store_true", help="every task of the coverage file")
    parser.add_argument("--no-waiver", action="store_true",
                        help="leave out submission_allow_unsandboxed_actor (only where the actor sandbox starts)")
    parser.add_argument("--embodiments-dir", help="the runner's embodiments.d directory: report entry conflicts")
    parser.add_argument("--summary", action="store_true", help="one line per short: profile, keepalive, conflicts")
    parser.add_argument("--jobs", action="store_true", help="print runner jobs.jsonl lines instead")
    parser.add_argument("--batch")
    parser.add_argument("--arm", default="submission")
    parser.add_argument("--rev")
    parser.add_argument("--worktree")
    parser.add_argument("--route", default="primary")
    parser.add_argument("--model", default=None, help="job model (default: the submission config's model.name)")
    parser.add_argument("--genie", default=None, help="job genie tree (v36|v37); default: the runner's default")
    parser.add_argument("--instances", default=None, help="comma list; default: the task's coverage_instances")
    args = parser.parse_args(argv)
    tasks = {task["short"]: task for task in json.loads(Path(args.coverage).read_text())["tasks"]}
    shorts = list(tasks) if args.all else args.shorts
    unknown = [short for short in shorts if short not in tasks]
    if not shorts or unknown:
        parser.error("unknown or no short names: " + ",".join(unknown) + " (known: " + ",".join(tasks) + ")")
    if args.jobs and not (args.batch and args.rev and args.worktree):
        parser.error("--jobs needs --batch, --rev and --worktree")
    model = args.model or json.loads(BASE.read_text())["model"]["name"]
    blocked = False
    for short in shorts:
        task = tasks[short]
        item = build(task, waiver=not args.no_waiver, embodiments_dir=args.embodiments_dir)
        blocked = blocked or any(found["blocking"] for found in item.get("entry_conflicts", ()))
        if args.jobs:
            instances = ([int(value) for value in args.instances.split(",")] if args.instances
                         else task.get("coverage_instances", [0, 1, 2]))
            for instance in instances:
                job = dict(name=f"{args.batch}-{short}-i{instance}", batch=args.batch, arm=args.arm, short=short,
                           task=item["task"], sub=item["sub"], emb=item["emb"], instance=instance, rev=args.rev,
                           worktree=args.worktree, route=args.route, model=model, keepalive_s=item["keepalive_s"],
                           kit_scripting_shim=task.get("kit_scripting_shim", False), overrides=item["overrides"])
                if args.genie:
                    job["genie"] = args.genie
                print(json.dumps(job))
        elif args.summary:
            conflicts = item.get("entry_conflicts")
            print(json.dumps({"short": short, "emb": item["emb"], "profile": item["profile"],
                              "keepalive_s": item["keepalive_s"],
                              **({"entry_conflicts": conflicts} if conflicts is not None else {})}))
        elif len(shorts) == 1:
            print(json.dumps(item["overrides"]))
        else:
            print(json.dumps({"short": short, "overrides": item["overrides"]}))
    return 2 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
