"""scripts/robocasa_early_stop_eval.py: the offline evaluation of the slow-progress stop (robocasa.motion_early_stop).

Receipts mode on recorded runs written as Codex writes codex-raw.jsonl (one robot_action call and its reply per
execute): which motions are evaluated (the executor's slow_progress_model, never a contact-seeking sub-step), which count
as successful or failed, the conservative distance bound on each side, the counts, the steps beyond the bound and the
run discovery. Traces mode on progress traces the real MotionExecutor writes in the replay mode 'observe': the exact
stop, the false stops and the steps saved, and other constants. The CLI writes the report. CPU only.
"""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from auriga.robot.backends.robocasa import step_costs as C
from scripts import robocasa_early_stop_eval as evaluation
from test_robocasa_early_stop import BOUND, CreepArm, armed, run_move


def move(ok, steps, travelled, error, reason=None, kind="move", path="cartesian", **extra):
    return dict(index=0, kind=kind, ok=ok, reason=reason, steps=steps, travelled_m=travelled, position_error_m=error,
                path_kind=path, **extra)


def sub(step, ok, steps, travelled, error, reason=None, path="cartesian"):
    return dict(step=step, ok=ok, reason=reason, steps=steps, travelled_m=travelled, position_error_m=error,
                path_kind=path)


def write_run(directory, calls):
    """A recorded run directory: codex-raw.jsonl with one tool call and its reply per (tool, arguments, display)."""
    directory.mkdir(parents=True)
    lines = []
    for number, (tool, arguments, display) in enumerate(calls):
        lines.append(dict(direction="received", message=dict(id=number, method="item/tool/call",
                                                            params=dict(threadId="thread", tool=tool,
                                                                        arguments=arguments))))
        lines.append(dict(direction="sent", message=dict(id=number, result=dict(success=True, contentItems=[
            dict(type="inputText", text=json.dumps(display))]))))
    (directory / "codex-raw.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return directory


def execute(*stages):
    return ("robot_action", {"stages": []}, dict(status="failed", reason=None, executed_native_steps=0,
                                                 result=dict(stages=list(stages))))


def bound(model, distance):
    return C.slow_progress_bound(model, distance)["overdue_after_steps"]


class ReceiptModeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_counts_bounds_and_which_motions_are_evaluated(self):
        slow_ok = move(True, 150, 0.2, 0.005)                    # successful, priced at 0.195 m: past its bound
        quick_ok = move(True, 40, 0.2, 0.005)
        blocked = move(False, 200, 0.1, 0.15, "blocked_or_stalled")  # failed, priced at 0.25 m
        short = move(False, 60, 0.1, 0.15, "blocked_or_stalled")
        grasp = dict(index=1, kind="grasp", ok=False, reason="pregrasp_blocked_or_stalled", steps=[
            dict(step="open", ok=True, gripper_steps=15),
            sub("pregrasp", False, 250, 0.05, 0.2, "blocked_or_stalled", path="joint"),
            dict(step="backoff", ok=True, distance_m=0.03, travelled_m=0.03)])
        place = dict(index=2, kind="place", ok=True, reason=None, steps=[
            sub("preplace", True, 30, 0.08, 0.004), sub("lower", False, 290, 0.05, 0.03, "stopped_by_resistance"),
            dict(step="release", ok=True, gripper_steps=15), sub("retreat", True, 20, 0.08, 0.004)])
        lift = dict(index=3, kind="grasp", ok=True, reason=None, steps=[
            sub("approach", False, 280, 0.05, 0.01, "stopped_by_resistance"), sub("lift", True, 20, 0.08, 0.002)])
        line = move(True, 90, 0.12, 0.08, "stopped_by_resistance", kind="line")
        lost = move(False, 140, 0.05, 0.1, "grip_lost_during_move")
        unreachable = dict(index=0, kind="move", ok=False, reason="target_unreachable", steps=0)
        run = write_run(self.root / "runs" / "a", [
            execute(slow_ok, quick_ok), execute(blocked, short, grasp), execute(place, lift, line, lost, unreachable),
            ("robot_action", {"mode": "preview", "stages": []}, dict(status="planned", result=dict(stages=[blocked]))),
            ("robot_observe", {}, dict(status="ok"))])
        report = evaluation.evaluate_receipts([run])
        totals = report["totals"]
        # Successful: the two moves, preplace, retreat, lift and the line (approach and lower are never evaluated).
        self.assertEqual((totals["successful"], totals["successful_past_bound"]), (6, 1))
        self.assertEqual(report["successful_past_bound"][0]["steps"], 150)
        self.assertEqual(report["successful_past_bound"][0]["overdue_after_steps"], bound("free_cartesian", 0.195))
        # Failed: the two blocked moves and the joint-path pregrasp, each priced at its farthest planned distance.
        expected = [max(0, 200 - bound("free_cartesian", 0.25)), 0, max(0, 250 - bound("free_joint", 0.25))]
        self.assertEqual((totals["failed"], totals["failed_steps"]), (3, 510))
        self.assertEqual(totals["steps_beyond_bound"], sum(expected))
        self.assertEqual(totals["failed_past_bound"], sum(1 for value in expected if value))
        self.assertEqual(report["neither"], {"grip_lost_during_move": 1, "target_unreachable": 1})
        self.assertEqual(set(report["by_model"]), {"free_cartesian", "free_joint", "lift", "line"})
        self.assertEqual(report["by_model"]["line"]["successful"], 1)
        self.assertEqual(report["recorded_stall_guard_fired_by"], {})
        self.assertAlmostEqual(totals["successful_past_bound_rate"], round(1 / 6, 5))

    def test_other_constants_and_run_discovery(self):
        write_run(self.root / "batch" / "runs" / "a", [execute(move(True, 150, 0.2, 0.005))])
        write_run(self.root / "batch" / "runs" / "b", [execute(move(True, 40, 0.2, 0.005))])
        runs = evaluation.run_directories([self.root / "batch", self.root / "batch" / "runs" / "a"])
        self.assertEqual([run.name for run in runs], ["a", "b"])
        self.assertEqual(evaluation.evaluate_receipts(runs)["totals"]["successful_past_bound"], 1)
        loose = evaluation.evaluate_receipts(runs, p90_factor=2.0, min_overdue_steps=150)
        self.assertEqual((loose["totals"]["successful_past_bound"], loose["constants"]),
                         (0, dict(p90_factor=2.0, min_overdue_steps=150)))

    def test_a_run_recorded_with_the_switch_reports_its_stops(self):
        stopped = move(False, 125, 0.11, 0.19, "blocked_or_stalled",
                       stall_guard=dict(window_steps=25, min_progress_m=0.002, fired_by="slow_progress"))
        run = write_run(self.root / "a", [execute(stopped)])
        self.assertEqual(evaluation.evaluate_receipts([run])["recorded_stall_guard_fired_by"], {"slow_progress": 1})


class TraceModeTests(unittest.TestCase):
    def test_the_rule_on_traces_of_the_real_executor_and_the_cli(self):
        records = []
        run_move(CreepArm(creep_from=1.1, creep=0.01), early_stop=armed(observe=True), trace=records)    # fails
        run_move(CreepArm(), early_stop=armed(observe=True), trace=records)                              # arrives
        run_move(CreepArm(creep_from=1.1, creep=0.03), early_stop=armed(observe=True), trace=records)    # slow, arrives
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / "replay"
            work.mkdir()
            (work / evaluation.TRACE_FILE).write_text(
                json.dumps({"motion_patch": {}}) + "\n" + "".join(json.dumps(record) + "\n" for record in records))
            report = evaluation.evaluate_traces([directory])
            self.assertEqual(report["motions"], 3)
            totals = report["totals"]
            self.assertEqual((totals["successful"], totals["successful_past_bound"]), (2, 0))
            self.assertEqual((totals["failed"], totals["failed_past_bound"], totals["steps_beyond_bound"]),
                             (1, 1, 300 - BOUND))
            self.assertEqual(report["failed_stopped"][0]["stop_at"], BOUND)
            # Other constants of the same rule move the stop; a bound past the cap never stops.
            failing = records[0]
            self.assertEqual(evaluation.trace_stop(failing)[0], BOUND)
            self.assertEqual(evaluation.trace_stop(failing, min_overdue_steps=120)[0], math.ceil(44.6 + 120))
            self.assertIsNone(evaluation.trace_stop(failing, p90_factor=6.0)[0])
            # A bound so loose that the slow motion's projection never matters stops nothing.
            self.assertEqual(evaluation.evaluate_traces([directory], p90_factor=6.0)["totals"]["failed_past_bound"], 0)
            output, path = io.StringIO(), Path(directory) / "report.json"
            with contextlib.redirect_stdout(output):
                self.assertEqual(evaluation.main(["traces", str(work), "--json", str(path)]), 0)
            self.assertIn("traces mode", output.getvalue())
            self.assertEqual(json.loads(path.read_text())["totals"], totals)

    def test_a_line_stopped_on_resistance_after_its_fraction_is_successful(self):
        record = dict(model="line", ok=False, reason="stopped_by_resistance", travelled_m=0.12, accept_travel_m=0.1)
        self.assertEqual(evaluation.trace_outcome(record), "success")
        self.assertEqual(evaluation.trace_outcome(dict(record, travelled_m=0.05)), "failed")
        self.assertEqual(evaluation.trace_outcome(dict(record, reason="grip_lost")), "other")


if __name__ == "__main__":
    unittest.main()
