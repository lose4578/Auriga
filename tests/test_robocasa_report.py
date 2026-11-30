"""RoboCasa report math: first attempt only, fixed denominators, 18/16/16 weighting and baseline pairing."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from auriga.apps.library.scoring import classify_episode_result
from scripts import benchmark_group as group
from scripts import robocasa_report as report
from support.robocasa_runs import episode_summary, fake_robocasa_run


def write_summary(run, outcome):
    """Only the summary the gateway finishes with; enough for the report, which reads nothing else."""
    run.mkdir(parents=True)
    raw, status = episode_summary(outcome)
    (run / "summary.json").write_text(json.dumps({**classify_episode_result(raw, status), "status": status}))


class RoboCasaReportCheck(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def manifest(self, cells, name="queue-manifest.json", **extra):
        protocol = [dict(case_id=f"{task}__target__g{seed}__l0", task=task, category=category, split="target",
                         seed=seed, layout_id=0, variant="target", eval_seed=seed) for task, seed, category in cells]
        cases = [dict(cwd="/checkout", run_dir=str(self.root / "runs" / row["case_id"]), task=row["task"],
                      seed=row["seed"], layout_id=0, title="fixture",
                      tag=["robocasa365-target50-dev", row["case_id"], "auriga", row["category"]]) for row in protocol]
        document = dict(benchmark_group="robocasa365-target50-dev", protocol_cases=protocol, cases=cases,
                        reference_protocol=dict(reporting=dict(category_weights=dict(atomic=18, composite_seen=16,
                                                                                     composite_unseen=16))))
        document.update(extra)
        path = self.root / name
        path.write_text(json.dumps(document))
        return path, {row["case_id"]: Path(case["run_dir"]) for row, case in zip(protocol, cases)}

    def test_first_attempt_fixed_denominator_and_category_weighting(self):
        cells = [("OpenDrawer", 1, "atomic"), ("OpenDrawer", 2, "atomic"), ("CloseFridge", 1, "atomic"),
                 ("CloseFridge", 2, "atomic"), ("StirVegetables", 1, "composite_seen"),
                 ("StirVegetables", 2, "composite_seen"), ("WaffleReheat", 1, "composite_unseen"),
                 ("WaffleReheat", 2, "composite_unseen")]
        path, runs = self.manifest(cells)
        write_summary(runs["OpenDrawer__target__g1__l0"], "success")
        write_summary(runs["OpenDrawer__target__g2__l0"], "success")
        write_summary(runs["CloseFridge__target__g1__l0"], "failure")
        write_summary(runs["CloseFridge__target__g2__l0"], "render_corrupted")
        # A successful retry of the corrupted first attempt is never read.
        write_summary(runs["CloseFridge__target__g2__l0"].with_name("CloseFridge__target__g2__l0.oom-retry-01"), "success")
        write_summary(runs["StirVegetables__target__g1__l0"], "success")
        runs["WaffleReheat__target__g2__l0"].mkdir(parents=True)
        (runs["WaffleReheat__target__g2__l0"] / "summary.json").write_text("{")
        write_summary(runs["WaffleReheat__target__g1__l0"], "failure")
        before = {item: item.read_bytes() for item in self.root.rglob("*") if item.is_file()}
        result = report.build_report(path)
        aggregate = result["aggregate"]
        self.assertEqual((aggregate["cells"], aggregate["successes"], aggregate["scored"], aggregate["unscored"]), (8, 3, 5, 3))
        self.assertEqual((aggregate["success_rate"], aggregate["scored_coverage"], aggregate["scored_only_success_rate"]),
                         (3 / 8, 5 / 8, 3 / 5))
        self.assertFalse(aggregate["complete"])
        self.assertIsNone(aggregate["full_task_set"])                  # the manifest declares no task counts
        process = result["process"]
        self.assertEqual(process["episodes"], 6)                         # missing and unreadable cells excluded
        self.assertEqual(process["termination_reasons"], {"actor_no_progress": 2, "native_episode_ended": 3,
                                                          "robot_render_corrupted": 1})
        self.assertEqual((process["model_completions"]["recorded"], process["model_completions"]["mean"]), (6, 30.0))
        self.assertEqual(process["served_models"], {"gpt-6.2-astra": 180})
        rates = {task["task"]: task["success_rate"] for task in result["tasks"]}
        self.assertEqual(rates, dict(OpenDrawer=1.0, CloseFridge=0.0, StirVegetables=.5, WaffleReheat=0.0))
        self.assertEqual({name: value["task_mean_success_rate"] for name, value in result["categories"].items()},
                         dict(atomic=.5, composite_seen=.5, composite_unseen=0.0))
        self.assertAlmostEqual(aggregate["weighted_success_rate"], (18 * .5 + 16 * .5 + 16 * 0) / 50)
        self.assertIsNone(aggregate["weighted_unavailable_reason"])
        self.assertEqual(result["outcomes"], dict(missing=1, scored_failure=2, scored_success=3,
                                                  unreadable=1, unscored_infrastructure=1))
        self.assertEqual([(item["code"], item["case_id"]) for item in result["diagnostics"]],
                         [("first_attempt_missing", "StirVegetables__target__g2__l0"),
                          ("first_attempt_unreadable", "WaffleReheat__target__g2__l0")])
        corrupted = next(cell for cell in result["cells"] if cell["case_id"] == "CloseFridge__target__g2__l0")
        self.assertEqual((corrupted["outcome"], corrupted["success"]), ("unscored_infrastructure", None))
        self.assertEqual(before, {item: item.read_bytes() for item in self.root.rglob("*") if item.is_file()})
        declared = dict(reporting=dict(category_weights=dict(atomic=18, composite_seen=16, composite_unseen=16)),
                        reference_protocol=dict(categories=dict(atomic=18, composite_seen=16, composite_unseen=16)))
        path, _ = self.manifest(cells, name="declared.json", reference_protocol=declared)
        self.assertIs(report.build_report(path)["aggregate"]["full_task_set"], False)   # 2 + 1 + 1 of 50 tasks
        # A panel that lacks a weighted category reports no weighted rate rather than a re-normalized one.
        path, runs = self.manifest(cells[:4], name="atomic-only.json")
        partial = report.build_report(path)["aggregate"]
        self.assertIsNone(partial["weighted_success_rate"])
        self.assertIn("composite_seen", partial["weighted_unavailable_reason"])

    def test_weighting_equals_the_v1_formula_and_the_task_mean_on_the_t340_panel(self):
        definition = json.loads((group.ROOT / "benchmarks/robocasa365-target50-dev/group.json").read_text())
        with (group.ROOT / "benchmarks/robocasa365-target50-dev/cases.csv").open(newline="") as stream:
            source = list(csv.DictReader(stream))
        rows, _ = group._robocasa_cases("robocasa365-target50-dev", definition, source, None, self.root / "unused",
                                        pi05=False, config=None, partition=None)
        panel = group._robocasa_selection(json.loads(
            (group.ROOT / "benchmarks/robocasa365-target50-dev/partition-t340.json").read_text()), "robocasa365-target50-dev", rows)
        path, runs = self.manifest([(row["task"], row["seed"], row["category"]) for row in panel],
                                   reference_protocol=definition)
        outcomes = {}
        for row in panel:
            outcomes[row["case_id"]] = "success" if (row["seed"] + len(row["task"])) % 3 else "failure"
            write_summary(runs[row["case_id"]], outcomes[row["case_id"]])
        aggregate = report.build_report(path)["aggregate"]
        per_task = {}
        for row in panel:
            per_task.setdefault((row["category"], row["task"]), []).append(outcomes[row["case_id"]] == "success")
        means = {name: [sum(values) / len(values) for (category, _), values in per_task.items() if category == name]
                 for name in ("atomic", "composite_seen", "composite_unseen")}
        expected = (18 * sum(means["atomic"]) / 18 + 16 * sum(means["composite_seen"]) / 16
                    + 16 * sum(means["composite_unseen"]) / 16) / 50
        self.assertAlmostEqual(aggregate["weighted_success_rate"], expected)
        # With every Target50 task present, 18/16/16 weighting is the plain mean of the 50 per-task rates.
        self.assertAlmostEqual(aggregate["weighted_success_rate"],
                               math.fsum(sum(values) / len(values) for values in per_task.values()) / 50)
        self.assertTrue(aggregate["full_task_set"])
        self.assertTrue(aggregate["complete"])
        self.assertEqual(aggregate["cells"], 340)
        self.assertEqual(aggregate["successes"], sum(value == "success" for value in outcomes.values()))

    def baseline(self, rows, name="baseline.csv", fields=("task", "seed", "success")):
        path = self.root / name
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    def test_pairing_counts_discordant_cells_and_keeps_unknowns_out(self):
        cells = [("OpenDrawer", 1, "atomic"), ("OpenDrawer", 2, "atomic"), ("StirVegetables", 1, "composite_seen"),
                 ("StirVegetables", 2, "composite_seen"), ("WaffleReheat", 1, "composite_unseen"),
                 ("WaffleReheat", 2, "composite_unseen"), ("CloseFridge", 1, "atomic")]
        path, runs = self.manifest(cells)
        for case_id, outcome in (("OpenDrawer__target__g1__l0", "success"), ("OpenDrawer__target__g2__l0", "success"),
                                 ("StirVegetables__target__g1__l0", "failure"), ("StirVegetables__target__g2__l0", "failure"),
                                 ("WaffleReheat__target__g1__l0", "render_corrupted"),
                                 ("WaffleReheat__target__g2__l0", "success"), ("CloseFridge__target__g1__l0", "success")):
            write_summary(runs[case_id], outcome)
        baseline = self.baseline([("OpenDrawer", 1, "1"), ("OpenDrawer", 2, "false"), ("StirVegetables", 1, "True"),
                                  ("StirVegetables", 2, "0"), ("WaffleReheat", 1, "1"), ("CloseFridge", 1, ""),
                                  ("PanTransfer", 9, "1")])
        pairing = report.build_report(path, baseline=baseline)["pairing"]
        self.assertEqual((pairing["paired"], pairing["both_success"], pairing["candidate_only"],
                          pairing["baseline_only"], pairing["both_failure"]), (4, 1, 1, 1, 1))
        self.assertEqual((pairing["candidate_successes"], pairing["baseline_successes"], pairing["net"]), (2, 2, 0))
        self.assertEqual(pairing["mcnemar_exact_p"], 1.0)
        self.assertEqual((pairing["protocol_cells_in_baseline"], pairing["protocol_cells_without_baseline"],
                          pairing["baseline_cells_outside_protocol"], pairing["unknown_baseline"],
                          pairing["unscored_candidate"]), (6, 1, 1, 1, 1))
        self.assertEqual(pairing["fixed_denominator"], dict(cells=6, candidate_successes=3, baseline_successes=3))
        self.assertEqual(pairing["discordant"], [dict(task="OpenDrawer", seed=2, candidate=True, baseline=False),
                                                 dict(task="StirVegetables", seed=1, candidate=False, baseline=True)])
        self.assertEqual({name: value["paired"] for name, value in pairing["categories"].items()},
                         dict(atomic=2, composite_seen=2))
        self.assertEqual(report.mcnemar_exact_p(3, 0), .25)
        self.assertAlmostEqual(report.mcnemar_exact_p(5, 1), 14 / 64)
        self.assertEqual(report.mcnemar_exact_p(0, 0), 1.0)
        # Any named success column works, for example a historical per-cell export.
        historical = self.baseline([("OpenDrawer", 1, "x", "0")], name="historical.csv",
                                   fields=("task", "seed", "v1_success", "rerun_success"))
        pairing = report.build_report(path, baseline=historical, baseline_column="rerun_success")["pairing"]
        self.assertEqual((pairing["paired"], pairing["candidate_only"]), (1, 1))
        for index, (rows, fields, error) in enumerate((
                ([("OpenDrawer", 1, "1"), ("OpenDrawer", 1, "0")], ("task", "seed", "success"), "duplicate"),
                ([("OpenDrawer", 1, "maybe")], ("task", "seed", "success"), "1/0/true/false"),
                ([("OpenDrawer", "one", "1")], ("task", "seed", "success"), "integer"),
                ([("OpenDrawer", 1)], ("task", "seed"), "columns"))):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                report.read_baseline(self.baseline(rows, name=f"invalid-{index}.csv", fields=fields))

    def test_queue_records_are_cross_checked_without_replacing_the_first_attempt(self):
        cells = [("OpenDrawer", 1, "atomic"), ("StirVegetables", 1, "composite_seen"), ("WaffleReheat", 1, "composite_unseen")]
        path, runs = self.manifest(cells)
        for case_id, outcome in (("OpenDrawer__target__g1__l0", "render_corrupted"),
                                 ("StirVegetables__target__g1__l0", "success"), ("WaffleReheat__target__g1__l0", "failure")):
            write_summary(runs[case_id], outcome)
        first = lambda case_id: dict(attempt_number=1, case=dict(run_dir=str(runs[case_id])))
        retry = dict(attempt_number=2, case=dict(run_dir=str(runs["OpenDrawer__target__g1__l0"]) + ".oom-retry-01"))
        state = dict(logical_tasks={
            "a": dict(attempts=[retry, first("OpenDrawer__target__g1__l0")], first_attempt_outcome="unscored_infrastructure",
                      final_attempt_outcome="scored_success", status="exited"),
            "b": dict(attempts=[first("StirVegetables__target__g1__l0")], first_attempt_outcome="scored_failure",
                      final_attempt_outcome="scored_failure", status="exited")})
        queue = self.root / "queue"
        queue.mkdir()
        (queue / "state.json").write_text(json.dumps(state))
        result = report.build_report(path, queue_output=queue)
        cells = {cell["case_id"]: cell for cell in result["cells"]}
        corrupted = cells["OpenDrawer__target__g1__l0"]
        self.assertEqual((corrupted["outcome"], corrupted["queue_attempts"], corrupted["queue_final_attempt_outcome"]),
                         ("unscored_infrastructure", 2, "scored_success"))
        self.assertEqual(result["aggregate"]["successes"], 1)  # The retry's success never counts.
        self.assertEqual([(item["code"], item["case_id"]) for item in result["diagnostics"]],
                         [("queue_first_attempt_outcome_differs", "StirVegetables__target__g1__l0"),
                          ("cell_not_launched_by_queue", "WaffleReheat__target__g1__l0")])

    def test_first_launch_strict_is_primary_and_first_verdict_and_relaunches_come_from_the_queue(self):
        cells = [("OpenDrawer", 1, "atomic"), ("CloseFridge", 1, "atomic"), ("StirVegetables", 1, "composite_seen"),
                 ("WaffleReheat", 1, "composite_unseen")]
        path, runs = self.manifest(cells)
        # Launch order per cell; relaunches live in opaque sibling directories the queue records.
        plan = {"OpenDrawer__target__g1__l0": ["render_corrupted_pre_start", "success"],
                "CloseFridge__target__g1__l0": ["render_corrupted_pre_start", "render_corrupted_pre_start", "failure"],
                "StirVegetables__target__g1__l0": ["render_corrupted"],
                "WaffleReheat__target__g1__l0": ["success"]}
        signature = "robot_render_corrupted:"
        logical = {}
        for index, (case_id, outcomes) in enumerate(plan.items()):
            attempts = []
            for number, outcome in enumerate(outcomes, start=1):
                run = runs[case_id] if number == 1 else self.root / "runs" / f"c{index:06d}{number:06d}"
                write_summary(run, outcome)
                failed = outcome.startswith("render_corrupted")
                attempts.append(dict(attempt_number=number, case=dict(run_dir=str(run)), status="exited",
                                     oom_evidence=dict(signature=signature) if failed else None,
                                     retry_status=("refused_after_native_steps" if outcome == "render_corrupted"
                                                   else "scheduled" if failed else "not_needed")))
            logical[case_id] = dict(attempts=attempts, status="exited",
                                    first_attempt_outcome=report.first_attempt(runs[case_id])["outcome"])
        queue = self.root / "queue"
        queue.mkdir()
        (queue / "state.json").write_text(json.dumps(dict(logical_tasks=logical)))
        result = report.build_report(path, queue_output=queue)
        self.assertEqual(result["primary"], "first_launch_strict")
        self.assertEqual((result["aggregate"]["cells"], result["aggregate"]["successes"]), (4, 1))   # strict
        verdict = result["first_verdict"]
        self.assertEqual((verdict["aggregate"]["cells"], verdict["aggregate"]["successes"],
                          verdict["aggregate"]["scored"]), (4, 2, 3))
        self.assertEqual(verdict["outcomes"], {"no_verdict": 1, "scored_failure": 1, "scored_success": 2})
        by_case = {cell["case_id"]: cell for cell in result["cells"]}
        self.assertEqual(by_case["CloseFridge__target__g1__l0"]["first_verdict"],
                         dict(outcome="scored_failure", success=False, attempt_number=3))
        self.assertEqual(by_case["StirVegetables__target__g1__l0"]["first_verdict"]["outcome"], "no_verdict")
        self.assertEqual(result["relaunches"], dict(
            relaunches=3, cells_relaunched=2, by_phase={"pre_start": 3},
            by_phase_and_reason=[dict(phase="pre_start", reason=signature, count=3)],
            refused_after_native_steps=1,
            refused_by_phase_and_reason=[dict(phase="mid_episode", reason=signature, count=1)]))
        self.assertEqual(result["diagnostics"], [])
        self.assertIsNone(report.build_report(path)["first_verdict"])    # the queue records are needed

    def test_scene_fingerprints_restrict_the_pairing_to_same_scene_cells(self):
        cells = [("OpenDrawer", 1, "atomic"), ("OpenDrawer", 2, "atomic"), ("CloseFridge", 1, "atomic"),
                 ("CloseFridge", 2, "atomic")]
        path, runs = self.manifest(cells)
        for case_id in runs:
            write_summary(runs[case_id], "success")
        baseline = self.baseline([("OpenDrawer", 1, "0"), ("OpenDrawer", 2, "0"), ("CloseFridge", 1, "0"),
                                  ("CloseFridge", 2, "0")])
        fingerprints = self.baseline([("OpenDrawer", 1, "scene-a", "scene-a"), ("OpenDrawer", 2, "scene-b", "scene-c"),
                                      ("CloseFridge", 1, "scene-d", "")], name="scenes.csv",
                                     fields=("task", "seed", "candidate", "baseline"))
        pairing = report.build_report(path, baseline=baseline, scene_fingerprints=fingerprints)["pairing"]
        self.assertEqual(pairing["scene_filter"], dict(matched=1, mismatched=1, unknown=2))
        self.assertEqual((pairing["paired"], pairing["candidate_only"], pairing["protocol_cells_in_baseline"]), (1, 1, 1))
        self.assertEqual(pairing["discordant"], [dict(task="OpenDrawer", seed=1, candidate=True, baseline=False)])
        unfiltered = report.build_report(path, baseline=baseline)["pairing"]
        self.assertNotIn("scene_filter", unfiltered)
        self.assertEqual(unfiltered["paired"], 4)
        with self.assertRaisesRegex(ValueError, "give --baseline"):
            report.build_report(path, scene_fingerprints=fingerprints)
        for index, (rows, fields, error) in enumerate((
                ([("OpenDrawer", 1, "a", "a"), ("OpenDrawer", 1, "a", "a")], ("task", "seed", "candidate", "baseline"),
                 "duplicate"),
                ([("OpenDrawer", "x", "a", "a")], ("task", "seed", "candidate", "baseline"), "integer"),
                ([("OpenDrawer", 1, "a")], ("task", "seed", "candidate"), "columns"))):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                report.read_fingerprints(self.baseline(rows, name=f"scenes-{index}.csv", fields=fields))

    def test_manifest_shape_and_cli_outputs(self):
        cells = [("OpenDrawer", 1, "atomic"), ("StirVegetables", 1, "composite_seen")]
        path, runs = self.manifest(cells)
        write_summary(runs["OpenDrawer__target__g1__l0"], "success")
        fake_robocasa_run(runs["StirVegetables__target__g1__l0"], task="StirVegetables", seed=1, outcome="failure")
        wrapped = self.root / "config.json"
        wrapped.write_text(json.dumps({"manifest": json.loads(path.read_text()), "wait_timeout_s": 1800}))
        self.assertEqual(report.build_report(wrapped)["aggregate"], report.build_report(path)["aggregate"])
        output, cells_csv = self.root / "report.json", self.root / "cells.csv"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(report.main(["--manifest", str(path), "--output", str(output), "--cells-csv", str(cells_csv)]), 0)
        printed = json.loads(stdout.getvalue())
        self.assertNotIn("cells", printed)
        self.assertEqual(len(json.loads(output.read_text())["cells"]), 2)
        with cells_csv.open(newline="") as stream:
            self.assertEqual([(row["task"], row["seed"], row["success"], row["outcome"]) for row in csv.DictReader(stream)],
                             [("OpenDrawer", "1", "1", "scored_success"), ("StirVegetables", "1", "0", "scored_failure")])
        # The per-cell CSV is itself a valid baseline: pairing a run with itself has no discordant cells.
        pairing = report.build_report(path, baseline=cells_csv)["pairing"]
        self.assertEqual((pairing["paired"], pairing["net"], pairing["discordant"]), (2, 0, []))
        with self.assertRaises(FileExistsError), contextlib.redirect_stdout(io.StringIO()):
            report.main(["--manifest", str(path), "--output", str(output)])
        broken = dict(json.loads(path.read_text()))
        broken["cases"] = broken["cases"][:1]
        (self.root / "broken.json").write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "no matching queue case"):
            report.build_report(self.root / "broken.json")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            report.main(["--manifest", str(self.root / "broken.json")])
        duplicate = dict(json.loads(path.read_text()))
        duplicate["cases"] = duplicate["cases"] + duplicate["cases"][:1]
        (self.root / "duplicate.json").write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(ValueError, "more than one queue case"):
            report.build_report(self.root / "duplicate.json")


if __name__ == "__main__":
    unittest.main()
