"""scripts/rc2_submission_overrides.py: compliant RC2_RC_OVERRIDES for the operator-side runner (no runner files read).

The runner merge order is reproduced here (template robocoliseum section, the overrides, the embodiment entry's rc,
then its keep_overrides keys of the overrides) with the hosted embodiment table standing in for
the runner's embodiments.d, so the printed overrides are checked to load (or to be refused, for the libuipc entry's
keepalive) exactly as the runner would build the config.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from auriga.core.config import Config, ConfigError
from auriga.core import submission_host_guard as guard

ROOT = Path(__file__).resolve().parents[1]


class OverrideScriptTests(unittest.TestCase):
    """scripts/rc2_submission_overrides.py against the runner's merge order (rc2_smoke.py): template robocoliseum,
    then the overrides, then the entry's rc, then its keep_overrides keys of the overrides."""

    TEMPLATE_RC = {"stage_budget": "official_step_limits", "wait_until_check": True, "evaluator_semantics_notes": True,
                   "evaluator_notes_g2_liftup": True, "keepalive_hold_s": 110, "sam_endpoint": "http://127.0.0.1:1"}
    COVERAGE = {"tasks": [
        {"short": "g2op-hang", "genie_task": "g2op_crsemb_hang_cups_on_cup_tree",
         "sub_task": "hang_cups_on_cup_tree_g2_omnipicker", "embodiment": "g2_omnipicker", "coverage_instances": [0, 1],
         "overrides": {"evaluator_notes_season2": True}},
        {"short": "fm-coin", "genie_task": "g2crsb90d_finemanip_insert_coin_into_money_box", "sub_task": "coin",
         "embodiment": "g2_crsb_90d", "coverage_instances": [0], "overrides": {}},
        {"short": "dex-fold", "genie_task": "g2crsbwuji_dexmanip_fold_cloth", "sub_task": "fold_cloth",
         "embodiment": "g2_crsb_wuji_libuipc", "coverage_instances": [0], "overrides": {}},
        {"short": "dex-rubik", "genie_task": "g2crsbwuji_dexmanip_rubik_cube_solve", "sub_task": "rubik",
         "embodiment": "g2_crsb_wuji_mujoco", "coverage_instances": [0], "overrides": {}}]}

    def run_script(self, *args):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        if True:
            coverage = Path(tmp) / "coverage_tasks.json"
            coverage.write_text(json.dumps(self.COVERAGE))
            entries = Path(tmp) / "embodiments.d"
            entries.mkdir()
            from auriga.apps.robocoliseum_hosted.embodiments import EMBODIMENTS
            for name, entry in EMBODIMENTS.items():  # the runner entries the hosted table was copied from
                (entries / (name + ".json")).write_text(json.dumps({"rc": entry["rc"],
                                                                    "keep_overrides": entry["keep_overrides"]}))
            args = [arg.replace("{entries}", str(entries)) for arg in args]
            done = subprocess.run([sys.executable, str(ROOT / "scripts/rc2_submission_overrides.py"),
                                   "--coverage", str(coverage), *args], capture_output=True, text=True, timeout=120)
            return done.returncode, done.stdout, done.stderr, entries

    def runner_config(self, overrides, embodiment, entries):
        entry = json.loads((entries / (embodiment + ".json")).read_text())
        rc = dict(self.TEMPLATE_RC)
        rc.update(overrides)
        fill = lambda value: value.format(dev=str(ROOT), pkg="/pkg", sdk="/sdk") if isinstance(value, str) else value  # noqa: E731
        rc.update({key: fill(value) for key, value in entry["rc"].items()})
        rc.update({key: value for key, value in overrides.items() if key in entry["keep_overrides"]})
        return Config.from_dict({"features": {"sandbox_enabled": False}, "model": {"native_memories": False},
                                 "robocoliseum": rc})

    def test_one_short_prints_the_env_value_and_it_loads_under_the_runner_merge(self):
        code, out, err, entries = self.run_script("g2op-hang")
        self.assertEqual(code, 0, err)
        overrides = json.loads(out)
        self.assertTrue(overrides["submission_compliance"] and overrides["submission_allow_unsandboxed_actor"])
        self.assertEqual((overrides["stage_budget"], overrides["wait_until_check"]), ("off", False))
        self.assertNotIn("evaluator_notes_season2", [k for k, v in overrides.items() if v is True])
        for key in ("host", "port", "control_binding", "ik_solver_config"):
            self.assertNotIn(key, overrides)
        config = self.runner_config(overrides, "g2_omnipicker", entries)
        self.assertEqual(guard.file_access_mode(config), "unsandboxed_waiver")
        self.assertEqual(config.robocoliseum.keepalive_hold_s, 85)

    def test_entry_conflicts_block_the_libuipc_keepalive(self):
        code, out, err, entries = self.run_script("--all", "--summary", "--embodiments-dir", "{entries}")
        self.assertEqual(code, 2, err)
        lines = {item["short"]: item for item in map(json.loads, out.splitlines())}
        blocking = [found for found in lines["dex-fold"]["entry_conflicts"] if found["blocking"]]
        self.assertEqual([(found["key"], found["override"], found["entry"]) for found in blocking],
                         [("keepalive_hold_s", 85.0, 100.0)])
        self.assertFalse(any(found["blocking"] for found in lines["g2op-hang"]["entry_conflicts"]))
        self.assertFalse(any(found["blocking"] for found in lines["dex-rubik"]["entry_conflicts"]))
        self.assertEqual(lines["dex-rubik"]["keepalive_s"], 45.0)
        code, out, err, entries = self.run_script("dex-fold")
        with self.assertRaisesRegex(ConfigError, "submission_compliance_keepalive_hold_s_above:85"):
            self.runner_config(json.loads(out), "g2_crsb_wuji_libuipc", entries)

    def test_every_non_blocked_robot_loads(self):
        for short, embodiment in (("fm-coin", "g2_crsb_90d"), ("dex-rubik", "g2_crsb_wuji_mujoco")):
            code, out, err, entries = self.run_script(short)
            with self.subTest(short=short):
                self.assertEqual(code, 0, err)
                self.assertEqual(guard.file_access_mode(self.runner_config(json.loads(out), embodiment, entries)),
                                 "unsandboxed_waiver")

    def test_jobs_lines_and_no_waiver(self):
        code, out, err, _ = self.run_script("--jobs", "--batch", "sub1", "--rev", "abc1234", "--worktree", "wt",
                                            "g2op-hang")
        self.assertEqual(code, 0, err)
        jobs = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([job["name"] for job in jobs], ["sub1-g2op-hang-i0", "sub1-g2op-hang-i1"])
        self.assertEqual((jobs[0]["model"], jobs[0]["route"], jobs[0]["keepalive_s"]), ("gpt-6.2-astra", "primary", 85))
        self.assertTrue(jobs[0]["overrides"]["submission_allow_unsandboxed_actor"])
        code, out, err, entries = self.run_script("--no-waiver", "g2op-hang")
        self.assertNotIn("submission_allow_unsandboxed_actor", json.loads(out))
        with self.assertRaisesRegex(ConfigError, "submission_compliance_requires:features.sandbox_enabled=true"):
            self.runner_config(json.loads(out), "g2_omnipicker", entries)


if __name__ == "__main__":
    unittest.main()
