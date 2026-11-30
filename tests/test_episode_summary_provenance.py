"""The episode summary names the run's protocol as its manifest does (factory.run_provenance), and a RoboColiseum
terminal keeps the scoring authority its Season II archives (ff2208d) were classified with."""
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from auriga.apps.evaluation.episode import declared_terminal_authority, episode_summary, runtime_protocol
from auriga.apps.library.scoring import classify_episode_result, terminal_authority
from auriga.core.storage.store import Store
from auriga.robot.backends import factory

IDENTITY = dict(run_id="synthetic-summary", episode_id="episode", env_instance_id="environment", env_generation=1)
CAPABILITIES = dict(robodojo={}, robocasa=dict(data_origin="robocasa_runtime", runtime_protocol="robocasa-native-v1"),
                    robocoliseum=dict(data_origin="geniesim_corobot", runtime_protocol="robocoliseum-corobot-request-v1"))
# The official episode end as the RoboColiseum bridge records it (no authority of its own).
ENDED = dict(ended=True, reason="native_episode_ended", source="official_episode_done", native_action_count=12)


def harness(environment, **extra):
    return SimpleNamespace(config=SimpleNamespace(backend=SimpleNamespace(environment=environment)),
                           capabilities=CAPABILITIES.get(environment, {}), action_count=1, **extra)


def ff2208d_authority(terminal):
    """scoring.classify_episode_result's rule at ff2208d (RoboColiseum Season II)."""
    return terminal.get("authority", "robodojo_environment") if terminal.get("ended") is True else "harness"


class SummaryProvenanceTests(unittest.TestCase):
    def summary(self, environment, terminal):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory), dict(IDENTITY))
            try:
                store.set_state("runtime", "native_episode", terminal)
                session = SimpleNamespace(thread_id="thread", turn_result={"status": "completed"}, model="m",
                                          provider="p", price_card=None, backend_kind="codex")
                result = episode_summary(store, store.identity, session,
                                         harness(environment, wait_stop_reason="native_episode_ended"),
                                         benchmark=True, final_status="completed", started_at=time.monotonic())
                return result, store.read_state("runtime", "native_episode")
            finally:
                store.close()

    def test_summary_runtime_protocol_is_the_manifest_provenance(self):
        for environment, expected in (("robodojo", "robodojo-native-v1"), ("robocasa", "robocasa-native-v1"),
                                      ("robocoliseum", "robocoliseum-native-v1")):
            with self.subTest(environment=environment):
                self.assertEqual(runtime_protocol(harness(environment)), expected)
                self.assertEqual(expected, factory.run_provenance(environment, CAPABILITIES[environment])[1])
                summary, _ = self.summary(environment, dict(ENDED))
                self.assertEqual(summary["runtime_protocol"], expected)
        # Without a configuration the capabilities decide, with RoboDojo's default.
        self.assertEqual(runtime_protocol(SimpleNamespace(capabilities={"runtime_protocol": "robocasa-native-v1"})),
                         "robocasa-native-v1")
        self.assertEqual(runtime_protocol(SimpleNamespace()), "robodojo-native-v1")

    def test_robocoliseum_terminal_keeps_the_season_ii_authority(self):
        for environment, expected in (("robodojo", "robodojo_environment"), ("robocasa", "robocasa_environment"),
                                      ("robocoliseum", "robodojo_environment")):
            with self.subTest(environment=environment):
                summary, stored = self.summary(environment, dict(ENDED))
                self.assertEqual(summary["termination_authority"], expected)
                self.assertEqual(stored, ENDED)                       # the run's own record is unchanged
                if environment == "robocoliseum":
                    self.assertEqual(summary["native_episode"], dict(ENDED, authority="robodojo_environment"))
                    self.assertEqual(expected, ff2208d_authority(ENDED))
                else:
                    self.assertNotIn("authority", summary["native_episode"])

    def test_scored_robocoliseum_failures_classify_as_at_ff2208d(self):
        evaluation = dict(benchmark=True, valid_episode=True, task_success=False, normalized_score=0.25,
                          termination_reason="native_episode_ended", cleanup_status="completed",
                          infrastructure_error=None)
        new = dict(evaluation, runtime_protocol="robocoliseum-native-v1",
                   native_episode=declared_terminal_authority(harness("robocoliseum"), dict(ENDED)))
        archived = dict(evaluation, runtime_protocol="robodojo-native-v1", native_episode=dict(ENDED))  # ff2208d
        merged = dict(evaluation, runtime_protocol="robocoliseum-corobot-request-v1", native_episode=dict(ENDED))
        for name, summary in (("new", new), ("ff2208d", archived), ("merged-before-fix", merged)):
            with self.subTest(summary=name):
                result = classify_episode_result(summary, "completed")
                self.assertEqual(result["primary_outcome"], "scored_failure")
                self.assertEqual((result["termination_authority"], result["failure_reason"]["authority"]),
                                 (ff2208d_authority(ENDED),) * 2)
        # The declaration is what keeps it: the protocol alone would name the RoboColiseum environment.
        self.assertEqual(terminal_authority({"runtime_protocol": "robocoliseum-native-v1"}, ENDED),
                         "robocoliseum_environment")

    def test_only_an_ended_terminal_without_authority_gets_the_declaration(self):
        rc = harness("robocoliseum")
        for terminal in (None, dict(ended=False, native_action_count=3), dict(ENDED, authority="other")):
            with self.subTest(terminal=terminal):
                self.assertEqual(declared_terminal_authority(rc, terminal), terminal)
        self.assertEqual(declared_terminal_authority(harness("robodojo"), dict(ENDED)), ENDED)
        self.assertEqual(declared_terminal_authority(SimpleNamespace(), dict(ENDED)), ENDED)


if __name__ == "__main__":
    unittest.main()
