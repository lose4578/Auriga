"""A terminal simulator must not kill a finite policy before it writes results."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from auriga.apps.robocoliseum.runner import finish_policy_after_native
from auriga.apps.robocoliseum.policy_lifecycle import (
    OwnedBenchmark, publish_native_process_exit, verified_native_process_exit,
)
from auriga.apps.robocoliseum.pyrualean_driver import run_public_episode
from auriga.apps.robocoliseum.protocol import identity
from auriga.apps.robocoliseum.native import write_json
from test_robocoliseum_evaluation import make_case


class PolicyFinalizationTests(unittest.TestCase):
    def test_pyrualean_writes_result_after_native_exit_without_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            code = 'import json,time,sys;from pathlib import Path;print("ready",flush=True);time.sleep(.05);Path(sys.argv[1]).write_text(json.dumps({"completed":True}))'
            process = subprocess.Popen([sys.executable, '-c', code, str(path)], stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), 'ready')
                self.assertFalse(path.exists())
                result = finish_policy_after_native({'condition': 'pyrualean'}, process)
                self.assertEqual(result['status'], 'exited')
                self.assertEqual(result['exit_code'], 0)
                self.assertTrue(json.loads(path.read_text())['completed'])
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.kill(); process.wait()

    def test_persistent_agent2act_is_not_made_to_wait_for_process_exit(self):
        process = Mock(); process.poll.return_value = None
        result = finish_policy_after_native({'condition': 'agent2act'}, process)
        self.assertEqual(result['status'], 'persistent_policy_server')
        process.wait.assert_not_called()

    def test_timeout_is_delivery_failure_not_a_fabricated_success(self):
        process = Mock(); process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired('policy', 120)
        result = finish_policy_after_native({'condition': 'pyrualean'}, process)
        self.assertEqual(result['status'], 'delivery_timeout')
        self.assertIsNone(result['exit_code'])
        process.wait.assert_called_once_with(timeout=120)

    def test_already_exited_failure_keeps_actual_exit_code(self):
        process = Mock(); process.poll.return_value = 1; process.returncode = 1
        result = finish_policy_after_native({'condition': 'auriga'}, process)
        self.assertEqual(result['exit_code'], 1)
        process.wait.assert_not_called()


class OwnedExitNoticeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.case = make_case(self.root)
        self.case['condition'] = 'pyrualean'
        self.run = Path(self.case['run_dir'])
        (self.run/'private/native-container').mkdir(parents=True)
        self.container = 'a'*64
        self.cleanup = dict(process_exit_confirmed=True, container_removed=True, container_exit_code=0,
                            forced_termination=False, container_id=self.container)
        self.evaluation = dict(valid_episode=True, normalized_score=0., task_success=False,
                               native_result={'task_uid': 'official-uid'}, finished_at='2026-11-07T00:00:00Z')
        write_json(self.run/'private/native-container/identity.json', {'container_id': self.container})
        write_json(self.run/'native-result-binding.json', {'task_uid': 'official-uid'})
        self.native = Mock()
        self.native.poll.return_value = 0
        self.patches = [patch('auriga.apps.robocoliseum.policy_lifecycle.native_cleanup_projection', return_value=self.cleanup),
                        patch('auriga.apps.robocoliseum.policy_lifecycle.read_evaluation', return_value=self.evaluation)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def publish(self):
        return publish_native_process_exit(self.case, self.run, self.native)

    def test_notice_requires_owned_exit_and_finalized_score_even_for_formal_zero(self):
        result = self.publish()
        self.assertEqual(result['status'], 'published')
        self.assertTrue(verified_native_process_exit(self.case, self.run))
        notice = json.loads((self.run/'native-process-exited.json').read_text())
        self.assertEqual(notice['native_task_uid'], 'official-uid')
        self.assertEqual(notice['identity'], identity(self.case))
        self.assertNotIn('normalized_score', notice)

    def test_running_unknown_or_unscored_native_cannot_publish(self):
        self.native.poll.return_value = None
        self.assertEqual(self.publish()['reason'], 'native_process_still_running')
        self.native.poll.return_value = 0
        self.cleanup['process_exit_confirmed'] = False
        self.assertEqual(self.publish()['reason'], 'owned_native_exit_unconfirmed')
        self.cleanup['process_exit_confirmed'] = True
        self.evaluation['valid_episode'] = False
        self.assertEqual(self.publish()['reason'], 'finalized_native_score_unavailable')
        self.assertFalse((self.run/'native-process-exited.json').exists())

    def test_negative_wrapper_exit_cannot_publish_even_with_container_zero(self):
        self.native.poll.return_value = -15
        self.assertEqual(self.publish()['reason'], 'native_wrapper_exit_not_successful')
        self.assertFalse((self.run/'native-process-exited.json').exists())

    def test_foreign_run_and_symlinked_evidence_are_rejected(self):
        self.publish()
        self.assertFalse(verified_native_process_exit(self.case, self.root/'foreign-run'))
        self.assertEqual(publish_native_process_exit(self.case, self.root/'foreign-run', self.native)['status'],
                         'not_published')
        for relative in ('native-process-exited.json', 'native-result-binding.json', 'private/native-container/identity.json'):
            with self.subTest(relative=relative):
                path = self.run/relative
                original = path.read_bytes()
                external = self.root/'external-evidence.json'
                external.write_bytes(original)
                path.unlink()
                path.symlink_to(external)
                self.assertFalse(verified_native_process_exit(self.case, self.run))
                self.assertEqual(self.publish()['status'], 'not_published')
                path.unlink()
                path.write_bytes(original)

    def test_notice_for_wrong_case_container_or_uid_does_not_end_policy(self):
        self.publish()
        path = self.run/'native-process-exited.json'
        original = json.loads(path.read_text())
        for key, value in (('case_id', 'foreign'), ('container_id', 'b'*64), ('native_task_uid', 'foreign')):
            write_json(path, {**original, key: value})
            self.assertFalse(verified_native_process_exit(self.case, self.run))
        write_json(path, original)
        self.cleanup['container_removed'] = False
        self.assertFalse(verified_native_process_exit(self.case, self.run))

    def test_conflicting_existing_owner_notice_is_not_overwritten(self):
        self.publish()
        path = self.run/'native-process-exited.json'
        notice = json.loads(path.read_text())
        notice['native_task_uid'] = 'different'
        write_json(path, notice)
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'notice_conflict'):
            self.publish()
        self.assertEqual(path.read_bytes(), before)


class PublicSessionLivenessTests(unittest.TestCase):
    def test_180_second_reconnect_grace_exceeds_old_120_window_but_owned_exit_ends_it(self):
        # The external protocol intentionally considers a disconnected peer
        # alive for 180 seconds, including the old runner's entire 120s window.
        elapsed = [120.]
        bridge = SimpleNamespace(episode=1, closed=1, ended=False)
        end_reasons = []
        def end_run(reason):
            end_reasons.append(reason)
            bridge.ended = True
        bridge.end_run = end_run
        native = SimpleNamespace(bridge=bridge, grace_s=180.,
                                 alive=lambda: not bridge.ended and elapsed[0] < 180.)
        owner = OwnedBenchmark(native, {'case_id': 'case'}, '/not-used')
        self.assertTrue(native.alive())
        with patch('auriga.apps.robocoliseum.policy_lifecycle.verified_native_process_exit', return_value=True), \
                patch('auriga.apps.robocoliseum.policy_lifecycle.time.sleep') as sleep:
            self.assertTrue(owner.wait(600.))
            sleep.assert_not_called()
        self.assertEqual(native.grace_s, 180.)
        self.assertEqual(end_reasons, ['owner_verified_native_process_exit'])

    def test_disconnect_or_not_yet_closed_episode_preserves_public_reconnect_behavior(self):
        bridge = SimpleNamespace(episode=1, closed=0, end_run=Mock())
        native = SimpleNamespace(bridge=bridge, alive=Mock(return_value=True))
        owner = OwnedBenchmark(native, {}, '/not-used')
        with patch('auriga.apps.robocoliseum.policy_lifecycle.verified_native_process_exit', return_value=True) as evidence:
            self.assertTrue(owner.alive())
            evidence.assert_not_called()
        bridge.closed = 1
        with patch('auriga.apps.robocoliseum.policy_lifecycle.verified_native_process_exit', return_value=False):
            self.assertTrue(owner.alive())
        bridge.end_run.assert_not_called()
        self.assertEqual(native.alive.call_count, 2)

    def test_driver_uses_public_options_and_session_injection_without_changing_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'policy'
            case = dict(run_dir=directory)
            args = SimpleNamespace(out=out)
            options = dict(model='gpt-6.1-sol', budget_s=1800, max_turns=None,
                           openai_options={'max_tokens':32000}, boot_options={'port':19410})
            native = SimpleNamespace(bridge=SimpleNamespace())
            session = SimpleNamespace(benchmark=native, stop=Mock())
            host = SimpleNamespace(cell_from_args=Mock(return_value='cell'),
                                   boot_options=Mock(return_value={'port':19410}),
                                   Session=Mock(return_value=session))
            play = SimpleNamespace(episode_options=Mock(return_value=options),
                                   play_episode=Mock(return_value={'status':'completed'}))
            result = run_public_episode(play, host, args, case)
            self.assertEqual(result, {'status':'completed'})
            passed = play.play_episode.call_args.kwargs
            self.assertEqual({key: value for key,value in passed.items() if key!='boot_options'},
                             {key: value for key,value in options.items() if key!='boot_options'})
            self.assertEqual(passed['boot_options'], {'session':session})
            self.assertIsInstance(session.benchmark, OwnedBenchmark)
            self.assertIs(session.benchmark._benchmark, native)
            session.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
