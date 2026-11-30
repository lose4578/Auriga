"""Environment/robot combinations fail before starting a worker."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from auriga.robot.backends.factory import create_backend
from auriga.core.config import Config
from auriga.robot.backends.robodojo.robodojo import RobotBackend


class BackendSelectionTests(unittest.TestCase):
    def test_old_configuration_selects_same_backend_without_starting_it(self):
        config = Config.from_dict({'backend': {'root': '/tmp/robodojo', 'python': '/tmp/python'}})
        with patch.object(RobotBackend, 'start_process', side_effect=AssertionError('unexpected launch')):
            backend = create_backend(config=config, task='stack_bowls', seed=2, layout_id=3)
        self.assertIsInstance(backend, RobotBackend)
        self.assertEqual(backend.robot_binding.robot.robot_model_id, 'arx-x5')
        self.assertEqual((backend.root, backend.python, backend.task, backend.seed, backend.layout_id),
                         ('/tmp/robodojo', '/tmp/python', 'stack_bowls', 2, 3))
        self.assertEqual(Config.from_dict(config.to_dict()), config)

    def test_environment_and_robot_must_be_a_supported_pair(self):
        for selection, error in [
            ({'environment': 'unknown'}, 'unsupported_environment'),
            ({'environment': 'robodojo', 'robot_model_id': 'other-arm'}, 'unsupported_robodojo_robot'),
        ]:
            with self.subTest(selection=selection), \
                    patch.object(RobotBackend, 'start_process', side_effect=AssertionError('unexpected launch')), \
                    self.assertRaisesRegex(ValueError, error):
                create_backend(config=Config.from_dict({'backend': selection}))

    def test_parent_passes_binding_and_reset_uses_its_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config.from_dict({'backend': {'root': directory, 'python': '/tmp/python'}})
            backend = create_backend(config=config, run_dir=Path(directory) / 'worker', task='stack_bowls')
            with patch.object(backend, 'start_process', return_value={'ready': True}) as launch:
                self.assertEqual(backend.start(), {'ready': True})
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index('--robot-model-id') + 1], 'arx-x5')
            layout = Path(directory) / 'Assets/Eval_Layout/RoboDojo/arx_x5/2/stack_bowls_3.json'
            layout.parent.mkdir(parents=True)
            layout.write_text('{}')
            self.assertEqual(backend.validate_reset(seed=2, layout_id=3), layout)
            with self.assertRaisesRegex(ValueError, 'reset_layout_unavailable'):
                backend.validate_reset(seed=2, layout_id=4)

    def test_direct_robodojo_callers_cannot_ignore_environment_selection(self):
        with self.assertRaisesRegex(ValueError, 'unsupported_robodojo_environment'):
            RobotBackend(config=Config.from_dict({'backend': {'environment': 'other-simulator'}}))

    def test_retryable_failures_are_the_backend_class_declarations_per_environment(self):
        from auriga.robot.backends.factory import ENVIRONMENT_BACKENDS, retryable_native_failures
        from auriga.robot.backends.robocasa.backend import RENDER_CORRUPTED, RobotBackend as RoboCasaBackend
        from auriga.robot.backends.robodojo.robot_process import GPU_OOM, GPU_OOM_FAILURE
        self.assertEqual(retryable_native_failures('robodojo'), (GPU_OOM,))
        self.assertEqual(retryable_native_failures('robocasa'), (GPU_OOM, RENDER_CORRUPTED))
        self.assertIs(ENVIRONMENT_BACKENDS['robocasa'](), RoboCasaBackend)
        self.assertEqual(retryable_native_failures('robocasa'), RoboCasaBackend.native_failures)
        # An environment the queue does not know declares nothing, so nothing it reports is retried.
        self.assertEqual(retryable_native_failures('other-simulator'), ())
        self.assertEqual([item.reason for item in retryable_native_failures()],
                         ['robot_gpu_out_of_memory', 'robot_render_corrupted'])
        self.assertEqual(GPU_OOM.failure, GPU_OOM_FAILURE)
        self.assertEqual((GPU_OOM.prefix, RENDER_CORRUPTED.prefix),
                         ('robot_gpu_out_of_memory:', 'robot_render_corrupted:'))

    def test_startup_facts_are_the_backend_class_declarations_per_environment(self):
        from auriga.robot.backends.factory import backend_class
        from auriga.robot.backends.robocasa.backend import RobotBackend as RoboCasaBackend
        self.assertIs(backend_class('robodojo'), RobotBackend)
        self.assertIs(backend_class('robocasa'), RoboCasaBackend)
        self.assertIsNone(backend_class('other-simulator'))
        facts = ('benchmark_name', 'arx_operation_notes', 'public_task_rules')
        self.assertEqual([getattr(RobotBackend, name) for name in facts], ['RoboDojo', True, True])
        self.assertEqual([getattr(RoboCasaBackend, name) for name in facts], ['RoboCasa365', False, False])

    def test_harness_source_is_a_backend_class_declaration_per_environment(self):
        from auriga.robot.backends.factory import actor_harness_source
        from auriga.robot.backends.robocasa.backend import RobotBackend as RoboCasaBackend
        # The published source documents the ARX/RoboDojo tools; the RoboCasa actor gets none.
        self.assertIs(actor_harness_source('robodojo'), True)
        self.assertIs(RobotBackend.actor_harness_source, True)
        self.assertIs(actor_harness_source('robocasa'), False)
        self.assertIs(RoboCasaBackend.actor_harness_source, False)
        self.assertIs(actor_harness_source('other-simulator'), True)       # unregistered: the historical behaviour

    def test_robocoliseum_facts_are_its_backend_class_declarations(self):
        from auriga.robot.backends import factory
        from auriga.robot.backends.robocoliseum import RobotBackend as RoboColiseumBackend
        from auriga.robot.backends.robodojo.robot_process import GPU_OOM
        self.assertIs(factory.backend_class('robocoliseum'), RoboColiseumBackend)
        facts = ('benchmark_name', 'arx_operation_notes', 'public_task_rules')
        self.assertEqual([getattr(RoboColiseumBackend, name) for name in facts], ['RoboColiseum', True, False])
        self.assertIs(factory.actor_harness_source('robocoliseum'), True)
        self.assertEqual(factory.retryable_native_failures('robocoliseum'), (GPU_OOM,))
        self.assertEqual(factory.chain_artifacts('robocoliseum'), ())
        self.assertEqual(factory.trial_finish_timeout_s('robocoliseum', 100), 0.0)
        self.assertIsNone(factory.recorded_native_verdict('/nonexistent', 'robocoliseum'))
        # The manifest records the class declaration; the capabilities keep naming the GenieSim CoRobot wire.
        corobot = {'data_origin': 'geniesim_corobot', 'runtime_protocol': 'robocoliseum-corobot-request-v1'}
        self.assertEqual(factory.run_provenance('robocoliseum', corobot),
                         ('robocoliseum_runtime', 'robocoliseum-native-v1'))
        self.assertEqual(factory.run_provenance('robodojo', {}), ('robodojo_runtime', 'robodojo-native-v1'))
        casa = {'data_origin': 'robocasa_runtime', 'runtime_protocol': 'robocasa-native-v1'}
        self.assertEqual(factory.run_provenance('robocasa', casa), ('robocasa_runtime', 'robocasa-native-v1'))
        for environment, declared in (('robodojo', False), ('robocasa', False), ('robocoliseum', True),
                                      ('other-simulator', False)):
            with self.subTest(environment=environment):
                self.assertEqual(factory.model_relay_options(environment),
                                 dict(transport_evidence=declared, pinned_status_retry=declared))
        # Harness.execute: an unconfirmed RoboColiseum dispatch makes the native step count unknown; RoboDojo keeps it.
        self.assertEqual(RoboColiseumBackend.native_count_after_unconfirmed, 'unknown')
        self.assertFalse(hasattr(RobotBackend, 'native_count_after_unconfirmed'))

    def test_snapshot_ledger_terminal_and_frame_facts_are_declared_by_robocoliseum_only(self):
        from auriga.robot.backends import factory
        from auriga.robot.backends.robocasa.backend import RobotBackend as RoboCasaBackend
        from auriga.robot.backends.robocoliseum import RobotBackend as RoboColiseumBackend
        g2 = ('runtime/actions/robocoliseum.py', 'robot/backends/robocoliseum/contract.py',
              'robot/backends/robocoliseum/kinematics.py', 'perception/depth/segmented_surface.py')
        expected = dict(robodojo=((), None, False, False), robocasa=((), None, False, False),
                        robocoliseum=(g2, 'robodojo_environment', True, True), unregistered=((), None, False, False))
        for environment, (files, authority, frozen, frames) in expected.items():
            with self.subTest(environment=environment):
                self.assertEqual(factory.actor_harness_source_files(environment), files)
                self.assertEqual(factory.native_terminal_authority(environment), authority)
                self.assertIs(factory.model_budget_frozen_before_requests(environment), frozen)
                self.assertIs(factory.per_robot_frames(environment), frames)
        self.assertEqual(factory.actor_harness_source_files(None), ())
        self.assertIs(factory.per_robot_frames(None), False)
        self.assertEqual(RoboColiseumBackend.actor_harness_source_files, g2)
        self.assertIs(RoboColiseumBackend.per_robot_frames, True)
        for name in ('actor_harness_source_files', 'native_terminal_authority', 'model_budget_frozen_before_requests',
                     'per_robot_frames'):
            self.assertFalse(hasattr(RobotBackend, name), name)
        self.assertFalse(hasattr(RoboCasaBackend, 'per_robot_frames'))

    def test_render_corruption_evidence_accepts_only_the_guard_exception(self):
        from auriga.robot.backends.robocasa.backend import RENDER_CORRUPTED
        for text in ('robot_render_corrupted: offscreen render returned unwritten buffers',
                     'RuntimeError: robot_render_corrupted: unwritten read after context rebuild',
                     'bootstrap_failed: RuntimeError: robot_render_corrupted: x', 'backend_error: robot_render_corrupted: x',
                     '  RuntimeError: robot_render_corrupted: indented traceback line\n'):
            with self.subTest(text=text):
                self.assertEqual(RENDER_CORRUPTED.evidence(text), 'robot_render_corrupted:')
        # A first-read guard warning before its context rebuild, quoted actor text and other errors do not qualify.
        for text in ('auriga render guard: robot_render_corrupted: first read',
                     'ValueError: actor said robot_render_corrupted: x', 'RuntimeError: worker disconnected',
                     'codex_turn_failed: robot_render_corrupted: model text'):
            with self.subTest(text=text):
                self.assertIsNone(RENDER_CORRUPTED.evidence(text))
