"""Operator configuration parsing, precedence and archived-run behavior."""
from program_fixture import program_services
from dataclasses import FrozenInstanceError
import contextlib
import io
import json
import os
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from auriga.core.config import Config, ConfigError
from auriga.apps.gateway.workbench import Workbench
from auriga.apps.gateway.cli import main
from auriga.runtime.harness import Harness
from auriga.core.observation_policy import ACTOR_POLICY, ACTOR_PROFILE, DEPTH_ACTOR_PROFILE
from auriga.runtime.programs.runner import ProgramRunner
from auriga.core.storage.store import Store
from tests.test_framework_candidates import WaitFixtureRobot


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / 'config.json'

    def save(self, value):
        self.path.write_text(json.dumps(value))
        return self.path

    def test_completed_model_budget_is_nullable_and_legacy_default_is_preserved(self):
        self.assertEqual(Config.from_dict({}).model.max_completed_responses, 180)
        for value in (None, 1, 181):
            with self.subTest(value=value):
                config = Config.from_dict({'model': {'max_completed_responses': value}})
                self.assertEqual(config.model.max_completed_responses, value)
                self.assertEqual(Config.from_dict(config.to_dict()).model.max_completed_responses, value)
        for value in (True, False, 0, -1, 1.5, '180', float('inf')):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'model': {'max_completed_responses': value}})

    def test_precedence_and_path_origins(self):
        self.save({'features': {'enable_wait': False}, 'model': {'codex_home': 'auth'},
                   'images': {'reuse_exact_images': False}, 'run': {'gpu': 2}})
        env = {'CODEX_HOME': '/old/auth', 'AURIGA_CONFIG': str(self.path),
               'AURIGA_IMAGE_SETTINGS': '{"transport_format":"jpeg","reuse_exact_images":true}'}
        resolved = Config.load(environ=env, overrides={'run': {'gpu': 0}, 'features': {'enable_wait': True}})
        self.assertEqual(resolved.run.gpu, 0)
        self.assertTrue(resolved.features.enable_wait)
        self.assertEqual(resolved.model.codex_home, str(self.root / 'auth'))
        self.assertEqual(resolved.images.transport_format, 'jpeg')
        self.assertFalse(resolved.images.reuse_exact_images)
        self.assertEqual(Config.load(self.path, environ={}, overrides={'model': {'codex_home': 'local-auth'}}).model.codex_home,
                         str(Path.cwd() / 'local-auth'))

    def test_interpreter_paths_keep_their_symlinks(self):
        # A virtualenv's bin/python is a symlink to the base interpreter; resolving it would start the base
        # interpreter without the environment's packages. Other path options still resolve.
        target = self.root / 'base' / 'python3.10'
        target.parent.mkdir()
        target.write_text('')
        venv = self.root / 'venv' / 'bin'
        venv.mkdir(parents=True)
        (venv / 'python').symlink_to(target)
        (self.root / 'checkout').mkdir()
        (self.root / 'link').symlink_to(self.root / 'checkout')
        self.save({'backend': {'python': 'venv/bin/python', 'root': 'link'}, 'policy': {'python': 'venv/bin/python'}})
        loaded = Config.load(self.path, environ={})
        self.assertEqual(loaded.backend.python, str(venv / 'python'))
        self.assertEqual(loaded.policy.python, str(venv / 'python'))
        self.assertEqual(loaded.backend.root, str((self.root / 'checkout').resolve()))
        built = Config.from_dict({'backend': {'python': str(self.root / 'venv' / 'bin' / '..' / 'bin' / 'python')}})
        self.assertEqual(built.backend.python, str(venv / 'python'))

    def test_snapshot_is_immutable_and_environment_independent(self):
        config = Config.from_dict({'run': {'tag': ['paired']}, 'features': {'disabled_tools': ['program_run']}})
        with self.assertRaises(FrozenInstanceError):
            config.features.enable_wait = False
        with patch.dict(os.environ, {'AURIGA_IMAGE_SETTINGS': 'broken JSON', 'CODEX_HOME': '/different/auth'}):
            restored = Config.from_dict(config.to_dict())
        self.assertEqual(restored, config)
        self.assertIsInstance(restored.features.disabled_tools, tuple)
        changed = config.with_overrides({'features': {'enable_wait': False}})
        self.assertTrue(config.features.enable_wait)
        self.assertFalse(changed.features.enable_wait)

    def test_sandbox_switch_is_strict_and_preserved_in_snapshots(self):
        self.assertFalse(Config.from_dict({}).features.sandbox_enabled)
        config = Config.load(self.save({'features': {'sandbox_enabled': True}}), environ={})
        self.assertTrue(config.features.sandbox_enabled)
        self.assertTrue(Config.from_dict(config.to_dict()).features.sandbox_enabled)
        disabled = Config.load(self.save({'features': {'sandbox_enabled': False}}), environ={})
        self.assertFalse(disabled.features.sandbox_enabled)
        self.assertFalse(Config.from_dict(disabled.to_dict()).features.sandbox_enabled)
        for value in ('false', 0, None):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'features': {'sandbox_enabled': value}})

    def test_sandbox_bubblewrap_path_resolves_next_to_its_file(self):
        self.assertIsNone(Config.from_dict({}).features.sandbox_bwrap)       # bwrap from PATH, then os.defpath
        loaded = Config.load(self.save({'features': {'sandbox_enabled': True, 'sandbox_bwrap': 'pinned/bwrap'}}),
                             environ={})
        self.assertEqual(loaded.features.sandbox_bwrap, str((self.root / 'pinned' / 'bwrap').resolve()))
        self.assertEqual(Config.from_dict(loaded.to_dict()), loaded)
        with patch.dict(os.environ, {'HOME': str(self.root)}):
            home = Config.from_dict({'features': {'sandbox_bwrap': '~/bubblewrap/bwrap'}})
        self.assertEqual(home.features.sandbox_bwrap, str(self.root.resolve() / 'bubblewrap' / 'bwrap'))
        for value in ('', ' ', 7, ['bwrap']):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'features': {'sandbox_bwrap': value}})

    def test_package_egress_switch_needs_the_sandbox(self):
        self.assertTrue(Config.from_dict({}).features.sandbox_package_egress)          # the PyPI proxy, as before
        config = Config.load(self.save({'features': {'sandbox_enabled': True, 'sandbox_package_egress': False}}),
                             environ={})
        self.assertFalse(config.features.sandbox_package_egress)
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        # Without the sandbox the shell uses the host network: the switch would not hold, so it is refused.
        with self.assertRaisesRegex(ConfigError, '^sandbox_package_egress_requires_sandbox_enabled$'):
            Config.from_dict({'features': {'sandbox_package_egress': False}})
        with self.assertRaisesRegex(ConfigError, 'sandbox_package_egress_requires_sandbox_enabled'):
            config.with_overrides({'features': {'sandbox_enabled': False}})
        for value in ('false', 0, None):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'features': {'sandbox_enabled': True, 'sandbox_package_egress': value}})

    def test_gateway_repository_default_uses_local_codex_home_without_reinterpreting_archives(self):
        for explicit in (None, {'features': {'enable_wait': False}}):
            with self.subTest(explicit=explicit):
                out = io.StringIO()
                argv = ['auriga', '--print-config']
                if explicit is not None:
                    argv.extend(['--config', str(self.save(explicit))])
                with patch.dict(os.environ, {'CODEX_HOME': '/unrelated/native-home',
                        'AURIGA_PRICE_CARD': '/unrelated/old-price-card.json'}, clear=True), \
                        patch('auriga.core.config.LOCAL_CONFIG_PATH', self.root / 'absent.local.json'), \
                        patch('sys.argv', argv), \
                        patch('auriga.apps.gateway.cli.serve', new_callable=AsyncMock) as serve, \
                        contextlib.redirect_stdout(out):
                    main()
                serve.assert_not_called()
                config = json.loads(out.getvalue())
                model = config['model']
                self.assertEqual((model['name'], model['effort']), ('gpt-6.1-sol', 'high'))
                self.assertEqual(model['codex_home'], str(Path('~/.codex').expanduser()))
                self.assertIsNone(model['price_card'])
                self.assertTrue(model['native_memories'])
                if explicit is not None:
                    self.assertFalse(config['features']['enable_wait'])
        archived = Config.from_dict({'version': 1})
        self.assertEqual(archived.model.name, 'gpt-6-astra')
        self.assertEqual(archived.model.codex_home, str(Path('~/.codex').expanduser()))
        self.assertTrue(archived.model.native_memories)

    def test_local_defaults_and_explicit_overrides_resolve_each_file_origin(self):
        local = self.root / 'local/auriga.local.json'
        local.parent.mkdir()
        local.write_text(json.dumps({'model': {'codex_home': 'provider', 'effort': 'low'}}))
        with patch('auriga.core.config.LOCAL_CONFIG_PATH', local):
            defaults = Config.load(environ={})
            self.assertEqual(defaults.model.name, 'gpt-6.1-sol')
            self.assertEqual(defaults.model.effort, 'low')
            self.assertEqual(defaults.model.codex_home, str(local.parent / 'provider'))
            self.save({'features': {'enable_wait': False}})
            partial = Config.load(environ={'AURIGA_CONFIG': str(self.path)})
            self.assertFalse(partial.features.enable_wait)
            self.assertEqual(partial.model, defaults.model)
            self.save({'model': {'codex_home': 'explicit-provider', 'effort': 'medium'}})
            explicit = Config.load(self.path, environ={'AURIGA_CONFIG': str(self.root / 'missing.json')})
            self.assertEqual(explicit.model.codex_home, str(self.root / 'explicit-provider'))
            self.assertEqual(explicit.model.effort, 'medium')
            override = Config.load(self.path, environ={}, overrides={'model': {'codex_home': 'cli-provider'}})
            self.assertEqual(override.model.codex_home, str(Path.cwd() / 'cli-provider'))

    def test_missing_local_file_preserves_public_defaults(self):
        with patch('auriga.core.config.LOCAL_CONFIG_PATH', self.root / 'missing.local.json'):
            config = Config.load(environ={})
        model = config.model
        self.assertEqual(config.queue.max_parallel, 60)
        self.assertEqual(Config().queue.max_parallel, 60)
        self.assertIsNone(Config.from_dict({'queue': {'max_parallel': None}}).queue.max_parallel)
        self.assertEqual((model.name, model.effort), ('gpt-6.1-sol', 'high'))
        self.assertEqual(model.codex_home, str(Path('~/.codex').expanduser()))
        self.assertFalse(config.features.sandbox_enabled)
        self.assertTrue(config.features.external_perception)
        self.assertTrue(config.features.vggt_height)
        self.assertTrue(config.features.object_table)
        self.assertTrue(config.features.scene3d)
        self.assertTrue(config.features.object_table_observe)
        self.assertTrue(config.features.scene3d_observe)
        self.assertTrue(config.features.held_perception)
        self.assertTrue(config.features.self_briefing)
        self.assertEqual(config.features.grip_non_empty_min_aperture_m, 0.0015)
        self.assertEqual(config.features.grip_rigid_min_aperture_m, 0.002)
        self.assertEqual(config.features.grip_wide_min_aperture_m, 0.003)

    def test_local_file_is_strictly_validated_before_explicit_overrides(self):
        local = self.root / 'auriga.local.json'
        self.save({'model': {'effort': 'high'}})
        for document in ('broken JSON', '[]', '{"model":{"api_key":"synthetic-secret"}}',
                         '{"model":{"effort":false}}'):
            with self.subTest(document=document), patch('auriga.core.config.LOCAL_CONFIG_PATH', local):
                local.write_text(document)
                with self.assertRaises(ConfigError):
                    Config.load(self.path, environ={}, overrides={'model': {'effort': 'high'}})

    def test_archived_config_and_queue_ignore_changed_local_defaults(self):
        from scripts.benchmark_queue import queue_config
        local = self.root / 'auriga.local.json'
        local.write_text(json.dumps({'model': {'codex_home': 'original-provider'}}))
        with patch('auriga.core.config.LOCAL_CONFIG_PATH', local):
            frozen = Config.load(environ={})
            snapshot = frozen.to_dict()
            local.write_text('broken JSON')
            self.assertEqual(Config.from_dict(snapshot), frozen)
            with patch.object(Config, 'load', side_effect=AssertionError('archive must not reload')):
                self.assertEqual(queue_config({'auriga_config': snapshot}), frozen)
            self.assertEqual(Config.from_dict({}).model.name, 'gpt-6-astra')
            self.assertEqual(Config.from_dict({}).model.codex_home, str(Path('~/.codex').expanduser()))

    def test_packaged_defaults_without_checkout_still_accept_explicit_config(self):
        package = self.root / 'package'
        package.mkdir()
        (package / 'default_config.json').write_text(json.dumps({'model': {'name': 'package-model'}}))
        self.save({'model': {'effort': 'medium'}})
        with patch('auriga.core.config.__file__', str(package / 'config.py')), \
                patch('auriga.core.config.LOCAL_CONFIG_PATH', self.root / 'absent.local.json'):
            self.assertEqual(Config.load(environ={}).model.name, 'package-model')
            explicit = Config.load(self.path, environ={})
        self.assertEqual((explicit.model.name, explicit.model.effort), ('package-model', 'medium'))

    def test_gateway_explicit_model_preserves_old_configuration_and_relative_home(self):
        self.save({'model': {'name': 'gpt-6-astra', 'effort': 'xhigh',
                             'codex_home': 'archived-auth', 'price_card': None}})
        out = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), \
                patch('sys.argv', ['auriga', '--config', str(self.path), '--print-config']), \
                patch('auriga.apps.gateway.cli.serve', new_callable=AsyncMock) as serve, \
                contextlib.redirect_stdout(out):
            main()
        serve.assert_not_called()
        model = json.loads(out.getvalue())['model']
        self.assertEqual((model['name'], model['effort']), ('gpt-6-astra', 'xhigh'))
        self.assertEqual(model['codex_home'], str(self.root / 'archived-auth'))
        self.assertIsNone(model['price_card'])

    def test_strict_schema_types_and_bounds(self):
        for value in ([], {'version': 2}, {'unknown': {}}, {'features': {'typo': True}},
                      {'features': {'enable_wait': 1}}, {'features': {'enable_wait': None}},
                      {'features': {'disabled_tools': 'robot_wait'}}, {'images': {'jpeg_quality': 0}},
                      {'run': {'gpu': True}}, {'run': {'wall_budget_s': float('nan')}},
                      {'model': {'name': ''}}, {'queue': {'oom_retry': {'max_retries': 21}}},
                      {'queue': {'oom_retry': {'initial_delay_s': 0}}}):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict(value)

    def test_robocasa_section_is_strict_and_stays_out_of_default_snapshots(self):
        self.assertNotIn('robocasa', Config().to_dict())                 # other environments keep their bytes
        recorded = {'backend': {'environment': 'robocasa', 'robot_model_id': 'panda-omron'},
                    'features': {'external_perception': False},
                    'robocasa': {'split': 'target', 'object_table': True, 'state_record': 'observation_v1',
                                 'assets_path': 'assets'}}
        config = Config.from_dict(recorded, base=self.root)
        self.assertEqual(config.robocasa.assets_path, str(self.root / 'assets'))
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        self.assertEqual(Config.from_dict({'backend': recorded['backend']}).robocasa.split, 'target')
        self.assertNotIn('robocasa', Config.from_dict({'backend': recorded['backend']}).to_dict())
        for value, error in (({**recorded, 'robocasa': {'object_table': True}},
                              'robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1'),
                             ({'robocasa': {'guidance': True}}, 'robocasa_settings_require_robocasa_backend'),
                             ({**recorded, 'robocasa': {'split': 'test'}}, 'invalid_config_choice'),
                             ({**recorded, 'robocasa': {'control': 'rpent'}}, 'unknown_config_keys'),
                             ({**recorded, 'robocasa': {'object_table': 1}}, 'invalid_config_type')):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict(value)

    def test_robocasa_tool_and_prompt_switches_state_what_their_text_needs(self):
        backend = {'environment': 'robocasa', 'robot_model_id': 'panda-omron'}
        record = dict(state_record='observation_v1')
        configured = Config.from_dict({'backend': backend, 'features': {'external_perception': False},
                                       'robocasa': dict(record, object_table=True, guidance=True,
                                                        sam_endpoint='http://127.0.0.1:18333', sam_timeout_s=30,
                                                        object_table_max_rows=20)})
        self.assertEqual((configured.robocasa.sam_endpoint, configured.robocasa.sam_timeout_s,
                          configured.robocasa.object_table_max_rows), ('http://127.0.0.1:18333', 30, 20))
        self.assertEqual(Config.from_dict(configured.to_dict()), configured)
        defaults = Config.from_dict({'backend': backend}).robocasa
        self.assertEqual((defaults.guidance, defaults.sam_endpoint, defaults.sam_timeout_s, defaults.object_table_max_rows),
                         (False, 'http://127.0.0.1:8333', 30.0, 20))
        # The guidance names only the published tools, with or without the world-point record.
        for robocasa in ({'guidance': True}, dict(record, guidance=True)):
            with self.subTest(robocasa=robocasa):
                self.assertTrue(Config.from_dict({'backend': backend, 'robocasa': robocasa}).robocasa.guidance)
        for robocasa, features, error in (
                (dict(guidance=True, object_table=True), {'external_perception': False},
                 'robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1'),
                (dict(sam_endpoint='127.0.0.1:18333'), {}, 'robocasa_sam_endpoint_must_be_http_url'),
                (dict(sam_endpoint='ftp://host'), {}, 'robocasa_sam_endpoint_must_be_http_url'),
                (dict(sam_timeout_s=0.5), {}, 'config_below_minimum'),
                (dict(object_table_max_rows=41), {}, 'config_above_maximum'),
                (dict(record, object_table=True), {}, 'robocasa_object_table_requires_external_perception_disabled'),
                (dict(record, object_table=True), {'external_perception': False, 'scene3d': True},
                 'robocasa_object_table_requires_external_perception_disabled'),
                (dict(record, object_table=True), {'external_perception': False, 'pose_skill': True},
                 'robocasa_object_table_requires_external_perception_disabled')):
            with self.subTest(robocasa=robocasa, features=features), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict({'backend': backend, 'features': features, 'robocasa': robocasa})
        for agent in ('claude_code', 'opencode'):
            with self.subTest(agent=agent), self.assertRaisesRegex(ConfigError, 'robocasa_requires_codex_agent_backend'):
                Config.from_dict({'backend': backend, 'agent': {'backend': agent}})

    def test_invalid_file_not_masked_by_explicit_override(self):
        self.save({'features': {'enable_wait': 'yes'}})
        with self.assertRaises(ConfigError):
            Config.load(self.path, environ={}, overrides={'features': {'enable_wait': True}})

    def test_legacy_profile_disables_calibration_dependent_tools(self):
        config = Config.from_dict({'features': {'observation_profile': 'rgb_proprio_v1'}})
        self.assertFalse(config.features.motion_review)
        self.assertTrue(config.features.enable_wait)

    def test_depth_features_default_off_and_require_explicit_sensor_profile(self):
        defaults = Config.from_dict({})
        self.assertEqual(defaults.features.observation_profile, ACTOR_PROFILE)
        for feature in ("depth_skills", "depth_auto_feedback", "depth_event_payload"):
            self.assertFalse(getattr(defaults.features, feature))
            with self.subTest(feature=feature):
                with self.assertRaisesRegex(ConfigError, "depth_features_require_rgbd"):
                    Config.from_dict({"features": {feature: True}})
                enabled = Config.from_dict({"features": {"observation_profile": DEPTH_ACTOR_PROFILE, feature: True,
                    **({"depth_auto_feedback": True} if feature == "depth_event_payload" else {})}})
                self.assertTrue(getattr(enabled.features, feature))
        with self.assertRaisesRegex(ConfigError, "requires_depth_auto_feedback"):
            Config.from_dict({"features": {"observation_profile": DEPTH_ACTOR_PROFILE, "depth_event_payload": True}})
        rgbd = Config.from_dict({"features": {"observation_profile": DEPTH_ACTOR_PROFILE}})
        self.assertTrue(rgbd.features.motion_review)
        self.assertFalse(rgbd.features.depth_skills)
        self.assertFalse(rgbd.features.depth_auto_feedback)
        self.assertFalse(rgbd.features.depth_event_payload)

    def test_cli_file_and_explicit_false_are_resolved_before_serve(self):
        self.save({'run': {'task': 'configured', 'tag': ['from-file']},
                   'features': {'tracking_guard': True, 'visual_review_model': 'gpt-6.1-sol', 'enable_wait': False}})
        with patch('sys.argv', ['auriga', '--config', str(self.path), '--enable-wait',
                                '--no-tracking-guard', '--no-visual-review-model', '--clear-tags']), \
                patch('auriga.apps.gateway.cli.serve', new_callable=AsyncMock) as serve:
            main()
        actual = serve.call_args.args[0]
        self.assertEqual(actual.task, 'configured')
        self.assertTrue(actual.enable_wait)
        self.assertFalse(actual.tracking_guard)
        self.assertIsNone(actual.visual_review_model)
        self.assertEqual(actual.tag, ())

    def test_print_config_starts_nothing_and_rejects_unknown_tools(self):
        self.save({'features': {'terminal': False}})
        out = io.StringIO()
        with patch('sys.argv', ['auriga', '--config', str(self.path), '--print-config']), \
                patch('auriga.apps.gateway.cli.serve', new_callable=AsyncMock) as serve, contextlib.redirect_stdout(out):
            main()
        serve.assert_not_called()
        self.assertFalse(json.loads(out.getvalue())['features']['terminal'])
        self.save({'features': {'disabled_tools': ['misspelled_tool']}})
        with patch('sys.argv', ['auriga', '--config', str(self.path), '--print-config']), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()

    def test_tool_disabled_in_direct_and_program_dispatch(self):
        identity = dict(run_id='config', episode_id='episode', env_instance_id='env', env_generation=1)
        store = Store(self.root / 'run', identity)
        self.addCleanup(store.close)
        config = Config.from_dict({'features': {'disabled_tools': ['robot_wait', 'robot_capabilities'], 'observation_profile': 'rgb_proprio_v1'}})
        harness = Harness(store, WaitFixtureRobot(self.root), config=config)
        harness.start()
        with self.assertRaisesRegex(ValueError, 'tool_disabled_by_config:robot_wait'):
            harness.dispatch('robot_wait', {'native_steps': 1, 'observation_id': harness.latest['observation_id']}, {'tool_call_id': 'direct'})
        runner = ProgramRunner(program_services(harness))
        try:
            result = runner.run({'source': "from auriga_client import AurigaClient\nr = AurigaClient().call('robot_capabilities')\nassert r['success'] is False\nassert 'tool_disabled_by_config:robot_capabilities' in r['contentItems'][0]['text']", 'timeout_s': 5}, {'thread_id': 'thread', 'turn_id': 'turn', 'tool_call_id': 'program'})
            self.assertEqual(result['status'], 'succeeded', store.resolve_artifact(result['stderr_ref'])[1])
            self.assertEqual(harness.robot.native_count, 0)
        finally:
            runner.close()


ROOT = Path(__file__).resolve().parents[1]


def robocasa_file(name, root):
    """Config.load of configs/<name> as the gateway CLI layers it, without a machine-local configs/auriga.local.json."""
    path = Path(root) / name
    path.write_text((ROOT / 'configs' / name).read_text())
    with patch('auriga.core.config.LOCAL_CONFIG_PATH', Path(root) / 'no-local-config.json'):
        return Config.load(path, environ={})


def setting(config, dotted):
    """The JSON value of one dotted setting of a Config (sections exported by to_dict, tuples as lists)."""
    value = config
    for part in dotted.split('.'):
        value = getattr(value, part)
    return value.to_dict() if hasattr(value, 'to_dict') else json.loads(json.dumps(value))


class BenchmarkModelBudgetTests(unittest.TestCase):
    def test_robodojo_benchmark_runs_keep_the_official_model_budget(self):
        base = {'run': {'benchmark': True}, 'features': {'observation_profile': 'rgb_proprio_v1'}}
        Config.from_dict(base).validate_launch()
        with self.assertRaisesRegex(ConfigError, 'robodojo_benchmark_requires_the_official_model_budget'):
            Config.from_dict({**base, 'model': {'max_completed_responses': 100}}).validate_launch()
        # Development runs and other environments' protocols may set their own budget.
        Config.from_dict({'model': {'max_completed_responses': 100}}).validate_launch()
        Config.from_dict({**base, 'backend': {'environment': 'robocasa'},
                          'model': {'max_completed_responses': 100}}).validate_launch()
        # Queue cases launch with --benchmark: the same check refuses a RoboDojo case at preflight.
        from scripts import benchmark_queue as queue
        case = dict(cwd=str(ROOT), run_dir='/nonexistent/budget-run', task='stack_bowls', seed=0, layout_id=0,
                    title='budget', tag=['budget'])
        with self.assertRaisesRegex(ConfigError, 'robodojo_benchmark_requires_the_official_model_budget'):
            queue.command(case, 0, config=Config.from_dict({'model': {'max_completed_responses': 100}}))


class RoboCasaConfigFileTests(unittest.TestCase):
    """configs/robocasa-dev.json is the development condition (the compliant worker under the policy_observations_v2
    profile with the official horizon, the public task rules, the step receipts and estimates and the executor's motion
    and carry-safety switches); configs/robocasa-official.json and configs/robocasa-sequential-dev.json are the same
    condition on the official sequential trial protocol."""

    # The robocasa section of configs/robocasa-dev.json, in file order.
    DEV_ROBOCASA = {
        'split': 'target', 'compliance': 'policy_observations_v2', 'success_check': 'every_step', 'horizon': 'official',
        'cameras': 'official_v1', 'state_record': 'observation_v1', 'episode_identity': 'instruction_only',
        'stage_step_receipts': True, 'preview_step_estimates': True, 'speed_control': True, 'step_economy': True,
        'carry_safety': True, 'object_table': True, 'legacy_worker_contract': False, 'legacy_task_queries': False,
        'legacy_navview_camera': False, 'legacy_world_maps': False, 'legacy_observation_contract': False,
        'guidance': True, 'public_task_rules': True, 'legacy_continuation': False,
        'sam_timeout_s': 30, 'object_table_max_rows': 20,
    }
    # Settings outside the robocasa section that decide the condition.
    DEV_SETTINGS = {
        'backend.environment': 'robocasa', 'backend.robot_model_id': 'panda-omron', 'agent.backend': 'codex',
        'model.name': 'gpt-6-astra', 'model.effort': 'high', 'model.native_memories': False,
        'model.max_completed_responses': 100,
        'model.request_model_aliases': ['gpt-5.6-terra=gpt-6-sol', 'gpt-6-astra=gpt-6.2-astra'],
        'model.http_503_provider_unavailable': True, 'model.compaction_tool_namespaces': False,
        'features.observation_profile': 'rgb_proprio_v1', 'features.completion_guidance': 'none',
        'features.bounded_continuation': True, 'features.recovery_evidence': True,
        'features.sandbox_enabled': True, 'features.sandbox_package_egress': False, 'features.enable_wait': False,
        'features.disabled_tools': ['robot_information', 'robot_policy_step'], 'features.default_task_notes': True,
        'features.self_briefing': False, 'features.task_instruction_overrides': False,
        'features.external_perception': False, 'features.vggt_height': False, 'features.object_table': False,
        'features.scene3d': False, 'features.object_table_observe': False, 'features.scene3d_observe': False,
        'features.held_perception': False, 'features.pose_skill': False, 'features.depth_skills': False,
    }

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_dev_condition_sets_every_robocasa_setting_it_needs_and_meets_the_profile(self):
        from auriga.core.config import robocasa_compliance_violations
        document = json.loads((ROOT / 'configs/robocasa-dev.json').read_text())
        self.assertEqual(list(document['robocasa'].items()), list(self.DEV_ROBOCASA.items()))
        self.assertEqual(document['run'], {})
        config = robocasa_file('robocasa-dev.json', self.root)
        for dotted, expected in self.DEV_SETTINGS.items():
            with self.subTest(setting=dotted):
                self.assertEqual(setting(config, dotted), expected)
        self.assertEqual(config.robocasa.trial_protocol, 'independent')
        self.assertIs(config.robocasa.world_points, True)
        self.assertEqual(robocasa_compliance_violations(config), [])
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        # The actor's shell and programs run in the OS sandbox, without package egress; the host's bubblewrap is not
        # part of the condition (features.sandbox_bwrap belongs to a machine-local configuration).
        self.assertIsNone(config.features.sandbox_bwrap)
        # Nor is the SAM service's address: the file leaves robocasa.sam_endpoint at the code default, and another
        # address belongs in a machine-local copy.
        from auriga.core.config import RoboCasaConfig
        self.assertEqual(config.robocasa.sam_endpoint, RoboCasaConfig().sam_endpoint)

    def test_the_dev_cases_get_fresh_memory_from_the_benchmark_group(self):
        # The file cannot carry a per-case path: the RoboCasa group makes the queue give every attempt its own empty
        # grasp-memory directory.
        group = json.loads((ROOT / 'benchmarks/robocasa365-target50-dev/group.json').read_text())
        self.assertEqual(group['auriga_adapter']['grasp_memory_isolation'], 'fresh_per_attempt')

    def test_the_dev_condition_launches_only_with_an_episode_grasp_memory_dir(self):
        from auriga.core.config import default_grasp_memory_dir
        config = robocasa_file('robocasa-dev.json', self.root).with_overrides({'run': {'benchmark': True,
                                                                                       'task': 'OpenDrawer'}})
        self.assertEqual(Path(config.features.grasp_memory_dir), default_grasp_memory_dir())   # the file names none
        with self.assertRaisesRegex(ConfigError, 'robocasa_compliance_requires_own_grasp_memory_dir'):
            config.validate_launch()
        config.with_overrides({'features': {'grasp_memory_dir': str(self.root / 'episode-memory')}}).validate_launch()
        # The rule is the profile's: without it the shared store is allowed.
        config.with_overrides({'robocasa': {'compliance': 'none'}}).validate_launch()

    def test_launch_refuses_a_benchmark_task_without_public_rules(self):
        memory = str(self.root / 'episode-memory')
        rules = robocasa_file('robocasa-dev.json', self.root).with_overrides({'features': {'grasp_memory_dir': memory}})
        for task in ('OpenDrawer', 'NavigateKitchen', 'WeighIngredients', 'TurnOnSinkFaucet'):
            rules.with_overrides({'run': {'benchmark': True, 'task': task}}).validate_launch()
        # An unknown task, and the run.task default (a RoboDojo task) when a RoboCasa run names none.
        for task in ('NotATarget50Task', Config().run.task):
            with self.subTest(task=task), self.assertRaisesRegex(
                    ConfigError, f'^robocasa_public_task_rules_unavailable:{task}: '):
                rules.with_overrides({'run': {'benchmark': True, 'task': task}}).validate_launch()
        # Only a benchmark run with the switch on lists rules, so only that run needs the task's entry.
        rules.with_overrides({'run': {'task': 'NotATarget50Task'}}).validate_launch()
        rules.with_overrides({'run': {'benchmark': True, 'task': 'NotATarget50Task'},
                              'robocasa': {'public_task_rules': False}}).validate_launch()
        self.assertIs(Config.from_dict({'backend': {'environment': 'robocasa', 'robot_model_id': 'panda-omron'}})
                      .robocasa.public_task_rules, False)
        with self.assertRaisesRegex(ConfigError, 'robocasa_settings_require_robocasa_backend'):
            Config.from_dict({'robocasa': {'public_task_rules': True}})

    # configs/robocasa-report.json, the technical-report condition: its robocasa section in file order. Every setting
    # that decides the condition is stated, including those at their defaults.
    REPORT_ROBOCASA = {
        'split': 'target', 'compliance': 'none', 'success_check': 'action_end', 'horizon': 'none',
        'trial_protocol': 'independent', 'cameras': 'rpent_v1', 'state_record': 'none', 'episode_identity': 'full',
        'stage_step_receipts': False, 'preview_step_estimates': False, 'speed_control': False, 'step_economy': False,
        'carry_safety': False, 'object_table': True, 'legacy_worker_contract': True, 'legacy_task_queries': True,
        'legacy_navview_camera': True, 'legacy_world_maps': True, 'legacy_observation_contract': True,
        'guidance': True, 'public_task_rules': False, 'legacy_continuation': True, 'sam_timeout_s': 30,
        'object_table_max_rows': 20,
    }
    # Settings outside the robocasa section that decide it: revision 48f64ee's v1-parity condition, with the model
    # aliases of the v1 package (gpt-6-astra forwarded unchanged; 48f64ee's file added gpt-6-astra=gpt-6.2-astra).
    REPORT_SETTINGS = {
        'backend.environment': 'robocasa', 'backend.robot_model_id': 'panda-omron', 'agent.backend': 'codex',
        'model.name': 'gpt-6-astra', 'model.effort': 'high', 'model.native_memories': False,
        'model.max_completed_responses': 100, 'model.request_model_aliases': ['gpt-5.6-terra=gpt-6-sol'],
        'model.http_503_provider_unavailable': True, 'model.compaction_tool_namespaces': False,
        'features.observation_profile': 'rgb_proprio_v1', 'features.completion_guidance': 'none',
        'features.bounded_continuation': True, 'features.recovery_evidence': True,
        'features.sandbox_enabled': False, 'features.enable_wait': False, 'features.motion_review': False,
        'features.disabled_tools': ['robot_information', 'robot_policy_step'], 'features.default_task_notes': True,
        'features.self_briefing': False, 'features.task_instruction_overrides': False,
        'features.external_perception': False, 'features.vggt_height': False, 'features.object_table': False,
        'features.scene3d': False, 'features.object_table_observe': False, 'features.scene3d_observe': False,
        'features.held_perception': False, 'features.pose_skill': False, 'features.depth_skills': False,
        'features.wall_oss': False, 'features.lean_projection': False, 'features.actor_payload_profile': 'lean_v1',
    }
    # Every setting in which the effective report condition differs from the development condition, at its report
    # value (docs/development/robocasa.md, "Technical-report condition").
    REPORT_VS_DEV = {
        'model.request_model_aliases': ['gpt-5.6-terra=gpt-6-sol'],
        'features.sandbox_enabled': False, 'features.sandbox_package_egress': True,
        'robocasa.compliance': 'none', 'robocasa.success_check': 'action_end', 'robocasa.horizon': 'none',
        'robocasa.cameras': 'rpent_v1', 'robocasa.state_record': 'none', 'robocasa.episode_identity': 'full',
        'robocasa.public_task_rules': False, 'robocasa.stage_step_receipts': False,
        'robocasa.preview_step_estimates': False, 'robocasa.speed_control': False, 'robocasa.step_economy': False,
        'robocasa.carry_safety': False, 'robocasa.legacy_worker_contract': True, 'robocasa.legacy_task_queries': True,
        'robocasa.legacy_navview_camera': True, 'robocasa.legacy_world_maps': True,
        'robocasa.legacy_observation_contract': True, 'robocasa.legacy_continuation': True,
    }
    REPORT_EFFECTIVE = ROOT / 'tests/fixtures/robocasa_report_effective_config.json'

    def test_the_report_condition_sets_every_setting_that_decides_it(self):
        from auriga.core.config import ROBOCASA_REPORT_SETTINGS, RoboCasaConfig
        document = json.loads((ROOT / 'configs/robocasa-report.json').read_text())
        self.assertEqual(list(document['robocasa'].items()), list(self.REPORT_ROBOCASA.items()))
        self.assertEqual(document['run'], {})
        config = robocasa_file('robocasa-report.json', self.root)
        for dotted, expected in self.REPORT_SETTINGS.items():
            with self.subTest(setting=dotted):
                self.assertEqual(setting(config, dotted), expected)
        for name in ROBOCASA_REPORT_SETTINGS:
            self.assertIs(getattr(config.robocasa, name), True)
            self.assertIs(getattr(RoboCasaConfig(), name), False)                   # every switch defaults off
        self.assertIs(config.robocasa.world_points, True)
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        # The SAM service's address is machine-local, as for the development condition.
        self.assertEqual(config.robocasa.sam_endpoint, RoboCasaConfig().sam_endpoint)

    def test_the_effective_report_condition_equals_its_golden(self):
        """Every effective value, including what the file inherits from the defaults and configs/auriga.json: a later
        default change cannot alter the technical-report condition silently."""
        document = robocasa_file('robocasa-report.json', self.root).to_dict()
        for section in ('run', 'queue', 'library', 'scene', 'policy', 'wall_oss'):
            document.pop(section, None)
        for section, key in (('backend', 'root'), ('backend', 'python'), ('model', 'codex_home'),
                             ('features', 'grasp_memory_dir')):
            document.get(section, {}).pop(key, None)
        golden = json.loads(self.REPORT_EFFECTIVE.read_text())['config']
        self.assertEqual(json.dumps(document), json.dumps(golden))

    def test_the_report_condition_differs_from_the_dev_condition_in_exactly_its_switches(self):
        def flatten(document, prefix=''):
            flat = {}
            for key, value in document.items():
                flat.update(flatten(value, prefix + key + '.') if isinstance(value, dict) else {prefix + key: value})
            return flat
        report = flatten(robocasa_file('robocasa-report.json', self.root).to_dict())
        dev = flatten(robocasa_file('robocasa-dev.json', self.root).to_dict())
        self.assertEqual({key: report.get(key) for key in report.keys() | dev.keys() if report.get(key) != dev.get(key)},
                         self.REPORT_VS_DEV)

    def test_the_report_condition_launches_without_a_profile_and_no_profile_admits_it(self):
        from auriga.core.config import robocasa_compliance_violations
        config = robocasa_file('robocasa-report.json', self.root)
        self.assertEqual(robocasa_compliance_violations(config), [])                 # profile 'none'
        config.with_overrides({'run': {'benchmark': True, 'task': 'OpenDrawer'}}).validate_launch()
        with self.assertRaises(ConfigError) as caught:
            config.with_overrides({'robocasa': {'compliance': 'policy_observations_v2'}})
        self.assertIn('robocasa_', str(caught.exception))

    # The official conditions: every setting in which each differs from configs/robocasa-dev.json. Their seeds (7 for
    # the official cells, 11 for the sequential development cells) are case values of their benchmark groups.
    OFFICIAL = {'robocasa.trial_protocol': 'official_sequential', 'robocasa.split': 'pretrain'}
    SEQUENTIAL_DEV = {'robocasa.trial_protocol': 'official_sequential'}

    def test_the_official_conditions_are_the_dev_condition_on_the_sequential_protocol(self):
        """configs/robocasa-official.json differs from configs/robocasa-dev.json in exactly OFFICIAL (the official
        sequential protocol on split pretrain) and configs/robocasa-sequential-dev.json in exactly SEQUENTIAL_DEV (the
        same protocol on the development split target); both meet the profile, set no run field, and their groups pin
        the seed (7 and 11) and the split of every case."""
        import csv
        def flatten(document, prefix=''):
            flat = {}
            for key, value in document.items():
                flat.update(flatten(value, prefix + key + '.') if isinstance(value, dict) else {prefix + key: value})
            return flat
        from auriga.core.config import robocasa_compliance_violations
        dev = flatten(robocasa_file('robocasa-dev.json', self.root).to_dict())
        for name, expected, group, split, seed in (
                ('robocasa-official.json', self.OFFICIAL, 'robocasa365-target50-official', 'pretrain', 7),
                ('robocasa-sequential-dev.json', self.SEQUENTIAL_DEV, 'robocasa365-target50-sequential-dev', 'target',
                 11)):
            with self.subTest(condition=name):
                config = robocasa_file(name, self.root)
                flat = flatten(config.to_dict())
                self.assertEqual({key: flat.get(key) for key in flat.keys() | dev.keys() if flat.get(key) != dev.get(key)},
                                 expected)
                self.assertEqual((config.robocasa.split, config.robocasa.horizon, config.robocasa.public_task_rules,
                                  config.robocasa.carry_safety), (split, 'official', True, True))
                self.assertEqual(robocasa_compliance_violations(config), [])
                self.assertEqual(Config.from_dict(config.to_dict()), config)
                self.assertEqual(json.loads((ROOT / 'configs' / name).read_text())['run'], {})
                directory = ROOT / 'benchmarks' / group
                definition = json.loads((directory / 'group.json').read_text())
                self.assertEqual((definition['reference_protocol']['split'], definition['reference_protocol']['seed'],
                                  definition['auriga_adapter']['required_config']['robocasa.split']), (split, seed, split))
                with (directory / 'cases.csv').open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual({(row['split'], int(row['seed'])) for row in rows}, {(split, seed)})


ROBOCASA_BACKEND = {'environment': 'robocasa', 'robot_model_id': 'panda-omron'}
# Every setting policy_observations_v2 requires, at its required value.
COMPLIANT_V2 = {
    'backend': ROBOCASA_BACKEND, 'model': {'native_memories': False},
    'features': {'sandbox_enabled': True, 'sandbox_package_egress': False, 'completion_guidance': 'none',
                 'observation_profile': 'rgb_proprio_v1', 'external_perception': False, 'self_briefing': False},
    'robocasa': {'compliance': 'policy_observations_v2', 'success_check': 'every_step', 'cameras': 'official_v1',
                 'state_record': 'observation_v1', 'episode_identity': 'instruction_only', 'object_table': True},
}


def with_setting(document, dotted, value):
    """A deep copy of ``document`` with one dotted setting replaced."""
    document = json.loads(json.dumps(document))
    section, key = dotted.split('.')
    document.setdefault(section, {})[key] = value
    return document


class RoboCasaComplianceProfileTests(unittest.TestCase):
    """robocasa.compliance=policy_observations_v2 refuses every setting it forbids at config load (nothing is rewritten),
    the compliant worker settings refuse the combinations their worker cannot honour, and validate_launch refuses a
    shared or used grasp-memory directory."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_defaults_are_the_rpent_worker_behaviour_and_stay_out_of_snapshots(self):
        settings = Config.from_dict({'backend': ROBOCASA_BACKEND}).robocasa
        self.assertEqual((settings.compliance, settings.success_check, settings.horizon, settings.cameras,
                          settings.state_record, settings.episode_identity),
                         ('none', 'action_end', 'none', 'rpent_v1', 'none', 'full'))
        self.assertNotIn('robocasa', Config.from_dict({'backend': ROBOCASA_BACKEND}).to_dict())
        for name, value in (('compliance', 'strict'), ('success_check', 'every_action'), ('horizon', 'task'),
                            ('cameras', 'all'), ('state_record', 'rpent_v1'), ('episode_identity', 'none')):
            with self.subTest(name=name), self.assertRaisesRegex(ConfigError, 'invalid_config_choice:RoboCasaConfig.' + name):
                Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {name: value}})
        with self.assertRaisesRegex(ConfigError, 'robocasa_settings_require_robocasa_backend'):
            Config.from_dict({'robocasa': {'success_check': 'every_step'}})

    def test_every_profile_has_requirements_and_the_harness_knows_it(self):
        from auriga.core.config import ROBOCASA_COMPLIANCE_PROFILES, ROBOCASA_COMPLIANCE_REQUIREMENTS
        from auriga.core.observation_policy import COMPLIANCE_PROFILES
        self.assertEqual(set(COMPLIANCE_PROFILES), set(ROBOCASA_COMPLIANCE_PROFILES) - {'none'})
        self.assertEqual(set(ROBOCASA_COMPLIANCE_REQUIREMENTS), set(COMPLIANCE_PROFILES))

    def test_the_compliant_profile_loads_and_round_trips(self):
        config = Config.from_dict(COMPLIANT_V2, base=self.root)
        self.assertEqual(config.robocasa.compliance, 'policy_observations_v2')
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        # Without a horizon, and with the official one.
        Config.from_dict(with_setting(COMPLIANT_V2, 'robocasa.horizon', 'official'))

    def test_every_forbidden_setting_is_refused_and_named(self):
        from auriga.core.config import ROBOCASA_COMPLIANCE_REQUIREMENTS
        requirements = ROBOCASA_COMPLIANCE_REQUIREMENTS['policy_observations_v2']
        changed = {'robocasa.success_check': 'action_end', 'robocasa.cameras': 'rpent_v1', 'robocasa.state_record': 'none',
                   'robocasa.episode_identity': 'full', 'features.sandbox_enabled': False,
                   'features.sandbox_package_egress': True, 'features.completion_guidance': 'hook',
                   'model.native_memories': True,
                   # Operator text, auxiliary models and a resumed thread add to what the actor reads.
                   'run.task_notes': 'Pull the handle twice.', 'run.task_notes_source': 'operator',
                   'features.self_briefing': True, 'features.visual_review_model': 'gpt-6.1-sol', 'run.resume': True}
        report = ('robocasa.legacy_task_queries', 'robocasa.legacy_worker_contract', 'robocasa.legacy_navview_camera',
                  'robocasa.legacy_world_maps', 'robocasa.legacy_observation_contract', 'robocasa.legacy_continuation')
        self.assertEqual([dotted for dotted, _, _ in requirements], list(report) + list(changed))
        # Without the object table, which needs the observation record and would fail first without it.
        compliant = with_setting(COMPLIANT_V2, 'robocasa.object_table', False)
        for dotted, required, _why in requirements:
            if dotted in report:
                continue
            document = with_setting(compliant, dotted, changed[dotted])
            if dotted == 'features.sandbox_enabled':
                # Package egress off needs the sandbox; that check would refuse first, so egress is on here too.
                document = with_setting(document, 'features.sandbox_package_egress', True)
            with self.subTest(setting=dotted), self.assertRaises(ConfigError) as caught:
                Config.from_dict(document)
            message = str(caught.exception)
            self.assertTrue(message.startswith('robocasa_compliance_violation:policy_observations_v2: '), message)
            self.assertIn(f'{dotted}={json.dumps(changed[dotted])} (requires {json.dumps(required)}', message)
        # Each technical-report switch is refused under the profile: by the profile itself, or first by another rule it
        # cannot run with (a worker setting the profile requires, or the frozen report texts it needs).
        for dotted, error in (('robocasa.legacy_continuation',
                               'robocasa_legacy_reads_and_continuation_require_legacy_observation_contract'),
                              ('robocasa.legacy_task_queries',
                               'robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps'),
                              ('robocasa.legacy_world_maps', 'robocasa_legacy_world_maps_excludes_state_record'),
                              ('robocasa.legacy_navview_camera',
                               'robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras'),
                              ('robocasa.legacy_worker_contract',
                               'robocasa_instruction_only_identity_excludes_legacy_worker_contract'),
                              ('robocasa.legacy_observation_contract',
                               'robocasa_legacy_observation_contract_requires_legacy_navview_camera_and_world_maps')):
            with self.subTest(setting=dotted), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict(with_setting(compliant, dotted, True))
        # The profile never repairs a setting: a configuration without the compliant worker settings lists every one.
        with self.assertRaises(ConfigError) as caught:
            Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {'compliance': 'policy_observations_v2'}})
        for dotted in ('robocasa.success_check', 'robocasa.cameras', 'robocasa.state_record',
                       'robocasa.episode_identity'):
            self.assertIn(dotted + '=', str(caught.exception))

    def test_operator_notes_and_auxiliary_models_are_refused_before_a_case_launches(self):
        # The queue validates each case's launch configuration with the case's options as the gateway's CLI overrides;
        # under the profile an operator note or a visual review model never reaches a gateway.
        from auriga.apps.evaluation import queue
        memory = str(self.root / 'memory')
        config = Config.from_dict(with_setting(COMPLIANT_V2, 'features.grasp_memory_dir', memory))
        case = dict(cwd=str(ROOT), run_dir=str(self.root / 'c0123456789ab'), task='OpenDrawer', seed=2, layout_id=0,
                    title='compliant', tag=['compliant'], grasp_memory_dir=memory)
        self.assertIn('--benchmark', queue.command(case, 0, config=config))
        for extra, dotted in ((dict(task_notes='Pull twice.', task_notes_source='operator'), 'run.task_notes'),
                              (dict(visual_review_model='gpt-6.1-sol'), 'features.visual_review_model')):
            with self.subTest(setting=dotted), self.assertRaisesRegex(
                    ConfigError, r'^robocasa_compliance_violation:policy_observations_v2: .*' + re.escape(dotted) + '='):
                queue.command(dict(case, **extra), 0, config=config)

    def test_worker_settings_refuse_combinations_their_worker_cannot_honour(self):
        base = {'backend': ROBOCASA_BACKEND, 'features': {'external_perception': False}}
        for robocasa, error in (
                (dict(object_table=True), 'robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1'),
                (dict(horizon='official'), 'robocasa_official_horizon_requires_every_step_success_check'),
                # The technical-report switches: what their worker or their frozen texts cannot honour.
                (dict(legacy_world_maps=True, state_record='observation_v1'),
                 'robocasa_legacy_world_maps_excludes_state_record'),
                (dict(cameras='official_v1', legacy_navview_camera=True),
                 'robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras'),
                (dict(cameras='official_v1', legacy_world_maps=True),
                 'robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras'),
                (dict(success_check='every_step', legacy_task_queries=True, legacy_observation_contract=True,
                      legacy_navview_camera=True, legacy_world_maps=True),
                 'robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps'),
                (dict(success_check='every_step', legacy_world_maps=True),
                 'robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps'),
                (dict(episode_identity='instruction_only', legacy_worker_contract=True,
                      legacy_observation_contract=True, legacy_navview_camera=True, legacy_world_maps=True),
                 'robocasa_instruction_only_identity_excludes_legacy_worker_contract'),
                (dict(legacy_observation_contract=True, legacy_world_maps=True),
                 'robocasa_legacy_observation_contract_requires_legacy_navview_camera_and_world_maps'),
                (dict(legacy_observation_contract=True, legacy_navview_camera=True),
                 'robocasa_legacy_observation_contract_requires_legacy_navview_camera_and_world_maps'),
                (dict(legacy_task_queries=True),
                 'robocasa_legacy_worker_contract_and_task_queries_require_legacy_observation_contract'),
                (dict(legacy_worker_contract=True),
                 'robocasa_legacy_worker_contract_and_task_queries_require_legacy_observation_contract'),
                (dict(guidance=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_guidance_requires_legacy_world_maps_and_task_queries'),
                (dict(public_task_rules=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_public_task_rules_require_legacy_observation_contract_off'),
                (dict(stage_step_receipts=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_stage_step_receipts_require_current_tool_contracts'),
                (dict(preview_step_estimates=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_preview_step_estimates_require_current_tool_contracts'),
                (dict(speed_control=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_motion_switches_require_legacy_observation_contract_off'),
                (dict(step_economy=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_motion_switches_require_legacy_observation_contract_off'),
                (dict(carry_safety=True, legacy_observation_contract=True, legacy_navview_camera=True,
                      legacy_world_maps=True), 'robocasa_carry_safety_requires_legacy_observation_contract_off')):
            with self.subTest(robocasa=robocasa), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict(dict(base, robocasa=robocasa))
        # RPent's record, the navview camera and the v1 continuation turn run only with the frozen report texts: no
        # reported condition uses them under the current contracts, so alone they are refused.
        for robocasa in (dict(legacy_world_maps=True, object_table=True), dict(legacy_navview_camera=True),
                         dict(legacy_continuation=True)):
            with self.subTest(robocasa=robocasa), self.assertRaisesRegex(
                    ConfigError, 'robocasa_legacy_reads_and_continuation_require_legacy_observation_contract'):
                Config.from_dict(dict(base, robocasa=robocasa))
        # Each compliant setting also stands alone (development arms), and the object table runs on the record.
        for robocasa in (dict(success_check='every_step'), dict(success_check='every_step', horizon='official'),
                         dict(cameras='official_v1'), dict(state_record='observation_v1', object_table=True),
                         dict(episode_identity='instruction_only')):
            with self.subTest(robocasa=robocasa):
                Config.from_dict(dict(base, robocasa=robocasa))

    def test_launch_requires_an_own_absent_or_empty_grasp_memory_directory(self):
        def launch(memory, **run):
            document = with_setting(COMPLIANT_V2, 'features.grasp_memory_dir', str(memory))
            document['run'] = run
            return Config.from_dict(document).validate_launch()
        with self.assertRaisesRegex(ConfigError, 'robocasa_compliance_requires_own_grasp_memory_dir'):
            Config.from_dict(COMPLIANT_V2).validate_launch()                  # the shared default store
        with self.assertRaisesRegex(ConfigError, 'robocasa_compliance_requires_own_grasp_memory_dir'):
            launch(Path('~/.local/share/auriga/grasp-memory').expanduser())
        launch(self.root / 'absent')
        (self.root / 'empty').mkdir()
        launch(self.root / 'empty')
        (self.root / 'used').mkdir()
        (self.root / 'used' / 'grasps.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ConfigError, 'robocasa_compliance_requires_empty_grasp_memory_dir'):
            launch(self.root / 'used')
        (self.root / 'file').write_text('')
        with self.assertRaisesRegex(ConfigError, 'robocasa_compliance_requires_empty_grasp_memory_dir'):
            launch(self.root / 'file')
        with self.assertRaisesRegex(ConfigError, r'run\.resume=true \(requires false'):
            launch(self.root / 'used', resume=True, run_dir=str(self.root / 'run'))   # no resumed thread
        launch(self.root / 'used', replay=True, run_dir=str(self.root / 'run'))       # a read-only replay keeps it
        # Without a profile nothing about the memory directory is checked.
        Config.from_dict({'backend': ROBOCASA_BACKEND}).validate_launch()

    def test_frozen_checkouts_without_the_settings_run_them_only_at_their_defaults(self):
        from auriga.apps.evaluation import queue
        current = queue.runtime_config_schema(ROOT)
        older = {name: set(fields) for name, fields in current.items()}
        from auriga.core.config import ROBOCASA_COMPLIANT_SETTINGS
        older['RoboCasaConfig'] -= set(ROBOCASA_COMPLIANT_SETTINGS)
        plain = Config.from_dict({'backend': ROBOCASA_BACKEND, 'features': {'external_perception': False},
                                  'robocasa': {'split': 'target', 'guidance': True}}).to_dict()
        omissions = []
        projected = queue.project_config_for_runtimes(plain, [older], omissions)
        self.assertFalse(set(ROBOCASA_COMPLIANT_SETTINGS) & set(projected['robocasa']))
        changed = Config.from_dict(with_setting(plain, 'robocasa.cameras', 'rpent_v1')).to_dict()
        self.assertEqual(queue.project_config_for_runtimes(changed, [older]), projected)
        dev = robocasa_file('robocasa-dev.json', self.root).to_dict()
        with self.assertRaisesRegex(ValueError, r'unified_config_incompatible:robocasa\.'):
            queue.project_config_for_runtimes(dev, [older])
        every_step = Config.from_dict({'backend': ROBOCASA_BACKEND, 'robocasa': {'success_check': 'every_step'}}).to_dict()
        with self.assertRaisesRegex(ValueError, 'unified_config_incompatible:robocasa.success_check'):
            queue.project_config_for_runtimes(every_step, [older])

    def test_frozen_checkouts_without_the_report_switches_run_them_only_off(self):
        """A checkout without the technical-report switches (the reproduction revisions of the development and
        official conditions) runs a condition with them off exactly as this tree does: the queue omits them at their
        defaults and records the omission, and refuses a run that sets one."""
        from auriga.apps.evaluation import queue
        from auriga.core.config import ROBOCASA_REPORT_SETTINGS
        current = queue.runtime_config_schema(ROOT)
        older = {name: set(fields) for name, fields in current.items()}
        older['RoboCasaConfig'] -= set(ROBOCASA_REPORT_SETTINGS)
        dev = robocasa_file('robocasa-dev.json', self.root).to_dict()
        omissions = []
        projected = queue.project_config_for_runtimes(dev, [older], omissions)
        self.assertFalse(set(ROBOCASA_REPORT_SETTINGS) & set(projected['robocasa']))
        self.assertEqual([item['key'] for item in omissions], ['robocasa.' + name for name in ROBOCASA_REPORT_SETTINGS])
        self.assertEqual({item['reason'] for item in omissions}, {'target_schema_omits_default'})
        report = robocasa_file('robocasa-report.json', self.root).to_dict()
        with self.assertRaisesRegex(ValueError, r'^unified_config_incompatible:robocasa\.legacy_'):
            queue.project_config_for_runtimes(report, [older])
        self.assertEqual(queue.project_config_for_runtimes(report, [current]), report)


class ArchivedConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_fresh_workbench_consumes_one_config_and_persists_effective_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = Config.from_dict({'features': {'observation_profile': 'rgb_proprio_v1', 'enable_wait': False,
                                                   'disabled_tools': ['program_run']},
                                       'run': {'task': 'configured', 'seed': 3, 'layout_id': 2},
                                       'images': {'reuse_exact_images': False}, 'model': {'name': 'configured-model'}})
            with patch.object(Config, 'load', side_effect=AssertionError('unexpected reload')):
                workbench = Workbench(root / 'new', config=config)
            try:
                self.assertEqual((workbench.task, workbench.seed, workbench.layout_id), ('configured', 3, 2))
                self.assertNotIn('robot_wait', [tool['name'] for tool in workbench.actor_tools()])
                self.assertNotIn('program_run', [tool['name'] for tool in workbench.actor_tools()])
                self.assertEqual(workbench.session.model, 'configured-model')
                snapshot = Config.from_dict(json.loads((root / 'new/effective_config.json').read_text()))
                self.assertEqual(snapshot, workbench.config)
                self.assertEqual(workbench.harness.image_settings, snapshot.images.to_dict())
            finally:
                await workbench.close()

    async def test_resume_and_replay_restore_snapshot_instead_of_new_flags(self):
        for mode in ('resume', 'replay'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                saved = Config.from_dict({'features': {'enable_wait': False, 'motion_review': False,
                                                       'pi05': True, 'disabled_tools': ['program_run'],
                                                       'completion_guidance': 'none'},
                                          'run': {'task': 'archived', 'seed': 7, 'layout_id': 3},
                                          'model': {'name': 'archived-model'}, 'images': {'transport_format': 'jpeg'}})
                manifest = dict(schema_version='0.1', run_id='run', episode_id='ep', env_instance_id='env', env_generation=1,
                                actor_information_policy=ACTOR_POLICY, observation_profile=ACTOR_PROFILE,
                                effective_config=saved.to_dict())
                (root / 'manifest.json').write_text(json.dumps(manifest))
                incoming = Config.from_dict({'features': {'enable_wait': True}, 'run': {'task': 'different'}})
                workbench = Workbench(root, config=incoming, **{mode: True})
                try:
                    self.assertFalse(workbench.enable_wait)
                    self.assertEqual(workbench.completion_guidance, 'none')
                    self.assertTrue(workbench.pi05_enabled)
                    self.assertEqual((workbench.task, workbench.seed, workbench.layout_id), ('archived', 7, 3))
                    self.assertEqual(workbench.session.model, 'archived-model')
                    self.assertNotIn('program_run', [tool['name'] for tool in workbench.actor_tools()])
                    self.assertEqual(workbench.config.images.transport_format, 'jpeg')
                    self.assertEqual(json.loads((root / 'manifest.json').read_text()), manifest)
                finally:
                    await workbench.close()

class LatestFeatureConfigTests(unittest.IsolatedAsyncioTestCase):
    def test_latest_main_defaults_and_cli_overrides(self):
        config = Config.from_dict({})
        self.assertEqual(config.features.actor_payload_profile, 'lean_v1')
        self.assertTrue(config.features.default_task_notes)
        self.assertTrue(config.features.vision_compare)
        self.assertEqual(config.features.completion_guidance, 'hook')
        self.assertEqual(config.queue.memory_per_case_mib, 11264)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'config.json'
            path.write_text(json.dumps({'features': {'default_task_notes': False, 'vision_compare': False,
                                                    'actor_payload_profile': 'full_v1'}}))
            for flags, expected in (([], False), (['--default-task-notes', '--vision-compare'], True)):
                with patch('sys.argv', ['auriga', '--config', str(path), *flags]), \
                        patch('auriga.apps.gateway.cli.serve', new_callable=AsyncMock) as serve:
                    main()
                args = serve.call_args.args[0]
                self.assertEqual(args.default_task_notes, expected)
                self.assertEqual(args.vision_compare, expected)
                self.assertEqual(args.actor_payload_profile, 'full_v1')
                self.assertEqual(args.completion_guidance, 'hook')
                self.assertFalse(args.benchmark)  # Default hook must not block development launches.

    async def test_older_unified_snapshot_does_not_enable_new_prompt_notes(self):
        for mode in ('resume', 'replay'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                saved = Config.from_dict({'features': {'motion_review': False, 'actor_payload_profile': 'full_v1'}}).to_dict()
                del saved['features']['default_task_notes']
                del saved['features']['vision_compare']
                del saved['features']['completion_guidance']
                manifest = dict(schema_version='0.1', run_id='run', episode_id='ep', env_instance_id='env', env_generation=1,
                                actor_information_policy=ACTOR_POLICY, observation_profile=ACTOR_PROFILE,
                                task_notes='archived exact notes', task_notes_source='archived source',
                                effective_config=saved)
                (root / 'manifest.json').write_text(json.dumps(manifest))
                workbench = Workbench(root, config=Config.from_dict({}), **{mode: True})
                try:
                    self.assertFalse(workbench.default_task_notes)
                    self.assertTrue(workbench.vision_compare)
                    self.assertTrue(workbench.harness.vision_compare)
                    self.assertEqual(workbench.actor_payload_profile, 'full_v1')
                    self.assertEqual(workbench.completion_guidance, 'none')
                    self.assertIsNone(workbench.harness.home_check)
                    self.assertEqual(workbench.archived_task_notes['text'], 'archived exact notes')
                    self.assertEqual(json.loads((root / 'manifest.json').read_text()), manifest)
                finally:
                    await workbench.close()

    async def test_config_disables_comparison_in_harness_and_model_tools(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Config.from_dict({'features': {'vision_compare': False, 'default_task_notes': False,
                                                    'motion_review': False}})
            workbench = Workbench(Path(temporary) / 'run', config=config)
            try:
                self.assertFalse(workbench.default_task_notes)
                self.assertFalse(workbench.harness.vision_compare)
                available = {tool['name'] for tool in workbench.actor_tools()}
                self.assertNotIn('vision_compare', available)
                self.assertNotIn('skill_run', available)
                with self.assertRaisesRegex(ValueError, 'vision_compare_not_enabled_for_run'):
                    workbench.harness.dispatch('vision_compare', {}, {'tool_call_id': 'disabled'})
            finally:
                await workbench.close()

    async def test_legacy_resolved_notes_remain_separate_from_custom_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            custom = 'x' * 8000
            combined = 'archived default notes\n\n' + custom
            manifest = dict(schema_version='0.1', run_id='run', episode_id='ep', env_instance_id='env', env_generation=1,
                            actor_information_policy=ACTOR_POLICY, observation_profile=ACTOR_PROFILE,
                            benchmark=True, task_notes=combined, task_notes_source='default; custom',
                            task_notes_config=dict(default_enabled=True, default_version='archived-version',
                                                   custom_text=custom, custom_source='custom'))
            (root / 'manifest.json').write_text(json.dumps(manifest))
            workbench = Workbench(root, replay=True, config=Config.from_dict({}))
            try:
                self.assertEqual(workbench.config.run.task_notes, custom)
                self.assertEqual(workbench.config.run.task_notes_source, 'custom')
                self.assertEqual(workbench.archived_task_notes['text'], combined)
                self.assertEqual(workbench.archived_task_notes['config']['default_version'], 'archived-version')
                # The archived custom settings can still be reused for a fresh episode.
                workbench.config.with_overrides({'run': {'replay': False}}).validate_launch()
            finally:
                await workbench.close()

    def test_motion_thresholds_unified_in_config_and_propagated_to_consumers(self):
        from auriga.core.config import MOTION_THRESHOLD_FIELDS, motion_thresholds
        from auriga.robot.backends.robodojo.robodojo import RobotBackend

        repo_json = json.loads((Path(__file__).resolve().parents[1] / 'configs/auriga.json').read_text())
        for field_name in MOTION_THRESHOLD_FIELDS:
            self.assertIn(field_name, repo_json['features'], field_name)
        custom = Config.from_dict({
            'features': {
                'default_position_tolerance_m': 0.006,
                'soft_position_tolerance_m': 0.012,
                'relaxed_position_tolerance_m': 0.014,
                'compliant_position_tolerance_m': 0.020,
                'grip_empty_threshold_mm': 0.8,
                'grip_holding_threshold_mm': 4.0,
                'orientation_tolerance_rad': 0.15,
            }
        })
        thresholds = motion_thresholds(custom)
        self.assertEqual(thresholds['default_position_tolerance_m'], 0.006)
        self.assertEqual(thresholds['soft_position_tolerance_m'], 0.012)
        robot = RobotBackend(config=custom)
        self.assertEqual(robot.motion_thresholds['orientation_tolerance_rad'], 0.15)


class ModelPathConfigTests(unittest.TestCase):
    """Model relay settings: defaults keep the upstream relay, explicit values survive snapshots."""

    def test_completed_response_budget_defaults_to_180_and_accepts_positive_integers(self):
        from auriga.core.config import DEFAULT_MAX_COMPLETED_RESPONSES
        self.assertEqual(DEFAULT_MAX_COMPLETED_RESPONSES, 180)
        self.assertEqual(Config.from_dict({}).model.max_completed_responses, 180)
        # Archived snapshots from before the field keep the historical budget.
        archived = Config().to_dict()
        del archived['model']['max_completed_responses']
        self.assertEqual(Config.from_dict(archived).model.max_completed_responses, 180)
        for value in (None, 1, 100, 181):
            with self.subTest(value=value):
                config = Config.from_dict({'model': {'max_completed_responses': value}})
                self.assertEqual(config.model.max_completed_responses, value)
                self.assertEqual(Config.from_dict(config.to_dict()).model.max_completed_responses, value)
        for value in (True, False, 0, -1, 1.5, '180', float('inf')):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'model': {'max_completed_responses': value}})
        # null (no cap) needs the Codex relay; RoboCasa and the RoboDojo benchmark keep a positive budget.
        uncapped = {'model': {'max_completed_responses': None}}
        for agent in ('claude_code', 'opencode'):
            with self.subTest(agent=agent), self.assertRaisesRegex(
                    ConfigError, '^uncapped_model_budget_requires_codex_backend$'):
                Config.from_dict({**uncapped, 'agent': {'backend': agent}})
        with self.assertRaisesRegex(ConfigError, '^robocasa_requires_model_budget'):
            Config.from_dict({**uncapped, 'backend': {'environment': 'robocasa'}})
        with self.assertRaisesRegex(ConfigError, '^robodojo_benchmark_requires_the_official_model_budget'):
            Config.from_dict({**uncapped, 'run': {'benchmark': True},
                              'features': {'observation_profile': 'rgb_proprio_v1'}}).validate_launch()

    def test_request_model_aliases_parse_reject_malformed_or_chained_and_need_codex(self):
        from auriga.core.config import model_aliases
        self.assertEqual(Config.from_dict({}).model.request_model_aliases, ())
        entries = ['gpt-6-astra=gpt-6.2-astra', 'gpt-5.6-terra=gpt-6-sol']
        config = Config.from_dict({'model': {'request_model_aliases': entries}})
        self.assertEqual(model_aliases(config.model.request_model_aliases),
                         {'gpt-6-astra': 'gpt-6.2-astra', 'gpt-5.6-terra': 'gpt-6-sol'})
        self.assertEqual(config.to_dict()['model']['request_model_aliases'], entries)
        self.assertEqual(Config.from_dict(config.to_dict()), config)
        for bad, error in ((['a'], 'invalid_request_model_alias:a$'), (['a='], 'invalid_request_model_alias:a=$'),
                           (['=b'], 'invalid_request_model_alias:=b$'), (['a=a'], 'invalid_request_model_alias:a=a$'),
                           ([' a=b'], 'invalid_request_model_alias: a=b$'), (['a= b'], 'invalid_request_model_alias:a= b$'),
                           (['a=b=c'], 'invalid_request_model_alias:a=b=c$'),
                           (['a=b', 'a=c'], 'invalid_request_model_alias:a=c$'),
                           (['a=b', 'b=c'], '^chained_request_model_alias$'), (['a=b', 'c=a'], '^chained_request_model_alias$'),
                           ([''], 'invalid_config_list'), ('a=b', 'invalid_config_type'), ([1], 'invalid_config_type')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ConfigError, error):
                Config.from_dict({'model': {'request_model_aliases': bad}})
        # Only the Codex relay rewrites request models; other backends would ignore the list silently.
        for backend in ('claude_code', 'opencode'):
            with self.subTest(backend=backend), \
                    self.assertRaisesRegex(ConfigError, '^request_model_aliases_require_codex_backend$'):
                Config.from_dict({'model': {'request_model_aliases': entries[:1]}, 'agent': {'backend': backend}})
            self.assertEqual(Config.from_dict({'agent': {'backend': backend}}).model.request_model_aliases, ())
        with self.assertRaisesRegex(ConfigError, '^request_model_aliases_require_codex_backend$'):
            config.with_overrides({'agent': {'backend': 'opencode'}})

    def test_http_503_provider_unavailable_defaults_off_and_is_strictly_boolean(self):
        self.assertFalse(Config.from_dict({}).model.http_503_provider_unavailable)
        config = Config.from_dict({'model': {'http_503_provider_unavailable': True}})
        self.assertTrue(Config.from_dict(config.to_dict()).model.http_503_provider_unavailable)
        # A relay policy: every agent backend accepts it.
        self.assertTrue(config.with_overrides({'agent': {'backend': 'opencode'}}).model.http_503_provider_unavailable)
        for value in (1, 'true', None):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'model': {'http_503_provider_unavailable': value}})


def config_file(name):
    """Config.load of configs/<name> in place, without a machine-local configs/auriga.local.json."""
    with patch('auriga.core.config.LOCAL_CONFIG_PATH', ROOT / 'configs' / 'no-local-config.json'):
        return Config.load(ROOT / 'configs' / name, environ={})


def key_paths(document, prefix=''):
    """Dotted key paths of a snapshot document, in document order (a nested object contributes its keys)."""
    paths = []
    for key, value in document.items():
        paths += key_paths(value, prefix + key + '.') if isinstance(value, dict) else [prefix + key]
    return paths


class RoboColiseumSharedFieldSnapshotTests(unittest.TestCase):
    """The storage section and the field RoboColiseum added to a shared section (config.OMITTED_DEFAULT_FIELDS:
    model.route_failover) stay out of every snapshot at their defaults, so RoboDojo and RoboCasa snapshots keep the
    key structure of main + RoboCasa (a74e905, without the RoboCasa settings this tree no longer has). A RoboColiseum
    policy-config.json keeps both at their defaults too (config.POLICY_CONFIG_KEPT_DEFAULTS), as the evaluated
    RoboColiseum revision (59e0cb8) wrote them, because the gateway layers configs/auriga*.json under that file."""
    REFERENCE = ROOT / 'tests' / 'fixtures' / 'config_snapshot_keys_a74e905.json'
    DEFAULTS = {('model', 'route_failover'): {'routes': [], 'failures': 2, 'primary': 'primary', 'start_route': 0,
                                              'primary_probe_interval_s': 600, 'retry_delay_cap_s': 5}}
    # wall_oss fields of the Atom confidence judge: omitted at their defaults as well, so that snapshots keep the keys
    # of a checkout without the judge (tests/test_atom_mc_unset_identity.py).
    CONFIDENCE = (('wall_oss', 'atom_mc_min_probability'), ('wall_oss', 'atom_mc_prompt'),
                  ('wall_oss', 'atom_mc_gate_inferences'))
    # Optional Synergy-v3 P0/P1 fields: omitted at their defaults so existing snapshots stay byte-identical.
    SYNERGY = (('features', 'task_plan_required'), ('images', 'trim_mode'),
               ('wall_oss', 'atom_synergy'), ('wall_oss', 'atom_lock_passive_arm'),
               ('wall_oss', 'atom_invalidate_memory_on_manual_action'),
               ('wall_oss', 'atom_mc_remaining_steps_mode'), ('wall_oss', 'atom_mc_remaining_steps_cap'),
               ('wall_oss', 'atom_mc_calibration_temperature'), ('wall_oss', 'atom_mc_calibration_bias'),
               ('wall_oss', 'atom_mc_hazard_logit_mean'), ('wall_oss', 'atom_mc_hazard_logit_std'),
               ('wall_oss', 'atom_mc_hazard_drop_mean'), ('wall_oss', 'atom_mc_hazard_drop_std'),
               ('wall_oss', 'atom_mc_soft_warn_probability'), ('wall_oss', 'atom_dynamic_replan_min_steps'),
               ('wall_oss', 'atom_kinematic_stall_guard'), ('wall_oss', 'monitor_min_takeover_steps'),
               ('wall_oss', 'monitor_adaptive'), ('wall_oss', 'monitor_max_skip_chunks'),
               ('wall_oss', 'monitor_goal_aware'), ('wall_oss', 'monitor_reasoning_effort'),
               ('wall_oss', 'monitor_max_tokens'),
               ('wall_oss', 'atom_synergy_v4'), ('wall_oss', 'atom_arm_arbitration'),
               ('wall_oss', 'atom_arm_conflict_min_disp_m'), ('wall_oss', 'atom_arm_conflict_ratio'),
               ('wall_oss', 'atom_empty_close_retry_max'), ('wall_oss', 'atom_empty_close_lift_m'),
               ('wall_oss', 'atom_adaptive_budget_multiplier'),
               ('wall_oss', 'atom_adaptive_budget_use_calibrated'),
               ('wall_oss', 'atom_adaptive_budget_min_confidence'),
               ('wall_oss', 'atom_pareto_tier'), ('wall_oss', 'atom_max_actor_calls'),
               ('wall_oss', 'atom_finalize_on_call_cap'), ('wall_oss', 'atom_finalize_vla_fallback'))
    # Trajectory fusion, shadow grasp and grasp snap (wall_oss.fusion_mode .. atom_grasp_snap_near_m).
    FUSION = (('wall_oss', 'fusion_mode'), ('wall_oss', 'fusion_brake_rows'),
              ('wall_oss', 'fusion_brake_on_takeover'), ('wall_oss', 'shadow_grasp'),
              ('wall_oss', 'shadow_grasp_seeds'), ('wall_oss', 'atom_grasp_snap'),
              ('wall_oss', 'atom_grasp_snap_max_shift_m'), ('wall_oss', 'atom_grasp_snap_near_m'))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_rule_covers_exactly_the_shared_fields_in_every_environment(self):
        from auriga.core.config import OMITTED_DEFAULT_FIELDS, OMITTED_DEFAULT_SECTIONS, POLICY_CONFIG_KEPT_DEFAULTS
        self.assertEqual(OMITTED_DEFAULT_FIELDS, {key: None for key in (*self.DEFAULTS, *self.CONFIDENCE, *self.SYNERGY,
                                                                     *self.FUSION)})
        self.assertEqual({name: carried for name, (_, carried) in OMITTED_DEFAULT_SECTIONS.items()},
                         {'robocasa': None, 'robocoliseum': 'robocoliseum', 'storage': None})
        self.assertEqual(POLICY_CONFIG_KEPT_DEFAULTS, ('storage', 'model.route_failover'))

    def test_robodojo_and_robocasa_snapshots_keep_the_reference_key_structure(self):
        reference = json.loads(self.REFERENCE.read_text())
        self.assertEqual(key_paths(Config().to_dict()), reference['default'])
        self.assertEqual(key_paths(Config.from_dict({}).to_dict()), reference['default'])
        self.assertEqual(key_paths(robocasa_file('robocasa-official.json', self.root).to_dict()),
                         reference['robocasa-official.json'])

    def test_robocoliseum_snapshots_omit_them_at_their_defaults(self):
        from auriga.core.config import StorageConfig
        bare = Config.from_dict({'backend': {'environment': 'robocoliseum'}})
        document = bare.to_dict()
        self.assertIn('robocoliseum', document)           # its own section stays carried by its environment
        self.assertNotIn('storage', document)
        self.assertNotIn('route_failover', document['model'])
        self.assertEqual(Config.from_dict(document), bare)
        # The submission configuration's storage is not the default, so its snapshot exports it; its route failover
        # is the default (the hosted launch sets the routes).
        submission = config_file('robocoliseum-submission-s2.json')
        document = submission.to_dict()
        self.assertNotEqual(submission.storage, StorageConfig())
        self.assertEqual(document['storage'], submission.storage.to_dict())
        self.assertNotIn('route_failover', document['model'])
        self.assertEqual(Config.from_dict(document), submission)

    def test_a_policy_config_keeps_them_in_place_with_the_previous_bytes(self):
        from auriga.core.config import POLICY_CONFIG_KEPT_DEFAULTS, Section, StorageConfig
        configs = {name: config_file(name) for name in ('robocoliseum-submission-s2.json',)}
        configs['bare'] = Config.from_dict({'backend': {'environment': 'robocoliseum'}})
        for name, config in configs.items():
            with self.subTest(config=name):
                kept = config.to_dict(keep=POLICY_CONFIG_KEPT_DEFAULTS)
                # What the RoboColiseum writers wrote before: every section and field in declaration order, without
                # the unused agent and robocasa sections.
                previous = Section.to_dict(config)
                previous.pop('agent'), previous.pop('robocasa')
                # The confidence, synergy and fusion fields did not exist then: omitted at their defaults, the file keeps
                # those bytes.
                for section, key in (*self.CONFIDENCE, *self.SYNERGY, *self.FUSION):
                    previous[section].pop(key)
                self.assertEqual(json.dumps(kept, indent=2), json.dumps(previous, indent=2))
                self.assertEqual(kept['storage'], config.storage.to_dict())
                for (section, key), value in self.DEFAULTS.items():
                    self.assertEqual(kept[section][key], value)
                self.assertEqual(Config.from_dict(kept), config)
        self.assertEqual(configs['bare'].to_dict(keep=POLICY_CONFIG_KEPT_DEFAULTS)['storage'],
                         StorageConfig().to_dict())
        with self.assertRaisesRegex(ValueError, 'config_to_dict_keep_names_no_omitted_default:agent'):
            Config().to_dict(keep=('agent',))

    def test_non_default_values_are_exported_everywhere_and_omitted_fields_read_their_defaults(self):
        changed = Config.from_dict({'model': {'route_failover': {'routes': ['alternate:A_BASE:A_API_KEY']}}})
        document = changed.to_dict()
        self.assertEqual(document['model']['route_failover']['routes'], ['alternate:A_BASE:A_API_KEY'])
        self.assertEqual(Config.from_dict(document), changed)
        # At its default the field stays omitted.
        self.assertNotIn('route_failover', Config().to_dict()['model'])
        # default_document() restores it, so a snapshot without it (any RoboDojo or RoboCasa snapshot, or one
        # written before RoboColiseum) reads the default.
        complete = Config.default_document()
        for (section, key), value in self.DEFAULTS.items():
            with self.subTest(field=section + '.' + key):
                self.assertEqual(complete[section][key], value)
        resolved = Config.from_dict({})
        self.assertEqual(Config.from_dict(resolved.to_dict()), resolved)
        robocoliseum = resolved.with_overrides({'backend': {'environment': 'robocoliseum'}})
        self.assertNotIn('route_failover', robocoliseum.to_dict()['model'])
        self.assertEqual(robocoliseum.to_dict(keep=('model.route_failover',))['model']['route_failover'],
                         self.DEFAULTS['model', 'route_failover'])

    def test_the_example_file_is_a_valid_config_that_names_the_fields(self):
        document = json.loads((ROOT / 'configs' / 'auriga.example.json').read_text())
        for (section, key), value in self.DEFAULTS.items():
            with self.subTest(field=section + '.' + key):
                self.assertEqual(document[section][key], value)
        self.assertEqual(config_file('auriga.example.json').backend.environment, 'robodojo')


class RoboColiseumSettingsEnvironmentTests(unittest.TestCase):
    """robocoliseum.* is refused outside backend.environment='robocoliseum', as robocasa.* is outside 'robocasa'
    (robocoliseum_settings_require_robocoliseum_backend): a setting that would otherwise reach the Workbench or
    Harness hooks of another environment (submission_compliance, contact_geometry) fails closed."""
    COMPLIANT = {'features': {'sandbox_enabled': True}, 'model': {'native_memories': False}}
    SETTINGS = ({'robocoliseum': {'contact_geometry': 'registered'}}, {'robocoliseum': {'chunk_dispatch': True}},
                {**COMPLIANT, 'robocoliseum': {'submission_compliance': True}})

    def test_non_default_settings_require_the_robocoliseum_backend(self):
        for backend in ({}, {'environment': 'robodojo'}, ROBOCASA_BACKEND):
            for value in self.SETTINGS:
                with self.subTest(backend=backend, value=value), self.assertRaisesRegex(
                        ConfigError, '^robocoliseum_settings_require_robocoliseum_backend$'):
                    Config.from_dict({**value, 'backend': backend})
        for value in self.SETTINGS:
            with self.subTest(value=value):
                config = Config.from_dict({**value, 'backend': {'environment': 'robocoliseum'}})
                self.assertEqual(Config.from_dict(config.to_dict()), config)

    def test_the_default_section_is_accepted_everywhere_and_switching_away_is_refused(self):
        for backend in ({}, ROBOCASA_BACKEND):
            with self.subTest(backend=backend):
                Config.from_dict({'backend': backend, 'robocoliseum': {}})
        selected = Config.from_dict({'backend': {'environment': 'robocoliseum'},
                                     'robocoliseum': {'contact_geometry': 'registered'}})
        with self.assertRaisesRegex(ConfigError, 'robocoliseum_settings_require_robocoliseum_backend'):
            selected.with_overrides({'backend': {'environment': 'robodojo'}})


class RetiredTextVersionReadTests(unittest.TestCase):
    """Archived snapshots that recorded a retired text version with its feature off still load (review item 4.6)."""

    def _snapshot(self, **robocoliseum):
        document = Config.from_dict({'backend': {'environment': 'robocoliseum'}}).to_dict()
        document.setdefault('robocoliseum', {}).update(robocoliseum)
        return document

    def test_a_retired_version_with_the_feature_off_reads_as_the_kept_version(self):
        config = Config.from_dict(self._snapshot(keepalive_notice=False, keepalive_notice_version='v1',
                                                 s2_manipulation_guidance=False,
                                                 s2_manipulation_guidance_version='v2'))
        self.assertEqual(config.robocoliseum.keepalive_notice_version, 'v2')
        self.assertEqual(config.robocoliseum.s2_manipulation_guidance_version, 'v3')

    def test_a_retired_version_with_the_feature_on_is_refused(self):
        with self.assertRaises(ConfigError):
            Config.from_dict(self._snapshot(keepalive_notice=True, keepalive_notice_version='v1'))
        with self.assertRaises(ConfigError):
            Config.from_dict(self._snapshot(s2_manipulation_guidance=True, s2_manipulation_guidance_version='v1'))
