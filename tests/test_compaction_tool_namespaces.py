"""model.compaction_tool_namespaces: repair-on-explicit-400 for deferred namespaced history.

Codex 0.160 local auto-compaction sends ``/responses`` without the ``auriga`` namespace while its history keeps a
``tool_search`` discovery of Auriga's deferred tools and calls into that namespace; some relays reject such a request with
HTTP 400 "Missing namespace for function_call ...". With the switch on, only that rejected request is rebuilt (the
registered namespace appended to ``tools``, ``tool_choice="none"``, missing call namespaces) and resent once in the
same logical call; every accepted request, and every request with the switch off, is forwarded unchanged.
"""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.request import Request, urlopen

from auriga.core.config import Config, ConfigError
from auriga.core.contracts import digest
from auriga.core.storage.store import Store
from auriga.cortex.session.codex import (CodexSession, DYNAMIC_TOOL_NAMESPACE, _deferred_namespace_wire,
                                         _native_dynamic_tools)
from auriga.cortex.session.model_proxy import ModelRequestProxy
from auriga.cortex.session.wire import AnthropicMessagesWire, OpenAIResponsesWire
from auriga.cortex.session.wire.openai_responses import MISSING_NAMESPACE_MESSAGE

SCHEMA = dict(type='object', properties=dict(observation_id=dict(type='string'),
              pixel=dict(type='array', items=dict(type='integer'), minItems=2, maxItems=2)),
              required=['observation_id'], additionalProperties=False)
CATALOG = [
    dict(type='function', name='robot_observe', description='Eager observation fixture.',
         inputSchema=dict(type='object', properties={}, required=[], additionalProperties=False)),
    dict(type='function', name='depth_query', description='Deferred depth fixture.', deferLoading=True,
         inputSchema=SCHEMA),
]
WIRE_DEPTH = dict(type='function', name='depth_query', description='Deferred depth fixture.',
                  strict=False, defer_loading=True, parameters=SCHEMA)
# A relay's live rejection (HTTP 400) of a request that calls an undefined namespace.
RELAY_ERROR = dict(error=dict(
    message="Missing namespace for function_call 'depth_query'. It does not exist in the default namespace. "
            "Round-trip the model's function_call item with its namespace field included.",
    type='invalid_request_error', param='input[6].namespace', code=None))
COMPLETED = ('data: ' + json.dumps(dict(type='response.completed', response=dict(
    id='resp', model='fixture', status='completed', output=[],
    usage=dict(input_tokens=7, output_tokens=2)))) + '\n\n').encode()
WIRE = OpenAIResponsesWire()


def compaction_request(**overrides):
    """Shape of the Codex 0.160 local auto-compaction /responses body.

    Probed with the real binary: no top-level tools, tool_choice "auto", and an
    additional_tools input item with an empty tools list.
    """
    namespace = dict(type='namespace', name=DYNAMIC_TOOL_NAMESPACE,
                     description='Auriga tools for robot observations, geometry, execution evidence and task support.',
                     tools=[deepcopy(WIRE_DEPTH)])
    request = dict(model='fixture', stream=True, store=False, tool_choice='auto', input=[
        dict(type='additional_tools', role='developer', tools=[]),
        dict(type='message', role='user', content=[dict(type='input_text', text='Pick the cup.')]),
        dict(type='tool_search_call', id='ts-1', call_id='search-1', execution='client', status='completed',
             arguments=dict(query='depth', limit=1)),
        dict(type='tool_search_output', id='tso-1', call_id='search-1', execution='client', status='completed',
             tools=[namespace]),
        dict(type='function_call', name='robot_observe', arguments='{}', call_id='call-1'),
        dict(type='function_call_output', call_id='call-1', output='observed'),
        dict(type='function_call', name='depth_query', arguments='{"observation_id":"obs-1"}', call_id='call-2'),
        dict(type='function_call_output', call_id='call-2', output='depth 0.42'),
        dict(type='message', role='user', content=[dict(type='input_text', text='Summarize the conversation.')]),
    ])
    request.update(overrides)
    return request


def session_for(directory, *, enabled):
    store = Store(directory, dict(run_id='compaction-namespaces', episode_id='ep',
                                  env_instance_id='env', env_generation=1))
    session = CodexSession(directory, store, lambda _: {},
                           config=Config.from_dict(dict(model=dict(compaction_tool_namespaces=enabled))))
    # The registration CodexSession.start() performs before the first model request.
    session.deferred_tools = frozenset(tool['name'] for tool in CATALOG if tool.get('deferLoading', False))
    session.deferred_tool_namespace = _deferred_namespace_wire(
        session._present_model_request(dict(tools=_native_dynamic_tools(CATALOG)))['tools'])
    return store, session


class RepairUnitTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store, self.session = session_for(self.temporary.name, enabled=True)
        self.addCleanup(self.store.close)

    def test_switch_defaults_off_and_is_codex_only(self):
        self.assertFalse(Config.from_dict({}).model.compaction_tool_namespaces)
        for backend in ('claude_code', 'opencode'):
            with self.subTest(backend=backend), \
                    self.assertRaisesRegex(ConfigError, '^compaction_tool_namespaces_requires_codex_backend$'):
                Config.from_dict(dict(model=dict(compaction_tool_namespaces=True), agent=dict(backend=backend)))
        with self.assertRaises(ConfigError):
            Config.from_dict(dict(model=dict(compaction_tool_namespaces=1)))

    def test_registered_namespace_is_codex_wire_form(self):
        namespace = self.session.deferred_tool_namespace
        self.assertEqual((namespace['type'], namespace['name']), ('namespace', DYNAMIC_TOOL_NAMESPACE))
        self.assertEqual(namespace['tools'], [WIRE_DEPTH])
        self.assertIsNone(_deferred_namespace_wire(_native_dynamic_tools(CATALOG[:1])))

    def test_compaction_shape_is_repaired(self):
        request = compaction_request()
        original = deepcopy(request)
        repaired, receipt = self.session._repair_tool_namespaces(request)
        self.assertEqual(request, original)
        expected = deepcopy(original)
        expected['tools'] = [self.session.deferred_tool_namespace]
        expected['tool_choice'] = 'none'
        expected['input'][6]['namespace'] = DYNAMIC_TOOL_NAMESPACE
        self.assertEqual(repaired, expected)
        self.assertNotIn('namespace', repaired['input'][4])  # Eager tools stay in the default namespace.
        self.assertEqual(receipt, dict(namespace=DYNAMIC_TOOL_NAMESPACE, namespace_tool_count=1,
            deferred_call_count=1, namespaced_call_count=1, discovery_output_count=1, tool_choice_set=True,
            previous_tool_choice='auto'))

    def test_tool_choice_is_always_none_and_existing_namespace_is_kept(self):
        for previous in ('none', None, 'missing', 'required'):
            with self.subTest(previous):
                request = compaction_request(tool_choice=previous, tools=[])
                if previous == 'missing':
                    del request['tool_choice']
                request['input'][6]['namespace'] = DYNAMIC_TOOL_NAMESPACE
                repaired, receipt = self.session._repair_tool_namespaces(request)
                self.assertEqual(repaired['tool_choice'], 'none')
                self.assertEqual(repaired['tools'], [self.session.deferred_tool_namespace])
                self.assertEqual((receipt['namespaced_call_count'], receipt['tool_choice_set']),
                                 (0, previous != 'none'))

    def test_no_shape_gate_beyond_deferred_history(self):
        # Shape cannot tell compaction from normal requests; the relay asks for a repair only after a 400.
        tool_search_only = compaction_request()
        tool_search_only['input'][0] = dict(type='additional_tools', role='developer',
                                            tools=[dict(type='tool_search', execution='client')])
        with_tools = compaction_request(tools=[dict(type='function', name='robot_observe', parameters={})])
        in_input = compaction_request()
        in_input['input'][0] = dict(type='additional_tools', role='developer',
                                    tools=[dict(type='tool_search', execution='client'),
                                           deepcopy(self.session.deferred_tool_namespace)])
        for name, request in (('tool_search_only', tool_search_only), ('with_tools', with_tools),
                              ('additional_tools', in_input)):
            with self.subTest(name):
                repaired, receipt = self.session._repair_tool_namespaces(request)
                self.assertEqual(repaired['tools'], [*(request.get('tools') or []), self.session.deferred_tool_namespace])
                self.assertEqual(repaired['tool_choice'], 'none')
                self.assertEqual(receipt['namespaced_call_count'], 1)

    def test_untouched_requests(self):
        no_deferred = compaction_request()
        del no_deferred['input'][2:4], no_deferred['input'][4:6]
        for name, request in (('no_deferred_history', no_deferred), ('no_input', dict(model='fixture'))):
            with self.subTest(name):
                repaired, receipt = self.session._repair_tool_namespaces(request)
                self.assertIs(repaired, request)
                self.assertIsNone(receipt)
        self.session.deferred_tool_namespace = None
        request = compaction_request()
        self.assertEqual(self.session._repair_tool_namespaces(request), (request, None))

    def test_missing_namespace_rejection_reads_json_and_sse_bodies(self):
        message = RELAY_ERROR['error']['message']
        self.assertIn(MISSING_NAMESPACE_MESSAGE, message)
        sse_error = ('event: error\ndata: ' + json.dumps(dict(type='error', **RELAY_ERROR)) + '\n\n').encode()
        sse_flat = ('data: ' + json.dumps(dict(type='error', message=message)) + '\n\n').encode()
        failed = ('event: response.failed\ndata: ' + json.dumps(dict(type='response.failed', response=dict(
            status='failed', output=[], **RELAY_ERROR))) + '\n\n').encode()
        for name, raw in (('json', json.dumps(RELAY_ERROR).encode()), ('sse_error', sse_error),
                          ('sse_flat', sse_flat), ('sse_failed', failed)):
            with self.subTest(name):
                self.assertIs(WIRE.missing_namespace_rejection(raw), True)
        other = dict(error=dict(message="Invalid value: 'auto'.", type='invalid_request_error'))
        for raw in (json.dumps(other).encode(), b'', b'not json', b'\xff', b'[1]', b'{"error": "text"}', COMPLETED,
                    b'[' * 100000):
            with self.subTest(raw=raw[:20]):
                self.assertIs(WIRE.missing_namespace_rejection(raw), False)


class RepairRelayTest(unittest.TestCase):
    """Actual HTTP through ModelRequestProxy, as CodexSession wires it, to a scripted upstream."""

    def setUp(self):
        self.requests = []
        # Scripted /responses answers (status, content_type, body); then 200 completed.
        self.answers = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *_): pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                owner.requests.append((self.path, body))
                status, content_type = 200, 'text/event-stream'
                if self.path.endswith('/compact'):
                    payload = b'{"object":"response.compaction","output":[],"usage":{"input_tokens":3,"output_tokens":1}}'
                elif owner.answers:
                    status, content_type, payload = owner.answers.pop(0)
                else:
                    payload = COMPLETED
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.upstream = f'http://127.0.0.1:{self.server.server_port}/v1'
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store, self.session = session_for(self.temporary.name, enabled=True)
        self.addCleanup(self.store.close)

    def forward(self, request, *, repair, path='/responses', setup=None, **proxy_kwargs):
        """Returns (upstream bodies, client bytes, repair events, proxy) for one logical call."""
        kwargs = dict(request_repair=self.session._repair_tool_namespaces) if repair else {}
        start = len(self.requests)
        with ModelRequestProxy(self.upstream, request_projection=self.session._present_model_request,
                               **kwargs, **proxy_kwargs) as proxy:
            if setup is not None:
                setup(proxy)
            with mock.patch.object(proxy.policy, '_retry_delay_seconds', return_value=0):
                with urlopen(Request(proxy.base_url + path, data=json.dumps(request).encode(), headers={
                        'Authorization': 'Bearer fixture-private', 'Content-Type': 'application/json'}),
                        timeout=5) as response:
                    received = response.read()
            deadline = time.monotonic() + 2
            while (not any(event['kind'] == 'model_call_finished' for event in proxy.events)
                   and time.monotonic() < deadline):
                time.sleep(0.01)
            events = [event for event in proxy.events if event['kind'] == 'model_request_tool_namespaces_repaired']
            return [body for _, body in self.requests[start:]], received, events, proxy

    def projected(self, request):
        return json.dumps(self.session._present_model_request(request), ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False).encode()

    def repaired(self, request):
        expected = deepcopy(request)
        expected['tools'] = [*(request.get('tools') or []), self.session.deferred_tool_namespace]
        expected['tool_choice'] = 'none'
        expected['input'][6]['namespace'] = DYNAMIC_TOOL_NAMESPACE
        return self.session._present_model_request(expected)

    def relay_400(self, kind='sse_unframed'):
        body = json.dumps(RELAY_ERROR).encode()
        if kind == 'sse_event':
            return 400, 'text/event-stream', ('event: error\ndata: ' + json.dumps(dict(type='error', **RELAY_ERROR))
                                              + '\n\n').encode()
        # Live relay behaviour: text/event-stream content type with an unframed JSON body.
        return 400, 'text/event-stream' if kind == 'sse_unframed' else 'application/json', body

    def normal_requests(self):
        tool_search = compaction_request(tool_choice='auto')
        tool_search['input'][0] = dict(type='additional_tools', role='developer',
                                       tools=[dict(type='tool_search', execution='client',
                                                   description='Search deferred tools.')])
        with_tools = compaction_request(tool_choice='auto', tools=[deepcopy(self.session.deferred_tool_namespace)])
        with_tools['input'][6]['namespace'] = DYNAMIC_TOOL_NAMESPACE
        in_input = compaction_request(tool_choice='auto')
        in_input['input'][0] = dict(type='additional_tools', role='developer',
                                    tools=[dict(type='tool_search', execution='client'),
                                           deepcopy(self.session.deferred_tool_namespace)])
        no_deferred = compaction_request()
        del no_deferred['input'][2:4], no_deferred['input'][4:6]
        return (('compaction_shape', compaction_request(), '/responses'),
                ('tool_search_history_additional_tools', tool_search, '/responses'),
                ('normal_with_tools', with_tools, '/responses'),
                ('namespace_in_additional_tools', in_input, '/responses'),
                ('no_deferred_history', no_deferred, '/responses'),
                ('compact_endpoint', compaction_request(), '/responses/compact'))

    def test_accepted_requests_are_forwarded_unchanged_and_never_repaired(self):
        for name, request, path in self.normal_requests():
            with self.subTest(name):
                bodies, _, events, proxy = self.forward(request, repair=True, path=path)
                plain, _, _, _ = self.forward(request, repair=False, path=path)
                self.assertEqual(bodies, plain)
                self.assertEqual(bodies, [self.projected(request)])
                self.assertEqual((events, proxy.tool_namespace_repair_count, proxy.attempt_count,
                                  proxy.request_count), ([], 0, 1, 1))

    def test_missing_namespace_400_is_retried_once_repaired(self):
        for kind in ('sse_unframed', 'json', 'sse_event'):
            with self.subTest(kind):
                tool_search = self.normal_requests()[1][1]
                self.answers[:] = [self.relay_400(kind)]
                bodies, received, events, proxy = self.forward(tool_search, repair=True)
                self.assertEqual(len(bodies), 2)
                self.assertEqual(bodies[0], self.projected(tool_search))  # First attempt unchanged.
                self.assertEqual(json.loads(bodies[1]), self.repaired(tool_search))
                self.assertIn(b'response.completed', received)
                self.assertNotIn(b'event: error', received)
                self.assertEqual((proxy.request_count, proxy.attempt_count, proxy.tool_namespace_repair_count),
                                 (1, 2, 1))
                self.assertIsNone(proxy.blocked_error)
                event, = events
                self.assertEqual((event['endpoint'], event['http_status'], event['retry_outcome'], event['retry_error']),
                                 ('/responses', 400, 'completed', None))
                self.assertEqual((event['deferred_call_count'], event['namespaced_call_count'],
                                  event['discovery_output_count'], event['tool_choice_set'], event['repair_count'],
                                  event['rejected_attempt_index'], event['retry_attempt_index']),
                                 (1, 1, 1, True, 1, 1, 2))
                self.assertFalse(any(e['kind'] == 'model_request_retry' for e in proxy.events))
                # The provider's message is matched, never recorded.
                self.assertNotIn('does not exist in the default namespace', json.dumps(proxy.events))

    def test_repaired_resend_keeps_the_admitted_model_alias_and_service_tier(self):
        self.answers[:] = [self.relay_400()]
        request = compaction_request(model='gpt-6-astra')
        bodies, received, events, proxy = self.forward(
            request, repair=True, model_aliases={'gpt-6-astra': 'gpt-6.2-astra'},
            setup=lambda proxy: setattr(proxy, 'service_tier', 'priority'))
        self.assertIn(b'response.completed', received)
        first, second = (json.loads(body) for body in bodies)
        self.assertEqual((first['model'], first['service_tier']), ('gpt-6.2-astra', 'priority'))
        self.assertEqual(second, {**self.repaired(request), 'model': 'gpt-6.2-astra', 'service_tier': 'priority'})
        event, = events
        self.assertEqual((event['requested_model'], event['model_alias_to']), ('gpt-6-astra', 'gpt-6.2-astra'))

    def test_robocoliseum_relay_options_keep_the_repair(self):
        # The RoboColiseum relay (one POST per attempt, transport diagnostics, pinned status verdict) repairs alike.
        self.answers[:] = [self.relay_400()]
        request = compaction_request()
        bodies, received, events, proxy = self.forward(request, repair=True, transport_evidence=True,
                                                       pinned_status_retry=True)
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0], self.projected(request))
        self.assertEqual(json.loads(bodies[1]), self.repaired(request))
        self.assertIn(b'response.completed', received)
        self.assertEqual((proxy.request_count, proxy.attempt_count, proxy.tool_namespace_repair_count), (1, 2, 1))
        event, = events
        self.assertEqual((event['retry_outcome'], event['rejected_attempt_index'], event['retry_attempt_index']),
                         ('completed', 1, 2))
        finished = [e for e in proxy.events if e['kind'] == 'model_request_finished']
        self.assertEqual([(e['http_status'], e['sse_terminal_type'], e['requested_stream']) for e in finished],
                         [(400, None, True), (200, 'response.completed', True)])

    def test_repaired_resend_goes_to_the_current_route_under_route_failover(self):
        self.answers[:] = [self.relay_400()]
        alternate = self.upstream.removesuffix('/v1') + '/alternate'
        start = len(self.requests)
        bodies, received, events, proxy = self.forward(compaction_request(), repair=True, route_failover=dict(
            routes=[dict(name='alternate', url=alternate, headers=None)], primary_name='primary'))
        self.assertIn(b'response.completed', received)
        self.assertEqual(json.loads(bodies[1]), self.repaired(compaction_request()))
        # A missing-namespace 400 is no route failure: both attempts go to the primary, which served the call.
        self.assertEqual([path for path, _ in self.requests[start:]], ['/v1/responses'] * 2)
        event, = events
        self.assertEqual((event['route'], event['retry_outcome']), ('primary', 'completed'))
        record = proxy.failover.record()
        self.assertEqual((record['route'], record['switches'], record['consecutive_failures'], record['served']),
                         ('primary', 0, 0, {'primary': 1, 'alternate': 0}))

    def test_other_400s_are_not_retried(self):
        other = dict(error=dict(message="Invalid value for 'tool_choice'.", type='invalid_request_error',
                                param='tool_choice', code=None))
        for name, answer in (('other_invalid_request', (400, 'application/json', json.dumps(other).encode())),
                             ('missing_namespace_but_422', (422, 'application/json', json.dumps(RELAY_ERROR).encode()))):
            with self.subTest(name):
                self.answers[:] = [answer]
                bodies, received, events, proxy = self.forward(compaction_request(), repair=True)
                self.assertEqual(bodies, [self.projected(compaction_request())])
                self.assertIn(b'event: error', received)
                self.assertEqual((events, proxy.request_count, proxy.attempt_count, proxy.tool_namespace_repair_count),
                                 ([], 0, 1, 0))

    def test_no_repair_without_deferred_history_or_retry_budget(self):
        no_deferred = self.normal_requests()[4][1]
        for name, request, kwargs in (('no_deferred_history', no_deferred, {}),
                                      ('max_retries_zero', compaction_request(), dict(max_retries=0))):
            with self.subTest(name):
                self.answers[:] = [self.relay_400()]
                bodies, received, events, proxy = self.forward(request, repair=True, **kwargs)
                self.assertEqual(bodies, [self.projected(request)])
                self.assertIn(b'event: error', received)
                self.assertEqual((events, proxy.request_count, proxy.attempt_count), ([], 0, 1))

    def test_flag_off_never_retries(self):
        self.answers[:] = [self.relay_400()]
        bodies, received, events, proxy = self.forward(compaction_request(), repair=False)
        self.assertEqual(bodies, [self.projected(compaction_request())])
        self.assertNotIn('tools', json.loads(bodies[0]))
        self.assertIn(b'event: error', received)
        self.assertEqual((events, proxy.request_count, proxy.attempt_count, proxy.tool_namespace_repair_count),
                         ([], 0, 1, 0))
        self.assertIsNotNone(proxy.blocked_error)

    def test_retry_failure_surfaces_through_the_failure_path(self):
        retry_error = dict(error=dict(message='Duplicate namespace.', type='invalid_request_error', code=None))
        for name, second in (('other_400', (400, 'application/json', json.dumps(retry_error).encode())),
                             ('missing_namespace_again', self.relay_400())):
            with self.subTest(name):
                self.answers[:] = [self.relay_400(), second]
                bodies, received, events, proxy = self.forward(compaction_request(), repair=True)
                self.assertEqual(len(bodies), 2)  # Repaired at most once.
                self.assertEqual(json.loads(bodies[1]), self.repaired(compaction_request()))
                self.assertIn(b'event: error', received)
                self.assertIn(b'model_request_failed', received)
                self.assertNotIn(b'response.completed', received)
                self.assertEqual((proxy.request_count, proxy.attempt_count, proxy.tool_namespace_repair_count),
                                 (0, 2, 1))
                self.assertIsNotNone(proxy.blocked_error)
                event, = events
                self.assertEqual(event['retry_outcome'], 'failed')
                self.assertEqual(event['retry_error']['http_status'], 400)
                failed = [e for e in proxy.events if e['kind'] == 'model_call_failed']
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0]['error']['http_status'], 400)

    def test_repair_hook_is_validated_and_codex_responses_only(self):
        with self.assertRaisesRegex(ValueError, '^model_proxy_request_repair_requires_callable$'):
            ModelRequestProxy(self.upstream, request_repair='repair')
        for wire in (OpenAIResponsesWire(client='opencode'), AnthropicMessagesWire()):
            with self.subTest(wire=wire.name + ':' + wire.client), self.assertRaisesRegex(
                    ValueError, '^model_proxy_request_repair_requires_codex_responses_wire$'):
                ModelRequestProxy(self.upstream, wire=wire, request_repair=self.session._repair_tool_namespaces)


class GoldenWithRepairTest(unittest.TestCase):
    """The switch on is inert unless the provider rejects a request for a missing namespace."""

    def test_every_golden_relay_scenario_is_unchanged_with_the_repair_hook(self):
        import wire_golden_fixture as golden
        from auriga.cortex.session import model_proxy
        recorded = json.loads(golden.FORWARDING_FIXTURE.read_text())['scenarios']
        calls = []
        def repair(request):
            calls.append(request)
            return request, None
        for name, kwargs in golden.scenarios():
            with self.subTest(scenario=name):
                kwargs = dict(kwargs, proxy_kwargs={**kwargs.get('proxy_kwargs', {}), 'request_repair': repair})
                current = golden.run_scenario(model_proxy, name, **kwargs)
                self.assertEqual(json.loads(json.dumps(current, sort_keys=True, ensure_ascii=False)), recorded[name])
        self.assertEqual(calls, [])


class RepairWiringTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        (self.source / 'config.toml').write_text('model = "gpt-6-astra"\n')
        (self.source / 'auth.json').write_text(json.dumps({'OPENAI_API_KEY': 'synthetic'}))
        patcher = mock.patch.dict(os.environ, {'CODEX_HOME': str(self.source),
            'PATH': str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop('OPENAI_BASE_URL', None)

    def session(self, enabled, name):
        store = Store(self.root / name, dict(run_id='wiring-' + name, episode_id='e',
                                            env_instance_id='i', env_generation=1))
        self.addCleanup(store.close)
        session = CodexSession(store.root, store, lambda _: {}, config=Config.from_dict(dict(
            features=dict(sandbox_enabled=False),
            model=dict(codex_home=str(self.source), compaction_tool_namespaces=enabled))))
        self.addCleanup(session.close)
        return store, session

    def test_relay_gets_the_repair_only_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                _, session = self.session(enabled, f'prepare-{enabled}')
                relay = mock.MagicMock(base_url='http://127.0.0.1:54321')
                relay.start.return_value = relay
                with mock.patch('auriga.cortex.session.codex.ModelRequestProxy', return_value=relay) as factory:
                    session._prepare()
                expected = session._repair_tool_namespaces if enabled else None
                self.assertEqual(factory.call_args.kwargs['request_repair'], expected)

    def start(self, session, store, tools, *, resume=False):
        """CodexSession.start() with the native process, socket and client replaced by doubles."""
        session.private.mkdir(parents=True, exist_ok=True)
        session.socket_path = self.root / (store.root.name + '.sock')
        session.socket_path.touch()
        # As in test_codex_requests: the sandbox double reports the app-server socket ready at once.
        session.sandbox = mock.Mock(host_socket_path='/proc/fixture/fd/pinned')
        session.sandbox.repair_socket_alias.return_value = True
        session.command, session.env, session.cli_executable = ['fixture-only'], {}, Path('/fixture/codex')
        session.model_proxy = mock.Mock()
        client = mock.MagicMock()
        client.initialize.return_value.model_dump.return_value = {}
        started = SimpleNamespace(thread=SimpleNamespace(id='fixture-thread'))
        client.thread_start.return_value = client.thread_resume.return_value = started
        if resume:
            session.codex_home.mkdir(parents=True, exist_ok=True)
            (session.codex_home / 'config.toml').write_text('model = "gpt-6-astra"\n')
            store.set_state('runtime', 'codex', dict(isolation=session.isolation, tools_digest=digest(tools)))
        with mock.patch.object(session, '_prepare', return_value='fixture'), \
                mock.patch.object(session, '_stop_previous_owned_processes'), \
                mock.patch.object(session, 'recover_history'), \
                mock.patch('auriga.cortex.session.codex.subprocess.Popen',
                           return_value=SimpleNamespace(pid=1, poll=lambda: 0)), \
                mock.patch('auriga.cortex.session.codex.RecordedClient', return_value=client):
            session.start(tools, 'instructions', resume_thread_id='fixture-thread' if resume else None)
        return client

    def test_start_registers_the_namespace_only_when_enabled(self):
        for enabled in (False, True):
            for resume in (False, True):
                with self.subTest(enabled=enabled, resume=resume):
                    store, session = self.session(enabled, f'start-{enabled}-{resume}')
                    client = self.start(session, store, deepcopy(CATALOG), resume=resume)
                    if enabled:
                        self.assertEqual(session.deferred_tool_namespace['tools'], [WIRE_DEPTH])
                    else:
                        self.assertIsNone(session.deferred_tool_namespace)
                    if not resume:
                        # The switch never changes the registration; the repair declares exactly that namespace.
                        registered = client.thread_start.call_args.args[0]['dynamicTools']
                        self.assertEqual(registered, session._present_model_request(
                            dict(tools=_native_dynamic_tools(CATALOG)))['tools'])
                        if enabled:
                            self.assertEqual(session.deferred_tool_namespace, _deferred_namespace_wire(registered))


if __name__ == '__main__':
    unittest.main()
