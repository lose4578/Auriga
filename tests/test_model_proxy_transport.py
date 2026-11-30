"""One wire POST per counted attempt; private framing diagnostics omit payloads.

Both apply with the relay's transport evidence (``transport_evidence=True``, the RoboColiseum backend's
``relay_transport_evidence``)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from auriga.cortex.session.model_proxy import ModelRequestProxy


class ProxyTransportTests(unittest.TestCase):
    def setUp(self):
        self.requests=[]
        self.disconnect_on_second=False
        self.partial=False
        self.noisy_types=False
        self.chunked=False
        self.done_only=False
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args):pass
            def do_POST(self):
                body=self.rfile.read(int(self.headers['Content-Length']))
                owner.requests.append((body,self.client_address[1]))
                if owner.disconnect_on_second and len(owner.requests)==2:
                    self.close_connection=True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                events=[dict(type='response.created')]
                if owner.noisy_types:
                    events.extend(dict(type='fixture.event.'+str(i),delta='private-reasoning-body') for i in range(100))
                if not owner.partial:
                    events.append(dict(type='response.completed',response=dict(
                        id='response-'+str(len(owner.requests)),model='fixture',status='completed',
                        output=[dict(type='message',content=[dict(type='output_text',text='private-output-body')])],
                        usage=dict(input_tokens=1,output_tokens=1))))
                payload=b''.join(b'data: '+json.dumps(event).encode()+b'\n\n' for event in events)
                if owner.done_only:
                    payload=b'data: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream; charset=utf-8')
                self.send_header('Authorization','Bearer private-response-header')
                self.send_header('X-Diagnostic-Private','private-arbitrary-header')
                if owner.chunked:self.send_header('Transfer-Encoding','chunked')
                else:self.send_header('Content-Length',str(len(payload)))
                self.send_header('Connection','keep-alive')
                self.end_headers()
                if owner.chunked:
                    self.wfile.write(f'{len(payload):x}\r\n'.encode()+payload+b'\r\n0\r\n\r\n')
                else:self.wfile.write(payload)
                self.wfile.flush()
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=True
        self.thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.02},daemon=True)
        self.thread.start()
        self.upstream='http://127.0.0.1:'+str(self.server.server_port)+'/v1'

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(1)

    @staticmethod
    def request(proxy,number=1):
        body=json.dumps(dict(model='fixture',input=[],fixture_number=number)).encode()
        with urlopen(Request(proxy.base_url+'/responses',data=body,
                             headers={'Content-Type':'application/json'}),timeout=3) as response:
            return response.read()

    @staticmethod
    def finished(proxy,count):
        deadline=time.monotonic()+1
        while time.monotonic()<deadline:
            events=[e for e in proxy.events if e['kind']=='model_call_finished']
            if len(events)>=count:return
            time.sleep(.005)
        raise AssertionError('proxy did not finish delivery bookkeeping')

    def test_post_body_disconnect_on_reused_socket_never_resends_inside_attempt(self):
        self.disconnect_on_second=True
        with ModelRequestProxy(self.upstream,max_retries=0,transport_evidence=True) as proxy:
            self.request(proxy,1)
            self.finished(proxy,1)
            with self.assertRaises(HTTPError):self.request(proxy,2)
            self.finished(proxy,2)
            self.assertEqual(len(self.requests),2)
            self.assertEqual(self.requests[0][1],self.requests[1][1])
            self.assertEqual(proxy.attempt_count,2)
            self.assertEqual(proxy.request_count,1)
            self.assertTrue(proxy.transport_blocked)
            error=proxy.blocked_error['evidence']
            self.assertEqual(error['classification'],'transport_incomplete')
            self.assertEqual(error['phase'],'awaiting_response_headers')
            self.assertEqual(error['transport_error_type'],'RemoteDisconnected')
            self.assertFalse(proxy.blocked_error['manual_retry_allowed'])

    def test_explicit_outer_recovery_is_counted_and_uses_a_fresh_socket(self):
        self.disconnect_on_second=True
        recovery=dict(max_rounds=1,initial_delay_s=.001,backoff_multiplier=1,max_delay_s=.001,
                      max_episode_delay_s=1,transport_incomplete=True)
        with ModelRequestProxy(self.upstream,max_retries=0,transport_evidence=True,transport_recovery=recovery,
                               recovery_gate=lambda:None) as proxy:
            self.request(proxy,1);self.finished(proxy,1)
            self.assertIn(b'response.completed',self.request(proxy,2))
            self.finished(proxy,2)
            self.assertEqual(len(self.requests),3)
            self.assertEqual(proxy.attempt_count,3)
            self.assertEqual(proxy.request_count,2)
            self.assertEqual(self.requests[1][0],self.requests[2][0])
            self.assertNotEqual(self.requests[1][1],self.requests[2][1])
            attempts=[e for e in proxy.events if e['kind']=='model_request_started']
            self.assertEqual([e['attempt_index'] for e in attempts],[1,1,2])
            self.assertEqual(sum(e['kind']=='model_transport_recovery_scheduled' for e in proxy.events),1)
            self.assertFalse(proxy.transport_blocked)

    def test_private_framing_metadata_has_no_output_reasoning_or_auth_headers(self):
        self.noisy_types=True;self.chunked=True
        with tempfile.TemporaryDirectory() as directory:
            metrics=Path(directory)/'transport.jsonl'
            with ModelRequestProxy(self.upstream,max_retries=0,transport_evidence=True,metrics_path=metrics) as proxy:
                self.request(proxy);self.finished(proxy,1)
                row=next(e for e in proxy.events if e['kind']=='model_request_finished')
                self.assertEqual(row['content_type'],'text/event-stream; charset=utf-8')
                self.assertEqual(row['transfer_encoding'],'chunked')
                self.assertTrue(row['sse_terminal_seen'])
                self.assertEqual(row['sse_terminal_type'],'response.completed')
                self.assertGreaterEqual(row['last_upstream_byte_s'],row['first_upstream_byte_s'])
                self.assertLessEqual(len(row['sse_event_counts']),64)
                self.assertEqual(sum(row['sse_event_counts'].values()),102)
            recorded=metrics.read_text()
            for private in ('private-reasoning-body','private-output-body','private-response-header',
                            'private-arbitrary-header','Authorization','X-Diagnostic-Private'):
                self.assertNotIn(private,recorded)

    def test_partial_response_records_missing_terminal_without_faking_completion(self):
        self.partial=True
        with ModelRequestProxy(self.upstream,max_retries=0,transport_evidence=True) as proxy:
            try:
                result=self.request(proxy)
            except HTTPError as error:
                result=error.read()
            self.assertIn(b'model_request_failed',result)
            self.assertNotIn(b'response.completed',result)
            self.finished(proxy,1)
            row=next(e for e in proxy.events if e['kind']=='model_request_finished')
            self.assertEqual(row['http_status'],200)
            self.assertEqual(row['sse_event_counts'],{'response.created':1})
            self.assertFalse(row['sse_terminal_seen'])
            self.assertIsNone(row['sse_terminal_type'])
            self.assertIsNotNone(row['last_upstream_byte_s'])
            self.assertFalse(row['timed_out'])
            self.assertEqual(proxy.request_count,0)
            self.assertEqual(proxy.attempt_count,1)

    def test_done_marker_is_diagnostic_not_success_or_usage(self):
        self.done_only=True
        with ModelRequestProxy(self.upstream,max_retries=0,transport_evidence=True) as proxy:
            try:result=self.request(proxy)
            except HTTPError as error:result=error.read()
            self.assertIn(b'model_request_failed',result)
            self.finished(proxy,1)
            event=next(e for e in proxy.events if e['kind']=='model_request_finished')
            self.assertEqual(event['sse_done_markers'],1)
            self.assertEqual(event['sse_pending_bytes'],0)
            self.assertFalse(event['sse_terminal_seen'])
            self.assertIsNone(event['sse_terminal_type'])
            self.assertFalse(event['usage_known'])
            self.assertEqual(proxy.request_count,0)


if __name__=='__main__':unittest.main()
