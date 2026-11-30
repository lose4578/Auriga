"""Explicit cancellation owns a response socket even after Connection: close."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen

from auriga.cortex.session.model_proxy import ModelRequestProxy,_InProcessAttempt


class ResponseCancellationTests(unittest.TestCase):
    def setUp(self):
        self.body_sent=threading.Event()
        self.release_upstream=threading.Event()
        self.requests=0
        self.partial_chunk=False
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args):pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                owner.requests+=1
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Transfer-Encoding','chunked')
                self.send_header('Connection','close')
                self.end_headers()
                value=b'data: {"type":"response.created"}\n\n'
                size=len(value)+(4096 if owner.partial_chunk else 0)
                self.wfile.write(f'{size:x}\r\n'.encode()+value)
                if not owner.partial_chunk:self.wfile.write(b'\r\n')
                self.wfile.flush();owner.body_sent.set()
                # No EOF, terminal event or next chunk until the test is done.
                owner.release_upstream.wait()
                self.close_connection=True
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=True
        self.server_thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.01},daemon=True)
        self.server_thread.start()

    def tearDown(self):
        self.release_upstream.set()
        self.server.shutdown();self.server.server_close();self.server_thread.join(1)

    @staticmethod
    def request(proxy):
        try:
            with urlopen(Request(proxy.base_url+'/responses',data=b'{"model":"fixture","input":[]}',
                                 headers={'Content-Type':'application/json'}),timeout=3) as response:
                return response.read()
        except HTTPError as error:return error.read()
        except (URLError,ConnectionError):return b'proxy_closed'

    def exercise(self,*,close_proxy=False,partial_chunk=False,tls=False):
        self.partial_chunk=partial_chunk
        first_byte,finished=threading.Event(),threading.Event()
        def event(value):
            if value['kind']=='model_response_first_byte':first_byte.set()
            if value['kind']=='model_call_finished':finished.set()
        proxy=ModelRequestProxy(('https' if tls else 'http')+'://127.0.0.1:'+str(self.server.server_port)+'/v1',
                                max_retries=0,on_event=event,transport_evidence=True).start()
        pool=ThreadPoolExecutor()
        future=pool.submit(self.request,proxy)
        try:
            self.assertTrue(self.body_sent.wait(1))
            self.assertTrue(first_byte.wait(1))
            with proxy.lock:
                state=next(iter(proxy.active.values()))
                attempt=state['process']
            self.assertIsNone(attempt.conn.sock)
            self.assertIsNotNone(attempt.read_socket)
            # Both explicit cancellation and close-all must release a read on
            # the detached HTTPResponse without waiting for upstream EOF.
            stopping=pool.submit(proxy.close if close_proxy else proxy.cancel_pending,
                                 *(() if close_proxy else ('runtime_inactivity_timeout',)))
            stopping.result(timeout=1)
            self.assertTrue(finished.wait(1))
            data=future.result(timeout=1)
            self.assertNotIn(b'response.completed',data)
            self.assertFalse(self.release_upstream.is_set())
            self.assertFalse(proxy.pending_requests)
            self.assertEqual(proxy.reserved_calls,0)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count,0)
            self.assertEqual(proxy.attempt_count,1)
            self.assertEqual(self.requests,1)
            self.assertIsNotNone(attempt.poll())
            self.assertIsNone(attempt.read_socket)
            metric=next(e for e in proxy.events if e['kind']=='model_request_finished')
            self.assertEqual(metric['response_connection'],'close')
            self.assertFalse(metric['sse_terminal_seen'])
        finally:
            self.release_upstream.set()
            proxy.close()
            pool.shutdown(wait=True)

    def test_cancel_releases_socket_detached_after_connection_close_headers(self):
        self.exercise()

    def test_cancel_releases_read_inside_an_incomplete_http_chunk(self):
        self.exercise(partial_chunk=True)

    def test_proxy_close_all_releases_detached_response_without_upstream_eof(self):
        self.exercise(close_proxy=True,partial_chunk=True)

    def test_finished_attempt_cannot_shutdown_connection_reused_by_next_owner(self):
        peer,transport=socket.socketpair()
        class Connection:
            sock=transport
            def close(self):self.sock.close()
        connection=Connection();old=_InProcessAttempt();new=_InProcessAttempt()
        try:
            old.set_connection(connection);old.own_read_socket(connection)
            old.set_connection(None)  # End ownership before returning to pool.
            new.set_connection(connection);new.own_read_socket(connection)
            old.kill_inprocess()
            transport.sendall(b'ok');self.assertEqual(peer.recv(2),b'ok')
            self.assertFalse(new.killed)
        finally:
            new.kill_inprocess();peer.close();transport.close()

    def test_cancellation_before_socket_registration_closes_late_transport(self):
        peer,transport=socket.socketpair()
        class Connection:
            sock=transport
            def close(self):self.sock.close()
        connection=Connection();attempt=_InProcessAttempt()
        try:
            attempt.kill_inprocess()
            attempt.own_read_socket(connection)
            peer.settimeout(.1)
            self.assertEqual(peer.recv(1),b'')
            self.assertIsNone(attempt.read_socket)
        finally:
            peer.close();transport.close()

    def test_tls_socket_duplicate_does_not_call_unsupported_ssl_dup(self):
        peer,transport=socket.socketpair()
        class TLSSocket:
            family,type,proto=transport.family,transport.type,transport.proto
            def fileno(self):return transport.fileno()
            def dup(self):raise NotImplementedError('SSLSocket.dup is unavailable')
            def shutdown(self,how):transport.shutdown(how)
            def close(self):transport.close()
        class Connection:
            sock=TLSSocket()
            def close(self):
                if self.sock is not None:self.sock.close()
        conn=Connection();attempt=_InProcessAttempt()
        try:
            attempt.set_connection(conn);attempt.own_read_socket(conn)
            self.assertFalse(os.get_inheritable(attempt.read_socket.fileno()))
            conn.sock=None  # HTTPResponse takes the live TLS socket.
            attempt.kill_inprocess()
            peer.settimeout(.1)
            self.assertEqual(peer.recv(1),b'')
        finally:
            attempt.set_connection(None);peer.close();transport.close()

    def test_real_https_connection_close_read_is_cancelled(self):
        openssl=shutil.which('openssl')
        if openssl is None:self.skipTest('local TLS fixture requires openssl')
        with tempfile.TemporaryDirectory(prefix='auriga-tls-fixture-') as directory:
            root=Path(directory);key=root/'key.pem';cert=root/'cert.pem'
            subprocess.run([openssl,'req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),
                '-out',str(cert),'-days','1','-subj','/CN=localhost',
                '-addext','subjectAltName=IP:127.0.0.1'],check=True,capture_output=True)
            # Pause the fixture listener before wrapping it; no shared service.
            self.server.shutdown();self.server_thread.join(1)
            context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert,key)
            self.server.socket=context.wrap_socket(self.server.socket,server_side=True)
            self.server_thread=threading.Thread(target=self.server.serve_forever,
                kwargs={'poll_interval':.01},daemon=True)
            self.server_thread.start()
            with mock.patch.dict(os.environ,{'SSL_CERT_FILE':str(cert)}):
                self.exercise(tls=True,partial_chunk=True)


if __name__=='__main__':unittest.main()
