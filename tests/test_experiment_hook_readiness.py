"""Real read-only WebSocket upgrades; no model, thread or queue RPC is sent."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from auriga.apps.evaluation import completion as hook
from test_experiment_hook import THREAD, fake_codex


class UpgradeServer:
    def __init__(self,path,behaviors=('ready',),*,tcp=False):
        self.behaviors=list(behaviors)
        self.requests=[]
        self.extra_bytes=[]
        self.socket=socket.socket(socket.AF_INET if tcp else socket.AF_UNIX,socket.SOCK_STREAM)
        self.socket.bind(('127.0.0.1',0) if tcp else str(path))
        self.remote=('ws://127.0.0.1:'+str(self.socket.getsockname()[1]) if tcp else 'unix://'+str(path))
        self.socket.listen()
        self.socket.settimeout(.1)
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            try:
                client,_=self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with client:
                client.settimeout(.3)
                data=b''
                try:
                    while b'\r\n\r\n' not in data:
                        chunk=client.recv(4096)
                        if not chunk:break
                        data+=chunk
                    self.requests.append(data)
                    mode=self.behaviors.pop(0) if self.behaviors else 'ready'
                    if mode=='close':continue
                    if mode=='stall':
                        self.stop.wait(.2)
                        continue
                    headers=dict(line.split(b':',1) for line in data.split(b'\r\n')[1:] if b':' in line)
                    key=headers[b'Sec-WebSocket-Key'].strip()
                    accept=base64.b64encode(hashlib.sha1(key+b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest())
                    if mode=='bad-accept':accept=b'incorrect'
                    response=(b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                              b'Sec-WebSocket-Accept: '+accept+b'\r\n\r\n')
                    if mode=='http200':response=b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n'
                    client.sendall(response)
                    self.extra_bytes.append(client.recv(4096))
                except (OSError,KeyError):
                    continue

    def close(self):
        self.stop.set()
        self.socket.close()
        self.thread.join(2)


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.output=self.root/'queue';self.output.mkdir()
        hook.save_json(self.output/'state.json',{'status':'finished','cases':[{'status':'exited'}]})
        self.codex,self.calls=fake_codex(self.root)
        for name,value in (('TRANSPORT_PROBE_TIMEOUT_S',.08),('TRANSPORT_PROBE_INTERVAL_S',.01)):
            patcher=mock.patch.object(hook,name,value);patcher.start();self.addCleanup(patcher.stop)

    def server(self,behaviors=('ready',),tcp=False):
        server=UpgradeServer(self.root/'control.sock',behaviors,tcp=tcp)
        self.addCleanup(server.close)
        return server

    def notify(self,remote,**kwargs):
        return hook.notify_completion(self.output,THREAD,self.codex,remote=remote,
                                      transport_ready_timeout_s=.5,**kwargs)

    def test_reconnect_preflight_retries_handshake_then_submits_once(self):
        server=self.server(('close','bad-accept','ready'))
        receipt=self.notify(server.remote)
        self.assertEqual(receipt['status'],'sent')
        evidence=json.loads(Path(receipt['transport_readiness']).read_text())
        self.assertEqual([row['status'] for row in evidence['attempts']],['not_ready','not_ready','ready'])
        self.assertEqual(evidence['application_messages_sent'],0)
        self.assertTrue(evidence['attempts'][-1]['websocket_accept_verified'])
        self.assertEqual(len(self.calls.read_text().splitlines()),1)
        server.close()
        self.assertTrue(all(data.startswith(b'GET / HTTP/1.1') and b'queue' not in data for data in server.requests))
        self.assertTrue(all(data==b'' for data in server.extra_bytes))
        self.assertTrue(self.notify(server.remote,retry_not_sent=True)['already_claimed'])
        self.assertEqual(len(self.calls.read_text().splitlines()),1)

    def test_missing_socket_records_not_sent_and_requires_explicit_recovery(self):
        remote='unix://'+str(self.root/'control.sock')
        receipt=hook.notify_completion(self.output,THREAD,self.codex,remote=remote,transport_ready_timeout_s=.03)
        self.assertEqual(receipt['status'],'not_sent')
        self.assertFalse(receipt['cli_invoked'])
        self.assertFalse(self.calls.exists())
        self.assertEqual(json.loads(Path(receipt['transport_readiness']).read_text())['status'],'not_ready')
        server=self.server()
        self.assertTrue(self.notify(remote)['already_claimed'])
        self.assertFalse(self.calls.exists())
        recovered=self.notify(server.remote,retry_not_sent=True)
        self.assertEqual(recovered['status'],'sent')
        self.assertEqual(len(self.calls.read_text().splitlines()),1)
        self.assertEqual(len(list((self.output/'completion-hook/preflight-history').glob('*.json'))),1)
        self.assertTrue(Path(receipt['transport_readiness']).exists())

    def test_101_readiness_is_not_delivery_and_cli_failure_never_retries(self):
        server=self.server()
        (self.root/'fail').touch()
        receipt=self.notify(server.remote)
        self.assertEqual((receipt['status'],receipt['returncode']),('delivery_unknown',9))
        self.assertTrue(receipt['cli_invoked'])
        self.assertEqual(json.loads(Path(receipt['transport_readiness']).read_text())['status'],'ready')
        self.assertEqual(self.notify(server.remote,retry_not_sent=True)['status'],'delivery_unknown')
        self.assertEqual(len(self.calls.read_text().splitlines()),1)

    def test_claim_submission_guard_wins_over_stale_not_sent_receipt(self):
        artifacts=self.output/'completion-hook';artifacts.mkdir()
        hook.save_json(self.output/'.main-session-wake.json',{'thread_id':THREAD,'status':'delivery_unknown','cli_invoked':True})
        hook.save_json(artifacts/'receipt.json',{'thread_id':THREAD,'status':'not_sent','cli_invoked':False})
        with mock.patch.object(hook,'wait_transport_ready') as probe:
            result=self.notify('unix:///does-not-exist',retry_not_sent=True)
        probe.assert_not_called()
        self.assertEqual(result['status'],'delivery_unknown')
        self.assertFalse(self.calls.exists())

    def test_legacy_unknown_claim_without_cli_flag_is_not_recoverable(self):
        hook.save_json(self.output/'.main-session-wake.json',{'thread_id':THREAD,'status':'delivery_unknown'})
        result=self.notify('unix:///does-not-exist',retry_not_sent=True)
        self.assertEqual(result['status'],'delivery_unknown')
        self.assertFalse(self.calls.exists())

    def test_interrupted_preflight_can_only_resume_before_cli_marker(self):
        with mock.patch.object(hook,'wait_transport_ready',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):self.notify('unix:///waiting')
        saved=json.loads((self.output/'.main-session-wake.json').read_text())
        self.assertEqual(saved['status'],'transport_preflight')
        self.assertFalse(saved['cli_invoked'])
        self.assertFalse(self.calls.exists())
        server=self.server()
        self.assertEqual(self.notify(server.remote,retry_not_sent=True)['status'],'sent')

    def test_active_preflight_lock_prevents_concurrent_manual_recovery(self):
        entered=threading.Event();release=threading.Event()
        def pending(*args,**kwargs):
            entered.set();release.wait(2);return {'status':'ready'}
        with ThreadPoolExecutor() as pool,mock.patch.object(hook,'wait_transport_ready',side_effect=pending):
            first=pool.submit(self.notify,'unix:///fixture')
            self.assertTrue(entered.wait(1))
            second=self.notify('unix:///fixture',retry_not_sent=True)
            self.assertEqual(second['status'],'notification_in_progress')
            release.set()
            self.assertEqual(first.result(timeout=2)['status'],'sent')
        self.assertEqual(len(self.calls.read_text().splitlines()),1)

    def test_stalled_server_has_bounded_handshake_deadline(self):
        server=self.server(('stall',))
        started=time.monotonic()
        result=hook.wait_transport_ready(server.remote,self.root/'readiness.json',timeout_s=.04)
        self.assertLess(time.monotonic()-started,.3)
        self.assertEqual(result['status'],'not_ready')
        self.assertFalse(self.calls.exists())

    def test_non_upgrade_http_response_does_not_prove_ready(self):
        server=self.server(('http200',))
        with self.assertRaisesRegex(ConnectionError,'not_101'):
            hook._websocket_handshake(server.remote,.2)

    def test_existing_tcp_websocket_remote_remains_supported(self):
        server=self.server(tcp=True)
        self.assertEqual(self.notify(server.remote)['status'],'sent')
        self.assertEqual(len(self.calls.read_text().splitlines()),1)

    def test_invalid_timeout_is_rejected_without_claim_or_cli(self):
        for value in (True,0,-1,121,float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                hook.notify_completion(self.output,THREAD,self.codex,transport_ready_timeout_s=value)
        self.assertFalse((self.output/'.main-session-wake.json').exists())
        self.assertFalse(self.calls.exists())

    def test_pinned_native_app_server_accepts_upgrade_without_application_rpc(self):
        from codex_cli_bin import bundled_codex_path
        home=self.root/'native-home';home.mkdir()
        remote='unix://'+str(self.root/'native-control.sock')
        with (self.root/'native-stdout.log').open('w') as stdout, (self.root/'native-stderr.log').open('w') as stderr:
            child=subprocess.Popen([str(bundled_codex_path()),'--no-daemon','app-server','--listen',remote],
                env=dict(os.environ,CODEX_HOME=str(home)),cwd=self.root,stdout=stdout,stderr=stderr)
            try:
                evidence=hook.wait_transport_ready(remote,self.root/'native-readiness.json',timeout_s=5)
                self.assertEqual(evidence['status'],'ready')
                self.assertEqual(evidence['application_messages_sent'],0)
                self.assertTrue(evidence['attempts'][-1]['websocket_accept_verified'])
                self.assertFalse(self.calls.exists())
            finally:
                child.terminate()
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:child.kill();child.wait()


if __name__=='__main__':unittest.main()
