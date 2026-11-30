import errno
import json
import os
import subprocess
import sys
import tempfile
import unittest
import socket
from pathlib import Path
from unittest.mock import Mock, patch

from auriga.runtime.programs import isolation
from auriga.runtime.programs.isolation import CREATE_RULESET, program_network_isolation, restrict
from support.host_capabilities import landlock, landlock_abi, require


class IsolationCheck(unittest.TestCase):
    def test_ruleset_rights_follow_kernel_abi(self):
        # Linux UAPI rights: REFER since ABI 2, TRUNCATE since 3, IOCTL_DEV since 5.
        for abi, rights in [(1, 0x1fff), (2, 0x3fff), (3, 0x7fff),
                            (4, 0x7fff), (5, 0xffff), (6, 0xffff)]:
            with self.subTest(abi=abi):
                libc = Mock()
                created = []

                def syscall(number, *args):
                    if number == CREATE_RULESET:
                        if args[-1] == 1:
                            return abi
                        attrs, size, _ = args
                        created.append((attrs._obj.handled_access_fs,
                                        attrs._obj.handled_access_net, size))
                        return 42
                    return 0

                libc.syscall.side_effect = syscall
                libc.prctl.return_value = 0
                with patch('auriga.runtime.programs.isolation.ctypes.CDLL', return_value=libc), \
                        patch('auriga.runtime.programs.isolation.os.close') as close:
                    self.assertEqual(restrict([], [], tcp_ports=[] if abi >= 4 else None), abi)
                self.assertEqual(created, [(rights, 3 if abi >= 4 else 0, 16 if abi >= 4 else 8)])
                close.assert_called_once_with(42)

    def test_tcp_isolation_still_requires_abi_four(self):
        libc = Mock()
        libc.syscall.return_value = 3
        with patch('auriga.runtime.programs.isolation.ctypes.CDLL', return_value=libc):
            with self.assertRaisesRegex(RuntimeError, 'ABI >=4 required'):
                restrict([], [], tcp_ports=[])
        libc.syscall.assert_called_once_with(CREATE_RULESET, 0, 0, 1)

    def test_landlock_abi_query_reports_zero_without_landlock(self):
        for returned, expected in [(-1, 0), (0, 0), (1, 1), (4, 4)]:
            with self.subTest(returned=returned):
                libc = Mock()
                libc.syscall.return_value = returned
                with patch('auriga.runtime.programs.isolation.ctypes.CDLL', return_value=libc):
                    self.assertEqual(isolation.landlock_abi(), expected)
                libc.syscall.assert_called_once_with(CREATE_RULESET, 0, 0, 1)

    def test_empty_tcp_allowlist_with_socket_denial_needs_no_landlock_network_rules(self):
        # (tcp_ports, deny_socket_creation, abi) -> (tcp_ports passed to restrict, recorded mode).
        cases = [
            (([], True, 1), (None, 'seccomp_socket_denial')),
            (([], True, 3), (None, 'seccomp_socket_denial')),
            (([], True, 4), ([], 'landlock_tcp_and_seccomp_socket_denial')),
            (([], True, 6), ([], 'landlock_tcp_and_seccomp_socket_denial')),
            # Without socket denial, or with ports to allow, Landlock TCP rules stay required (restrict refuses < 4).
            (([], False, 1), ([], 'landlock_tcp')),
            (([443], True, 1), ([443], 'landlock_tcp_and_seccomp_socket_denial')),
            ((None, True, 1), (None, 'seccomp_socket_denial')),
            ((None, False, 6), (None, 'none')),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(program_network_isolation(*arguments), expected)

    def test_launcher_passes_no_tcp_rules_below_abi_four_when_sockets_are_denied(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = Path(directory) / 'spec.json'
            for abi, policy, expected in [
                    (1, dict(tcp_ports=[], deny_socket_creation=True), None),
                    (3, dict(tcp_ports=[], deny_socket_creation=True), None),
                    (4, dict(tcp_ports=[], deny_socket_creation=True), []),
                    (1, dict(tcp_ports=[443], deny_socket_creation=True), [443]),
                    (1, dict(tcp_ports=[], deny_socket_creation=False), [])]:
                with self.subTest(abi=abi, policy=policy):
                    spec.write_text(json.dumps(dict(policy, read_paths=['/r'], write_paths=['/w'],
                                                    bounded_program=True, env={'HOME': directory})))
                    with patch.object(sys, 'argv', ['isolation.py', str(spec), sys.executable, '-c', 'pass']), \
                            patch('platform.machine', return_value='x86_64'), \
                            patch.object(isolation, 'landlock_abi', return_value=abi), \
                            patch.object(isolation, 'restrict') as landlock, \
                            patch.object(isolation, 'restrict_program_syscalls') as seccomp, \
                            patch.object(isolation.os, 'chdir'), \
                            patch.object(isolation.os, 'execvpe') as execute:
                        isolation.launch()
                    landlock.assert_called_once_with(['/r'], ['/w'], [], expected)
                    seccomp.assert_called_once_with(deny_socket_creation=policy['deny_socket_creation'],
                                                    bounded_program=True)
                    execute.assert_called_once()

    def test_bounded_programs_deny_nested_namespaces(self):
        # Mocked libseccomp: record the rule of every syscall name. A userns-enabled container profile (needed by the
        # agent sandbox) admits unshare and setns, so the program filter must deny both itself.
        seccomp, numbers, rules = Mock(), {}, []
        seccomp.seccomp_init.return_value = 1
        seccomp.seccomp_syscall_resolve_name.side_effect = lambda name: numbers.setdefault(name.decode(), len(numbers))
        seccomp.seccomp_rule_add_array.side_effect = lambda context, action, number, count, argument: rules.append(
            (next(name for name, value in numbers.items() if value == number), action, count)) or 0
        seccomp.seccomp_load.return_value = 0
        with patch('auriga.runtime.programs.isolation.ctypes.CDLL', return_value=seccomp):
            isolation.restrict_program_syscalls(bounded_program=True)
        denied = {name for name, action, count in rules if action == 0x00050000 | errno.EPERM and count == 0}
        self.assertTrue({'unshare', 'setns', 'fork', 'ptrace'} <= denied, denied)
        self.assertNotIn('socket', denied)                    # socket denial is the separate deny_socket_creation
        seccomp.seccomp_release.assert_called_once_with(1)

    @require(landlock, "the program launcher denies reads through a real Landlock ruleset")
    def test_children_cannot_read_hidden_files(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            allowed = root / "actor"; allowed.mkdir()
            hidden = root / "hidden"; hidden.write_text("oracle")
            spec = root / "spec.json"
            spec.write_text(json.dumps(dict(read_paths=[p for p in ["/usr", "/bin", "/lib", "/lib64"] if Path(p).exists()],
                                            write_paths=[str(allowed)], env=dict(PATH="/usr/bin:/bin"))))
            command = f'echo permitted > "{allowed}/result"; cat "{hidden}"'
            result = subprocess.run([sys.executable, "-m", "auriga.runtime.programs.isolation", str(spec), "/bin/sh", "-c", command], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Permission denied", result.stderr)
            self.assertEqual((allowed / "result").read_text(), "permitted\n")
            self.assertNotIn(b"oracle", result.stdout)

    @require(landlock, "the program launcher denies TCP connects through real Landlock network rules")
    def test_children_cannot_connect_outside_the_tcp_allowlist(self):
        if landlock_abi() < 4:
            self.skipTest(f"Landlock TCP rules need ABI 4 (Linux 6.7); this kernel has ABI {landlock_abi()}")
        with tempfile.TemporaryDirectory() as root, socket.socket() as service:
            spec = Path(root) / "spec.json"
            spec.write_text(json.dumps(dict(read_paths=[p for p in ["/usr", "/bin", "/lib", "/lib64"] if Path(p).exists()],
                                            write_paths=[root], tcp_ports=[443], env=dict(PATH="/usr/bin:/bin"))))
            service.bind(("127.0.0.1", 0)); service.listen()
            program = f'import socket; socket.create_connection(("127.0.0.1", {service.getsockname()[1]}))'
            result = subprocess.run([sys.executable, "-m", "auriga.runtime.programs.isolation", str(spec), "/usr/bin/python3", "-c", program], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Permission denied", result.stderr)


if __name__ == "__main__":
    unittest.main()
