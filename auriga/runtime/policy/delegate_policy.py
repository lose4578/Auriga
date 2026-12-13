"""Harness-side owner of the isolated XPolicyLab websocket client process.

The client (``policy_workers/xpolicylab_ws_client.py``) runs in its own
interpreter and only converts native policy captures into XPolicyLab requests.
This wrapper starts it, bounds every exchange by a wall-clock deadline and
poisons the process after any timeout or error, so a late reply can never be
consumed as the answer to a later request. A poisoned process is replaced by a
fresh connection at the next delegation start, never mid-delegation.
"""
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

CLIENT = Path(__file__).with_name("policy_workers") / "xpolicylab_ws_client.py"


class PolicyBridgeError(RuntimeError):
    """The client reported a failure; ``timeout`` distinguishes a missed deadline."""

    def __init__(self, message, *, timeout=False):
        super().__init__(message)
        self.timeout = timeout


class XPolicyLabProcessPolicy:
    def __init__(self, server_url, *, python=None, timeout_s=60.0, replan_steps=16, log_path,
                 evaluation_id="auriga", trial_id="auriga-delegation", start=True, adapter="wallx",
                 instruction_levels="l3_l2", atom_global_task="send", atom_recent_mode="auto",
                 allow_legacy_server=False, atom_long_term_max=None):
        if not isinstance(server_url, str) or not server_url.startswith(("ws://", "wss://")):
            raise ValueError("wall_oss_server_url_requires_websocket_url")
        if adapter not in ("wallx", "atom"):
            raise ValueError("unsupported_policy_adapter")
        if atom_global_task not in ("send", "omit") or (atom_global_task == "omit" and adapter != "atom"):
            raise ValueError("atom_global_task_omit_requires_adapter_atom")
        if atom_recent_mode not in ("auto", "explicit", "strict"):
            raise ValueError("unsupported_atom_recent_mode")
        self.adapter, self.instruction_levels, self.atom_global_task = adapter, instruction_levels, atom_global_task
        self.atom_recent_mode, self.allow_legacy_server = atom_recent_mode, bool(allow_legacy_server)
        if atom_long_term_max is not None and (type(atom_long_term_max) is not int or not 0 <= atom_long_term_max <= 10
                                               or adapter != "atom"):
            raise ValueError("atom_long_term_max_requires_adapter_atom_and_0_to_10")
        self.atom_long_term_max = atom_long_term_max
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("policy_timeout_must_be_positive_and_finite")
        self.server_url, self.timeout_s, self.replan_steps = server_url, float(timeout_s), replan_steps
        self.python = str(python) if python else sys.executable
        self.log_path, self.evaluation_id, self.trial_id = Path(log_path), evaluation_id, trial_id
        self.process, self.lines, self.metadata, self.log = None, None, None, None
        self.lock = threading.Lock()
        if start:
            self.start()

    @property
    def alive(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        """Connect a fresh client process and wait for the server handshake."""
        self.close()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("a")
        command = [self.python, str(CLIENT), "--stdio", "--server-url", self.server_url,
                   "--timeout", str(self.timeout_s), "--replan-steps", str(self.replan_steps),
                   "--evaluation-id", self.evaluation_id, "--trial-id", self.trial_id]
        if self.adapter == "atom":
            command += ["--adapter", "atom", "--instruction-levels", self.instruction_levels]
            if self.atom_global_task == "omit":
                # Only when omitting, so the default command line stays unchanged.
                command += ["--atom-global-task", "omit"]
            if self.atom_recent_mode != "auto":
                command += ["--atom-recent-mode", self.atom_recent_mode]
            if self.atom_long_term_max is not None:
                # Only when set (wall_oss.atom_long_term_max), so the default command line stays unchanged.
                command += ["--atom-long-term-max", str(self.atom_long_term_max)]
            if self.allow_legacy_server:
                command += ["--allow-legacy-server"]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        text=True, encoding="utf-8", env={**os.environ, "PYTHONUNBUFFERED": "1"})
        self.lines = queue.Queue()
        process, lines = self.process, self.lines

        def pump():
            # A dedicated reader keeps deadlines portable (no select() on pipes).
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, name="xpolicylab-client-reader", daemon=True).start()
        try:
            # Connect plus handshake: one bounded open and one bounded hello.
            self.metadata = self._receive(2 * self.timeout_s + 10, expected="ready")
        except BaseException:
            self.close()
            raise
        return self.metadata

    def _receive(self, timeout, *, expected):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise PolicyBridgeError("policy_client_response_timeout", timeout=True) from None
        if line is None:
            self.close()
            raise PolicyBridgeError("policy_client_exited_before_response")
        result = json.loads(line)
        if result.get("status") == "error":
            self.close()
            message = result.get("error") or "policy_client_error"
            raise PolicyBridgeError(message, timeout="Timeout" in message or "timeout" in message)
        if result.get("status") != expected:
            self.close()
            raise PolicyBridgeError("policy_client_status_mismatch")
        return result

    def _exchange(self, request, expected, timeout):
        with self.lock:
            if not self.alive:
                raise PolicyBridgeError("policy_client_not_running")
            try:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
            except OSError as error:
                self.close()
                raise PolicyBridgeError("policy_client_pipe_closed") from error
            return self._receive(timeout, expected=expected)

    def reset(self, *, task_id, context_key, memory=None, episode_key=None):
        """Start a new policy episode (fresh memory); reconnects a poisoned client first. Atom only: ``memory`` =
        'episode' with the same ``episode_key`` as the previous call continues the client's Atom episode instead (a
        restarted client starts a fresh one)."""
        if not self.alive:
            self.start()
        request = dict(op="reset", task_id=task_id, context_key=context_key)
        if memory is not None:
            request.update(memory=memory, episode_key=episode_key)
        return self._exchange(request, "reset", self.timeout_s + 10)

    def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None, *, mc_remaining_steps=None,
              mc_prompt="l2_only"):
        """``task_instruction`` (the episode's native task text) is forwarded only when given (Atom L3);
        ``task_levels`` (Atom model_choice: global_task, sub_task, atom) only when given."""
        request = dict(op="infer", capture_paths=[str(path) for path in capture_paths], instruction=instruction)
        if task_instruction is not None:
            request["task_instruction"] = task_instruction
        if task_levels is not None:
            request["task_levels"] = task_levels
        if mc_remaining_steps is not None:
            request["mc_remaining_steps"] = mc_remaining_steps
            if mc_prompt != "l2_only":
                request["mc_prompt"] = mc_prompt
        return self._exchange(request, "inference_completed", self.timeout_s + 10)

    def add_tail_frames(self, capture_paths):
        """Atom, explicit recent mode only: at the end of a call, hand the final chunk's capture (executed after the last
        inference) to the client so its head frames join the episode's frame table. Returns the client's reply
        (``added``, ``last_frame``, optional ``error``), or None without any exchange when it does not apply (another
        adapter or recent mode, or no running client)."""
        if self.adapter != "atom" or not self.alive or (self.metadata or {}).get("recent_mode") != "explicit":
            return None
        request = dict(op="tail_frames", capture_paths=[str(path) for path in capture_paths])
        return self._exchange(request, "tail_frames_added", self.timeout_s + 10)

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.write(json.dumps(dict(op="close")) + "\n")
                    process.stdin.flush()
                except OSError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self.log is not None:
            self.log.close()
            self.log = None
