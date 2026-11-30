"""Online replay packages: what a hosted episode received and answered, exported to a host-side write-only collector.

robocoliseum.ai never reports per-episode scores to the agent. With ``--replay-export <url>`` every finished hosted
episode yields one package, so the episode can be replayed on a local simulator (``replay_online.py`` on the
operator host) and scored there:

- the routing it got: request ``task_name``, the Auriga ``run.task`` preset it resolved to, embodiment and runtime;
- the episode identity the requests carry (``task_name``, ``episode_idx``, ``episode_start``, ``prompt``, robot and
  end-effector type). The requests carry no instance id and no scene or object pose (``episode_idx`` is the
  simulator's running episode counter, 0 for a one-case run), so the replayer selects the instance itself
  (``replay_online.py --instance auto``);
- per frame: the request's ``params`` without image payloads (joint, end-effector, chassis states, prompt, segments,
  timestamps; per camera only encoding, size and byte count, the calibration on the first frame), the exact reply
  bytes sent (msgpack, base64), its kind (episode answer, the relay's own hold or terminal reply, resend) and timing
  (``delay_s``: arrival here minus the simulator's stamp; ``answer_s``; ``frame_bytes``; package ``frame_delay``).
  ``--replay-thumbnails first|all`` adds small JPEG thumbnails of the colour cameras (off by default);
- the outcome the agent knows: final state, close or next-episode reason, process exit, launch error, the
  episode's model-call counters and the last lines of its process log.

Information boundary (``--host-file-guard``): the package is built in the agent's memory (a non-dumpable process)
and never written inside the container. It leaves after the episode process has stopped and before the next one
starts, over HTTP on a unix socket that the operator mounts into the container (``-v <host dir>:/replay``). The
collector (:func:`serve`, a host process) accepts ``POST /v1/episodes`` and nothing else: no request reads a
stored package, and packages are stored in a host directory that is not mounted into the container. The agent
seals the socket directory (mode 0) like its key and state files, and opens it only for the connect of an export,
under a lock taken also by every episode launch and only while no episode process of this agent is alive; so an
actor can neither read the packages nor reach the collector. A loopback ``http://127.0.0.1:<port>`` collector is
accepted too (tests, the local recorder); there the write-only API is the only boundary, since the container shares
the host network.

An export never affects the live episode or the next one: the package is built in memory before the finished
episode's files are sealed; after the seal the retire/finalize thread only connects (``CONNECT_TIMEOUT_S`` at most,
before the next episode can start), and the upload then runs in its own thread, bounded as a whole by
``--replay-timeout-s`` (a watchdog shuts the socket at that deadline, whatever each socket operation does). It never
raises, and its outcome (status, bytes, seconds; no data) goes into the session record.
"""
from __future__ import annotations

import base64
import contextlib
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import socket
import socketserver
import stat
import subprocess
import threading
import time
from urllib.parse import urlsplit

LOG = logging.getLogger("auriga.robocoliseum_hosted.replay")
KIND = "auriga_hosted_replay"
VERSION = 1
THUMBNAILS = ("off", "first", "all")
ENDPOINT = "/v1/episodes"
MAX_BODY = 256 << 20         # compressed bytes the collector accepts per package
MAX_DOCUMENT = 1 << 30       # decompressed bytes
IMAGE_PAYLOADS = ("images", "history")
CONNECT_TIMEOUT_S = 5.       # s: one connect to the collector (the part of an export the next launch waits for)
THUMBNAIL_QUEUE = 4          # frames whose thumbnails may wait for the recorder's thumbnail thread
STATE_KEYS = ("arm_joint_states", "gripper_states", "waist_joint_states", "head_joint_states", "chassis_states")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")
_SECRET_LINE = re.compile(r"(?i)(authorization|bearer\s|api[_-]?key|token|secret|passw)")


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# --- what a frame records -------------------------------------------------------------------------------------------

def _jsonable(value, depth=0):
    """JSON-safe copy: bytes become their length, non-finite floats strings; nesting is bounded."""
    if depth > 12:
        return "<nested>"
    if isinstance(value, dict):
        return {str(key): _jsonable(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, depth + 1) for item in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": len(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _thumbnail(record, max_px=160):
    """A base64 JPEG thumbnail of one colour camera record, or None (depth, raw or undecodable images)."""
    data = record.get("image_data") if isinstance(record, dict) else None
    if not isinstance(data, (bytes, bytearray)) or str(record.get("encoding", "")).upper() not in ("JPEG", "JPG", "PNG"):
        return None
    try:
        from PIL import Image
        image = Image.open(io.BytesIO(bytes(data))).convert("RGB")
        image.thumbnail((max_px, max_px))
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=70)
        return base64.b64encode(out.getvalue()).decode()
    except Exception:  # noqa: BLE001  (a thumbnail is optional)
        return None


def observation(params, *, first=False, thumbnails=False):
    """The recorded part of a request's ``params``: everything but the image payloads.

    Per camera only its encoding, size and byte count stay (and, on the first frame, its calibration);
    ``history`` keeps its interval and image count. ``thumbnails`` adds ``thumbnail`` (base64 JPEG) per colour
    camera."""
    if not isinstance(params, dict):
        return None
    out = {key: _jsonable(value) for key, value in params.items() if key not in IMAGE_PAYLOADS}
    images = params.get("images")
    if isinstance(images, dict):
        meta = {}
        for name, record in images.items():
            if not isinstance(record, dict):
                continue
            data = record.get("image_data")
            item = {key: _jsonable(record.get(key)) for key in ("encoding", "width", "height", "snapshot_id")
                    if key in record}
            item["bytes"] = len(data) if isinstance(data, (bytes, bytearray)) else None
            if first and "calibration" in record:
                item["calibration"] = _jsonable(record["calibration"])
            if thumbnails:
                thumb = _thumbnail(record)
                if thumb is not None:
                    item["thumbnail"] = thumb
            meta[str(name)] = item
        out["images"] = meta
    history = params.get("history")
    if isinstance(history, dict):
        out["history"] = {"interval": _jsonable(history.get("interval")),
                          "images": len(history.get("images") or ()) if isinstance(history.get("images"), list) else None}
    return out


class EpisodeRecorder:
    """The frames of one hosted episode, in the agent's memory only. Thread-safe; bounded by ``max_bytes``.

    Thumbnails (``first``: frame 0 only; ``all``: every frame) are made by the recorder's own thread, never on the
    frame thread before the reply goes out; at most ``THUMBNAIL_QUEUE`` frames wait for it, a frame beyond that keeps
    no thumbnail (counted in ``thumbnails_skipped``). :meth:`snapshot` waits for the queued ones."""

    def __init__(self, *, thumbnails="off", max_bytes=96 << 20):
        if thumbnails not in THUMBNAILS:
            raise ValueError("replay_thumbnails_unknown:" + str(thumbnails))
        self.thumbnails, self.max_bytes = thumbnails, max_bytes
        self.frames = []
        self.bytes = 0
        self.dropped = 0
        self.thumbnails_skipped = 0
        self.lock = threading.Lock()
        self.started_wall = None
        self.exported = False
        self._queue = None
        self._worker = None

    def add(self, params, reply, *, kind, received_wall, answer_s, frame_bytes, resend=False, delay_s=None,
            stamp_status=None):
        """``delay_s``: s between the simulator's stamp (params.timestamps.states) and this frame's arrival
        (session.frame_clock; None when the stamp was missing or ignored, then ``stamp_status`` says why)."""
        with self.lock:
            index = len(self.frames) + self.dropped
            if self.bytes >= self.max_bytes:
                self.dropped += 1
                return
            if self.started_wall is None:
                self.started_wall = received_wall
            thumbs = self.thumbnails == "all" or (self.thumbnails == "first" and index == 0)
            entry = {"index": index, "t": round(received_wall - self.started_wall, 3),
                     "answer_s": round(answer_s, 3), "frame_bytes": int(frame_bytes), "kind": kind,
                     "delay_s": None if delay_s is None else round(float(delay_s), 3),
                     "observation": observation(params, first=index == 0),
                     "reply": base64.b64encode(reply).decode() if isinstance(reply, (bytes, bytearray)) else None}
            if resend:
                entry["resend"] = True
            if stamp_status not in (None, "ok"):
                entry["stamp"] = stamp_status
            self.bytes += len(entry["reply"] or "") + len(json.dumps(entry["observation"], default=str))
            self.frames.append(entry)
            if thumbs and not resend and isinstance(params, dict) and isinstance(params.get("images"), dict):
                self._enqueue(entry, params["images"])

    def _enqueue(self, entry, images):
        """(lock held) Hand one frame's colour images to the thumbnail thread, or skip them when it is behind."""
        import queue
        if self._queue is None:
            self._queue = queue.Queue(maxsize=THUMBNAIL_QUEUE)
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._thumbnail_loop, args=(self._queue,), daemon=True,
                                            name="replay-thumbnails")
            self._worker.start()
        try:
            self._queue.put_nowait((entry, images))
        except queue.Full:
            self.thumbnails_skipped += 1

    def _thumbnail_loop(self, work):
        while True:
            item = work.get()
            try:
                if item is None:
                    return
                entry, images = item
                made = {}
                for name, record in images.items():
                    thumb = _thumbnail(record)
                    if thumb is not None:
                        made[str(name)] = thumb
                with self.lock:
                    meta = (entry.get("observation") or {}).get("images") or {}
                    for name, thumb in made.items():
                        if isinstance(meta.get(name), dict):
                            meta[name]["thumbnail"] = thumb
                            self.bytes += len(thumb)
            except Exception:  # noqa: BLE001  (a thumbnail is optional)
                LOG.debug("thumbnail failed", exc_info=True)
            finally:
                work.task_done()

    def __len__(self):
        return len(self.frames)

    def snapshot(self):
        """(frames, dropped) once the queued thumbnails are made; the thumbnail thread ends here."""
        with self.lock:
            work, worker, self._worker = self._queue, self._worker, None
        if work is not None and worker is not None and worker.is_alive():
            work.join()
            work.put(None)
        with self.lock:
            return list(self.frames), self.dropped


def identity(frames):
    """What the requests say about the episode (first frame): no instance id is carried (module docstring)."""
    first = next((frame["observation"] for frame in frames if isinstance(frame.get("observation"), dict)), {}) or {}
    keys = ("task_name", "episode_idx", "episode_start", "prompt", "robot_type", "ee_type")
    found = {key: first.get(key) for key in keys if key in first}
    found["episode_done_seen"] = any(isinstance(frame.get("observation"), dict)
                                     and frame["observation"].get("episode_done") is True for frame in frames)
    found["instance_id"] = None
    found["instance_basis"] = "not_in_requests"
    return found


def kinds(frames):
    counts = {}
    for frame in frames:
        kind = str(frame.get("kind")).split(":", 1)[0]
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def frame_delay(frames):
    """Frame delays by the simulator's stamp (s) and sizes (bytes) of a package's frames: max, p95, largest frame."""
    delays = sorted(frame["delay_s"] for frame in frames if isinstance(frame.get("delay_s"), (int, float)))
    p95 = delays[min(len(delays) - 1, math.ceil(.95 * len(delays)) - 1)] if delays else None
    return {"stamped": len(delays), "max_delay_s": delays[-1] if delays else None, "p95_delay_s": p95,
            "max_frame_bytes": max((int(frame.get("frame_bytes") or 0) for frame in frames), default=0)}


def build_package(recorder, *, meta, outcome):
    frames, dropped = recorder.snapshot()
    return {"kind": KIND, "version": VERSION, "created_at": utc_now(), **meta, "identity": identity(frames),
            "outcome": outcome, "frame_count": len(frames), "frames_dropped": dropped, "reply_kinds": kinds(frames),
            "frame_delay": frame_delay(frames), "started_wall": recorder.started_wall,
            "thumbnails": recorder.thumbnails, "thumbnails_skipped": recorder.thumbnails_skipped, "frames": frames}


def log_tail(path, lines=40, limit=6000):
    """The last lines of an episode log, without lines that look like credentials."""
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 64 * 1024))
            text = stream.read().decode(errors="replace")
    except OSError:
        return None
    kept = [line[:400] for line in text.splitlines()[-lines:] if not _SECRET_LINE.search(line)]
    return "\n".join(kept)[-limit:]


# --- export (agent side) --------------------------------------------------------------------------------------------

def parse_target(url):
    """('unix', path) or ('http', (host, port, path)); only unix sockets and loopback HTTP collectors."""
    if not isinstance(url, str) or not url:
        raise ValueError("replay_export_url_missing")
    if url.startswith("unix:"):
        path = url[len("unix:"):]
        while path.startswith("//"):
            path = path[1:]
        if not path.startswith("/"):
            raise ValueError("replay_export_unix_socket_path_must_be_absolute")
        return "unix", path
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "::1", "localhost") or not parts.port:
        raise ValueError("replay_export_url_must_be_unix_or_loopback_http")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("replay_export_url_must_not_carry_credentials")
    return "http", (parts.hostname, parts.port, parts.path.rstrip("/"))


def socket_directory(url):
    """The directory of a unix-socket target that ``--host-file-guard`` seals; refuses one that holds anything but
    sockets (it must be a dedicated mount)."""
    kind, path = parse_target(url)
    if kind != "unix":
        return None
    directory = Path(path).parent
    if str(directory) in ("/", "") or not directory.is_dir() or directory.is_symlink():
        raise ValueError("replay_export_socket_directory_invalid:" + str(directory))
    try:
        entries = list(directory.iterdir())
    except PermissionError:
        # Left at mode 0 by an agent that was killed (SIGKILL: agent.SealedFiles.restore never ran). Only that exact
        # state is reopened (this uid's own directory, mode 0); the agent seals it again before any episode starts.
        info = directory.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0:
            raise ValueError("replay_export_socket_directory_unreadable:" + str(directory)) from None
        LOG.warning("replay socket directory %s was left sealed (mode 0) by an earlier agent; reopening it", directory)
        os.chmod(directory, 0o700)
        entries = list(directory.iterdir())
    for entry in entries:
        if not stat.S_ISSOCK(entry.lstat().st_mode):
            raise ValueError("replay_export_socket_directory_must_hold_only_sockets:" + entry.name)
    return directory


class _UnixConnection:
    """http.client.HTTPConnection on an AF_UNIX socket (connected by the caller)."""

    def __init__(self, sock, timeout):
        import http.client

        class Connection(http.client.HTTPConnection):
            def connect(self):
                self.sock = sock

        self.connection = Connection("localhost", timeout=timeout)

    def __getattr__(self, name):
        return getattr(self.connection, name)


class Exporter:
    """POSTs packages to a collector; never raises and returns a record without data.

    An export is two steps: :meth:`connect` (bounded by ``connect_timeout_s``; for a unix socket under ``lock``, the
    sealed ``seal_dir`` opened (0700) only for the connect and only when ``alive()`` reports no episode process of
    this agent), then :meth:`post` on that connection (compression and upload), bounded as a whole by ``timeout_s``.
    :meth:`send` runs both in the caller's thread."""

    def __init__(self, url, *, timeout_s=20., seal_dir=None, lock=None, alive=None, connect_timeout_s=CONNECT_TIMEOUT_S):
        self.kind, self.target = parse_target(url)
        self.timeout_s = float(timeout_s)
        self.connect_timeout_s = min(float(connect_timeout_s), self.timeout_s)
        self.seal_dir = Path(seal_dir) if seal_dir else None
        self.lock = lock if lock is not None else threading.Lock()
        self.alive = alive

    def _connect_unix(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout_s)
        try:
            if self.seal_dir is None:
                sock.connect(self.target)
                return sock
            os.chmod(self.seal_dir, 0o700)
            try:
                sock.connect(self.target)
            finally:
                os.chmod(self.seal_dir, 0)
            return sock
        except BaseException:
            sock.close()
            raise

    def connect(self):
        """(handle, record): a connected handle for :meth:`post`, or None with the record of why not."""
        started = time.monotonic()
        record = {"status": "failed", "seconds": None}
        try:
            if self.kind == "unix":
                with self.lock:
                    if self.seal_dir is not None and self.alive is not None and self.alive():
                        record.update(status="skipped", error="episode_process_alive")
                        return None, record
                    sock = self._connect_unix()
                connection, path = _UnixConnection(sock, self.timeout_s), ENDPOINT
            else:
                import http.client
                host, port, prefix = self.target
                connection = http.client.HTTPConnection(host, port, timeout=self.connect_timeout_s)
                connection.connect()
                sock, path = connection.sock, prefix + ENDPOINT
            sock.settimeout(self.timeout_s)
        except Exception as error:  # noqa: BLE001  (an export never affects the episode)
            record["error"] = type(error).__name__
            record["seconds"] = round(time.monotonic() - started, 3)
            return None, record
        record["connect_s"] = round(time.monotonic() - started, 3)
        return {"connection": connection, "path": path, "sock": sock, "started": started}, record

    def post(self, handle, document, record=None):
        """Compress and upload ``document`` on ``handle``; the whole call ends by ``timeout_s`` after the connect."""
        record = dict(record or {"status": "failed"})
        record["status"] = "failed"
        started = handle["started"]

        def abort():
            record["deadline"] = True
            with contextlib.suppress(OSError):
                handle["sock"].shutdown(socket.SHUT_RDWR)

        watchdog = threading.Timer(max(0., started + self.timeout_s - time.monotonic()), abort)
        watchdog.daemon = True
        watchdog.start()
        connection = handle["connection"]
        try:
            body = gzip.compress(json.dumps(document, separators=(",", ":"), default=str).encode(), 6)
            record["bytes"] = len(body)
            if record.get("deadline"):
                raise TimeoutError("replay_export_deadline")
            headers = {"Content-Type": "application/json", "Content-Encoding": "gzip",
                       "Content-Length": str(len(body))}
            connection.request("POST", handle["path"], body=body, headers=headers)
            response = connection.getresponse()
            answer = response.read(4096)
            record["http_status"] = response.status
            if response.status == 201:
                record["status"] = "stored"
                try:
                    record["stored"] = json.loads(answer).get("stored")
                except (ValueError, AttributeError):
                    pass
            else:
                record["error"] = "http_status"
        except Exception as error:  # noqa: BLE001  (an export never affects the episode)
            record["error"] = "deadline" if record.get("deadline") else type(error).__name__
        finally:
            watchdog.cancel()
            with contextlib.suppress(Exception):
                connection.close()
            with contextlib.suppress(OSError):
                handle["sock"].close()
            record["seconds"] = round(time.monotonic() - started, 3)
        return record

    def send(self, document):
        handle, record = self.connect()
        if handle is None:
            return record
        return self.post(handle, document, record)


# --- collector (host side) ------------------------------------------------------------------------------------------

def _gunzip(body, limit=MAX_DOCUMENT):
    import zlib
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    data = inflater.decompress(body, limit + 1)
    if len(data) > limit or inflater.unconsumed_tail:
        raise ValueError("replay_package_too_large")
    return data


def compress(data):
    """(bytes, suffix): zstd (the ``zstandard`` module or the ``zstd`` tool), else gzip."""
    try:
        import zstandard
        return zstandard.ZstdCompressor(level=10).compress(data), ".json.zst"
    except ImportError:
        pass
    tool = shutil.which("zstd")
    if tool:
        done = subprocess.run([tool, "-q", "-10", "-c"], input=data, capture_output=True, timeout=300)
        if done.returncode == 0:
            return done.stdout, ".json.zst"
    return gzip.compress(data, 6), ".json.gz"


def decompress(path):
    path = Path(path)
    data = path.read_bytes()
    if path.name.endswith(".zst"):
        try:
            import zstandard
            return zstandard.ZstdDecompressor().decompressobj().decompress(data)
        except ImportError:
            tool = shutil.which("zstd")
            if not tool:
                raise ValueError("zstd_unavailable") from None
            return subprocess.run([tool, "-q", "-d", "-c"], input=data, capture_output=True, check=True,
                                  timeout=300).stdout
    if path.name.endswith(".gz"):
        return gzip.decompress(data)
    return data


def load_package(path):
    document = json.loads(decompress(path))
    if not isinstance(document, dict) or document.get("kind") != KIND:
        raise ValueError("not_a_replay_package:" + str(path))
    return document


def package_name(document, source):
    meta = lambda key: _SAFE.sub("_", str(document.get(key, "")))[:48]  # noqa: E731
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return (f"{stamp}-{_SAFE.sub('_', source)[:32]}-s{int(document.get('session_sequence') or 0):04d}"
            f"-e{int(document.get('episode_number') or 0):03d}-{meta('session_id')[:24]}")


class Collector:
    """Stores posted packages under ``out_dir`` (mode 0700 directory, 0600 files); nothing is ever read back."""

    def __init__(self, out_dir):
        self.out = Path(out_dir).expanduser()
        self.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.out, 0o700)
        self.lock = threading.Lock()
        self.stored = 0

    def store(self, body, encoding, source):
        data = _gunzip(body) if encoding == "gzip" else body
        if len(data) > MAX_DOCUMENT:
            raise ValueError("replay_package_too_large")
        document = json.loads(data)
        if not isinstance(document, dict) or document.get("kind") != KIND or document.get("version") != VERSION:
            raise ValueError("not_a_replay_package")
        payload, suffix = compress(data)
        with self.lock:
            base = package_name(document, source)
            for attempt in range(100):
                name = base + (f"-{attempt}" if attempt else "") + suffix
                target = self.out / name
                try:
                    descriptor = os.open(target.with_name("." + name + ".tmp"), os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                         0o600)
                except FileExistsError:
                    continue
                if target.exists():
                    os.close(descriptor)
                    os.unlink(target.with_name("." + name + ".tmp"))
                    continue
                break
            else:
                raise ValueError("replay_package_name_exhausted")
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
            os.replace(target.with_name("." + name + ".tmp"), target)
            self.stored += 1
            with open(self.out / "index.jsonl", "a") as index:
                index.write(json.dumps({"stored": name, "source": source, "at": utc_now(), "bytes": len(payload),
                                        "task": (document.get("routing") or {}).get("task"),
                                        "frames": document.get("frame_count")}) + "\n")
        LOG.info("stored %s (%d bytes, %s frames)", name, len(payload), document.get("frame_count"))
        return name


def _handler(collector, source):
    class Handler(BaseHTTPRequestHandler):
        server_version = "auriga-replay-collector"
        protocol_version = "HTTP/1.1"

        def _answer(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != ENDPOINT:
                return self._answer(404, {"error": "not_found"})
            try:
                length = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                return self._answer(413, {"error": "length"})
            body = self.rfile.read(length)
            try:
                name = collector.store(body, (self.headers.get("Content-Encoding") or "").lower(), source)
            except Exception as error:  # noqa: BLE001
                LOG.warning("refused a package from %s: %s", source, type(error).__name__)
                return self._answer(400, {"error": type(error).__name__})
            return self._answer(201, {"stored": name})

        def _refuse(self):
            self._answer(405, {"error": "write_only"})

        do_GET = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse  # noqa: N815

        def address_string(self):
            return source

        def log_message(self, format, *args):  # noqa: A002
            LOG.debug("%s %s", source, format % args)

    return Handler


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def get_request(self):
        request, _ = super().get_request()
        return request, ("unix", 0)


def unix_server(collector, path, source):
    """A collector listener on ``path`` (an existing socket file there is replaced; mode 0600)."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise ValueError("replay_socket_path_is_not_a_socket:" + str(path))
        path.unlink()
    old = os.umask(0o177)
    try:
        server = _UnixServer(str(path), _handler(collector, source))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    return server


def tcp_server(collector, host, port, source):
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("replay_collector_listens_on_loopback_only")
    server = ThreadingHTTPServer((host, port), _handler(collector, source))
    server.daemon_threads = True
    return server


def serve(out_dir, *, sockets=(), listen=None, ready=None, stop=None):
    """Run the collector until ``stop`` (a threading.Event) is set or the process is interrupted.

    ``sockets``: (path, source) pairs, one unix socket per agent (``source`` names the agent in stored names);
    ``listen``: optional ("127.0.0.1", port) loopback listener."""
    collector = Collector(out_dir)
    servers = [unix_server(collector, path, source) for path, source in sockets]
    if listen:
        servers.append(tcp_server(collector, listen[0], int(listen[1]), "tcp"))
    if not servers:
        raise ValueError("replay_collector_needs_a_socket_or_listen")
    threads = [threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .2}, daemon=True)
               for server in servers]
    for thread in threads:
        thread.start()
    if ready is not None:
        ready.set()
    try:
        while not (stop.wait(1.) if stop is not None else time.sleep(1.)):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for path, _ in sockets:
            with contextlib.suppress(OSError):
                if stat.S_ISSOCK(os.lstat(path).st_mode):
                    os.unlink(path)
    return collector


# --- replay (operator host) -----------------------------------------------------------------------------------------

def recorded_frames(document):
    """The frames the simulator saw once each (resends of a lost answer are left out)."""
    return [frame for frame in document.get("frames") or () if not frame.get("resend")]


def recorded_replies(document):
    return [base64.b64decode(frame["reply"]) if frame.get("reply") else None for frame in recorded_frames(document)]


def _numbers(value):
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)] if math.isfinite(value) else [math.nan]
    if isinstance(value, dict):
        return [number for key in sorted(value) for number in _numbers(value[key])]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    return []


def state_vectors(obs):
    """{state key: flat float list} of a recorded observation (joint and chassis states; ``end_pose`` separately)."""
    states = (obs or {}).get("states") if isinstance(obs, dict) else None
    states = states if isinstance(states, dict) else {}
    vectors = {key: _numbers(states[key]) for key in STATE_KEYS if key in states}
    if "end_pose" in states:
        vectors["end_pose"] = _numbers(states["end_pose"])
    return vectors


def frame_difference(recorded, local):
    """{key: max abs difference} of two observations (inf: a key or a length differs)."""
    a, b = state_vectors(recorded), state_vectors(local)
    out = {}
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        if x is None or y is None or len(x) != len(y):
            out[key] = math.inf
        elif x:
            out[key] = max(abs(p - q) for p, q in zip(x, y))
        else:
            out[key] = 0.
    return out


def divergence(recorded, local, tolerance=1e-3):
    """Per-frame comparison of recorded and local observations (in order).

    ``max_joint_diff`` is over the joint and chassis keys; ``end_pose`` is reported apart (quaternion signs, two
    frames). ``first_exceeding`` is the first frame whose joint difference exceeds ``tolerance``."""
    compared = min(len(recorded), len(local))
    joint_max, per_key, first, series = 0., {}, None, []
    for index in range(compared):
        diff = frame_difference(recorded[index], local[index])
        joint = max([value for key, value in diff.items() if key != "end_pose"] or [0.])
        series.append(joint)
        joint_max = max(joint_max, joint)
        for key, value in diff.items():
            per_key[key] = max(per_key.get(key, 0.), value)
        if first is None and joint > tolerance:
            worst = max((key for key in diff if key != "end_pose"), key=lambda key: diff[key])
            first = {"frame": index, "key": worst, "diff": diff[worst]}
    clean = lambda value: None if value is None else (str(value) if not math.isfinite(value) else round(value, 6))  # noqa: E731
    prompt = lambda obs: obs.get("prompt") if isinstance(obs, dict) else None  # noqa: E731
    return {"frames_recorded": len(recorded), "frames_local": len(local), "compared": compared,
            "tolerance": tolerance, "max_joint_diff": clean(joint_max if compared else None),
            "mean_joint_diff": clean(sum(series) / len(series) if series else None),
            "initial_joint_diff": clean(series[0] if series else None),
            "per_key_max": {key: clean(value) for key, value in per_key.items()},
            "first_exceeding": None if first is None else {**first, "diff": clean(first["diff"])},
            "prompt_match": (prompt(recorded[0]) == prompt(local[0])) if compared else None}


def image_distance(recorded_obs, local_params, camera="head"):
    """Mean absolute pixel difference (0..255) of a recorded thumbnail and the same camera of a local request."""
    try:
        from PIL import Image, ImageChops, ImageStat
        thumb = ((recorded_obs or {}).get("images") or {}).get(camera, {}).get("thumbnail")
        record = ((local_params or {}).get("images") or {}).get(camera)
        if not thumb or not isinstance(record, dict):
            return None
        a = Image.open(io.BytesIO(base64.b64decode(thumb))).convert("L")
        b = Image.open(io.BytesIO(bytes(record["image_data"]))).convert("RGB")
        b.thumbnail((160, 160))
        b = Image.open(io.BytesIO(_reencode(b))).convert("L").resize(a.size)
        return round(sum(ImageStat.Stat(ImageChops.difference(a, b)).mean), 3)
    except Exception:  # noqa: BLE001
        return None


def _reencode(image):
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=70)
    return out.getvalue()


class ReplayServer:
    """A CoRobot server that answers the n-th request with the n-th recorded reply (frame index order).

    Requests past the recording get a hold of their own measured joints (``beyond_recording``), so the local
    episode ends by its own limits. ``stop_after`` ends the episode early with the runtime's terminal reply
    (instance probes). Every local request's observation is kept for :func:`divergence`; with ``keep_first_params``
    the first request's full params (images included) too."""

    def __init__(self, document, *, host="127.0.0.1", port=0, stop_after=None, keep_first_params=False):
        self.document = document
        self.replies = recorded_replies(document)
        self.host, self.port = host, port
        self.stop_after = stop_after
        self.keep_first_params = keep_first_params
        self.local, self.first_params = [], None
        self.beyond_recording = 0
        self.connections = 0
        self.errors = []
        self.lock = threading.Lock()
        self._server = None
        self._thread = None

    def _fallback(self, params):
        from . import replies
        routing = self.document.get("routing") or {}
        runtime = routing.get("runtime") or "isaac"
        hold = replies.hold({"params": params})
        if self.stop_after is not None or hold is None:
            return replies.pack(replies.terminal({"params": params}, runtime, "replay_probe_end"))
        return replies.pack(hold)

    def answer(self, payload):
        import msgpack
        if not payload:
            return b""
        request = msgpack.unpackb(payload, raw=False)
        params = request.get("params") if isinstance(request, dict) else {}
        with self.lock:
            index = len(self.local)
            self.local.append(observation(params, first=index == 0))
            if index == 0 and self.keep_first_params:
                self.first_params = params
            if self.stop_after is not None and index >= self.stop_after:
                return self._fallback(params)
            if index < len(self.replies) and self.replies[index] is not None:
                return self.replies[index]
            self.beyond_recording += 1
        return self._fallback(params)

    def _handle(self, ws):
        with self.lock:
            self.connections += 1
        try:
            for message in ws:
                if isinstance(message, str):
                    continue  # keepalive text frames are an agent-side protocol, never sent by the simulator
                ws.send(self.answer(message))
        except Exception as error:  # noqa: BLE001
            self.errors.append(type(error).__name__ + ": " + str(error)[:200])

    def start(self):
        from websockets.sync.server import serve as ws_serve
        self._server = ws_serve(self._handle, self.host, self.port, max_size=None, compression=None,
                                ping_interval=None)
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="replay-corobot")
        self._thread.start()
        return self.port

    def close(self):
        if self._server is not None:
            self._server.shutdown()
            self._thread.join(10)

    def report(self, tolerance=1e-3):
        return {**divergence([frame.get("observation") for frame in recorded_frames(self.document)], self.local,
                             tolerance),
                "beyond_recording": self.beyond_recording, "connections": self.connections,
                "server_errors": self.errors[:10]}


def main(argv=None):
    """``collect``: the host-side collector (``python -m auriga.apps.robocoliseum_hosted.replay collect``)."""
    import argparse
    parser = argparse.ArgumentParser(description="Hosted replay packages: the write-only collector")
    sub = parser.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--out", required=True, help="package directory (host only; never mounted in a container)")
    collect.add_argument("--socket", action="append", default=[],
                         help="SOURCE=PATH: a unix socket for one agent (repeatable), e.g. agent-0=/x/replay/collector.sock")
    collect.add_argument("--listen", help="optional loopback listener HOST:PORT")
    show = sub.add_parser("show")
    show.add_argument("package")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.action == "show":
        document = load_package(args.package)
        print(json.dumps({key: value for key, value in document.items() if key != "frames"}, indent=1))
        return 0
    sockets = []
    for item in args.socket:
        source, _, path = item.partition("=")
        if not path:
            parser.error("--socket takes SOURCE=PATH")
        sockets.append((path, source))
    listen = None
    if args.listen:
        host, _, port = args.listen.rpartition(":")
        listen = (host, int(port))
    import signal
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    serve(args.out, sockets=sockets, listen=listen, stop=stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
