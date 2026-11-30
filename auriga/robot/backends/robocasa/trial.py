"""The official sequential trial protocol of RoboCasa365 (``robocasa.trial_protocol='official_sequential'``): the
random state one trial hands to the next, the file that carries it, its checks, and the simulator stack it is valid on.

The official openpi RoboCasa loop seeds numpy once (``np.random.seed(seed)``), builds one environment with
``gym.make("robocasa/<task>", split=split, seed=seed)`` (the gym wrapper's constructor makes reset #0) and runs every
trial in it: trial k is ``env.reset()`` #k+1, stepped until the first success or the task's horizon. Here every trial is
its own worker process (one run). Trial k builds the kitchen exactly as that loop does and, for k > 0, restores the
random state trial k-1 left after its last ``env.step`` before making its single reset:

* ``env.rng``: robosuite's PCG64 Generator, from which every reset draws the layout, style, fixtures, objects, their
  placements, the robot's base pose and its joint noise; restored in place, so every component the reset builds reads
  the same Generator object;
* the numpy global RandomState: each reset also draws the colours of invisible collision geoms from it;
* Python's ``random``: no reset or step draws from it; carried for completeness.

The worker writes the snapshot (``SNAPSHOT_FILE`` in its run directory, ``<run>/private/robot``) at the native terminal,
right after the last ``env.step`` (``kind`` ``episode_end``); without a terminal it writes a best-effort one when it
closes, on SIGTERM or when its owner's pipe closes (``unended_close``, ``signal``, ``owner_lost``). The successor
verifies the file (sha256, schema, task, split, seed, ``trial_index == k - 1``, simulator stack) before it constructs
anything and copies it to ``SNAPSHOT_IN_FILE``; a missing or mismatching snapshot is a refusal, never a fresh seed.

The state is only the official loop's on the stack the official loop runs: RoboCasa 1.0.1 with its own environment
construction (``gym_wrapper.py`` and ``env_utils.py`` byte for byte), numpy and MuJoCo at its pins, its counter fixture
with the insertion-ordered geom list (``list(dict.fromkeys(valid_geoms))`` instead of ``list(set(valid_geoms))``, whose
order follows heap addresses), and ``PYTHONHASHSEED=0`` (string-hash ordered metadata lists). ``stack_identity``
records it, ``check_official_stack`` refuses another, and the successor requires equality. RoboCasa may be installed
under another distribution name (an editable checkout): its version is then the importable module's ``__version__``,
and the stack also records which distributions provide the module and a digest of every Python source file of the
package (``robocasa_identity``), which no check pins yet.

Module-level imports are the standard library only (the worker runs under the RoboCasa interpreter, Python 3.10).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

PROTOCOL = "official_sequential"
SCHEMA = "auriga-robocasa-trial-rng-v1"
# In the worker's run directory (<run>/private/robot): the snapshot this trial wrote, and the copy of its predecessor's.
SNAPSHOT_FILE = "trial_rng_snapshot.json"
SNAPSHOT_IN_FILE = "trial_rng_snapshot_in.json"
# The path a chained queue case inherits from its predecessor's run directory (RobotBackend.chain_artifacts).
CHAIN_ARTIFACT = "private/robot/" + SNAPSHOT_FILE
# When the snapshot was written: at the native terminal (after the last env.step), when the worker closed without a
# terminal, from its SIGTERM handler, or when its owner's input pipe closed.
KINDS = ("episode_end", "unended_close", "signal", "owner_lost")
# The RoboCasa release and its pins (its setup.py) the official loop runs on; refused otherwise (check_official_stack).
OFFICIAL_PINS = {"robocasa": "1.0.1", "numpy": "2.2.5", "mujoco": "3.3.1"}
# The RoboCasa 1.0.1 files that build the official environment (gym.make -> RoboCasaGymEnv -> create_env), by path
# relative to the installed package's parent and the sha256 of the official checkout's bytes (the official group's
# group.json records the same, sources.robocasa.files); refused otherwise. The counter fixture is not among them: the
# official stack modifies it (COUNTER_FIX).
OFFICIAL_SOURCES = {
    "robocasa/wrappers/gym_wrapper.py": "356d61ca9e4b777ca0515323d38167cb7560b837cb37ea460f16ba01b4cf2d49",
    "robocasa/utils/env_utils.py": "2543d593897008b104c0fa7bb83c987675b4e583ae519b324de98f99c71a5fcd",
}
COUNTER_FIX = b"list(dict.fromkeys(valid_geoms))"
COUNTER_UNORDERED = b"list(set(valid_geoms))"
# The worker environment of a sequential trial (RobotBackend.start sets it; the worker refuses another hash seed).
TRIAL_ENVIRONMENT = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
# The packages whose versions the stack identity records.
STACK_PACKAGES = ("numpy", "mujoco", "robosuite", "robocasa", "gymnasium")
# Worker-side code whose bytes the stack identity records: everything that runs between the reset and the last step.
WORKER_SOURCE_ROOTS = ("robot/backends/robocasa", "robot/backends/robodojo/worker_protocol.py")


def encode_states(env_rng_state, numpy_state, python_state):
    """JSON form of the three raw states: ``env_rng`` (PCG64 ``bit_generator.state``, its 128-bit integers as decimal
    strings), ``numpy_global`` (``np.random.get_state(legacy=False)``, MT19937 key as a list of ints) and
    ``python_random`` (``random.getstate()`` as lists)."""
    if not isinstance(env_rng_state, dict) or env_rng_state.get("bit_generator") != "PCG64":
        raise ValueError("robocasa_trial_rng_unsupported:env_rng must be a PCG64 bit generator")
    inner = env_rng_state["state"]
    if not isinstance(numpy_state, dict) or numpy_state.get("bit_generator") != "MT19937":
        raise ValueError("robocasa_trial_rng_unsupported:numpy_global must be the MT19937 legacy state")
    version, internal, gauss = python_state
    return {"env_rng": {"bit_generator": "PCG64", "state": {"state": str(int(inner["state"])), "inc": str(int(inner["inc"]))},
                        "has_uint32": int(env_rng_state["has_uint32"]), "uinteger": int(env_rng_state["uinteger"])},
            "numpy_global": {"bit_generator": "MT19937",
                             "state": {"key": [int(value) for value in numpy_state["state"]["key"]],
                                       "pos": int(numpy_state["state"]["pos"])},
                             "has_gauss": int(numpy_state["has_gauss"]), "gauss": float(numpy_state["gauss"])},
            "python_random": [int(version), [int(value) for value in internal], gauss]}


def decode_states(encoded):
    """The raw states of ``encode_states`` output: ``(env_rng_state, numpy_state, python_state)``."""
    try:
        env_rng, numpy_global, python_random = encoded["env_rng"], encoded["numpy_global"], encoded["python_random"]
        env_state = {"bit_generator": "PCG64", "state": {"state": int(env_rng["state"]["state"]),
                                                         "inc": int(env_rng["state"]["inc"])},
                     "has_uint32": int(env_rng["has_uint32"]), "uinteger": int(env_rng["uinteger"])}
        key = numpy_global["state"]["key"]
        if env_rng.get("bit_generator") != "PCG64" or numpy_global.get("bit_generator") != "MT19937" or len(key) != 624:
            raise ValueError
        numpy_state = {"bit_generator": "MT19937", "state": {"key": [int(value) for value in key],
                                                             "pos": int(numpy_global["state"]["pos"])},
                       "has_gauss": int(numpy_global["has_gauss"]), "gauss": float(numpy_global["gauss"])}
        version, internal, gauss = python_random
        python_state = (int(version), tuple(int(value) for value in internal),
                        None if gauss is None else float(gauss))
    except (KeyError, TypeError, ValueError):
        raise ValueError("robocasa_trial_snapshot_invalid:rng_states") from None
    return env_state, numpy_state, python_state


def capture_raw(env_rng):
    """The live random state of this process for the environment Generator ``env_rng``: the raw
    ``(env_rng_state, numpy_state, python_state)`` (copies; cheap enough to take after every env.step)."""
    import random
    import numpy as np
    return env_rng.bit_generator.state, np.random.get_state(legacy=False), random.getstate()


def capture_states(env_rng):
    """The live random state of this process for the environment Generator ``env_rng``, in ``encode_states`` form."""
    return encode_states(*capture_raw(env_rng))


def restore_states(env_rng, encoded):
    """Restore ``encoded`` (``encode_states`` form): ``env_rng``'s bit generator in place (the Generator object stays
    the one the environment and every component it builds hold), the numpy global state and Python's ``random``."""
    import random
    import numpy as np
    env_state, numpy_state, python_state = decode_states(encoded)
    if env_rng.bit_generator.state.get("bit_generator") != "PCG64":
        raise ValueError("robocasa_trial_rng_unsupported:env_rng must be a PCG64 bit generator")
    env_rng.bit_generator.state = env_state
    numpy_state = dict(numpy_state, state=dict(numpy_state["state"],
                                               key=np.asarray(numpy_state["state"]["key"], dtype=np.uint32)))
    np.random.set_state(numpy_state)
    random.setstate(python_state)


def _version(package):
    import importlib.metadata
    try:
        return importlib.metadata.version(package)
    except Exception:
        return None


def package_sha256(package="robocasa"):
    """sha256 over every ``.py`` file under the importable ``package``'s directory, located through its import spec
    without importing it: per file, in sorted order of its path relative to the package's parent (for example
    ``robocasa/models/fixtures/counter.py``), that path, a NUL byte, the file's bytes and a NUL byte. Symlinked
    directories are not followed. None when the package cannot be located or a file cannot be read."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(package)
        root = Path(next(iter(spec.submodule_search_locations)))
    except Exception:
        return None
    files = []
    try:
        for directory, subdirectories, names in os.walk(root):
            subdirectories.sort()
            files += [(path.relative_to(root.parent).as_posix(), path)
                      for path in (Path(directory, name) for name in names if name.endswith(".py"))]
        return _sha256_files(sorted(files))
    except OSError:
        return None


def robocasa_identity():
    """The importable RoboCasa package: ``robocasa``, its version (the ``robocasa`` distribution's; when no
    distribution of that name is installed, as when an editable checkout is installed under another name, the module's
    ``__version__``; else None) and ``robocasa_version_source`` (``distribution``, ``module`` or None);
    ``robocasa_distributions``, every installed distribution that provides the top-level ``robocasa`` package
    (``importlib.metadata.packages_distributions()``) with its version (``{}`` when none declares it); and
    ``robocasa_package_sha256`` (``package_sha256``). Observer only; no check pins the digest."""
    import importlib.metadata
    version, source = _version("robocasa"), "distribution"
    if version is None:
        try:
            import robocasa
            version = getattr(robocasa, "__version__", None)
        except Exception:
            version = None
        version, source = (version, "module") if isinstance(version, str) and version else (None, None)
    try:
        names = sorted(set(importlib.metadata.packages_distributions().get("robocasa") or ()))
    except Exception:
        names = []
    return {"robocasa": version, "robocasa_version_source": source,
            "robocasa_distributions": {name: _version(name) for name in names},
            "robocasa_package_sha256": package_sha256("robocasa")}


def _sha256_files(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path[0]).encode() + b"\0" + path[1].read_bytes() + b"\0")
    return digest.hexdigest()


def worker_source_sha256(package_root=None):
    """sha256 over the worker-side RoboCasa backend files and the worker protocol (relative path and bytes each)."""
    root = Path(package_root) if package_root is not None else Path(__file__).resolve().parents[3]
    files = []
    for entry in WORKER_SOURCE_ROOTS:
        path = root / entry
        members = [path] if path.is_file() else sorted(item for item in path.rglob("*")
                                                       if item.is_file() and item.suffix in (".py", ".json"))
        files += [(member.relative_to(root).as_posix(), member) for member in members]
    return _sha256_files(sorted(files))


def assets_identity(root):
    """A cheap identity of the RoboCasa asset tree at ``root``: its resolved path and the sha256 of its two top levels
    (entry names, kind and file sizes). Not a content hash: it tells a swapped or edited tree from the same one."""
    if not root:
        return {"assets_root": None, "assets_listing_sha256": None}
    base = Path(root).expanduser().resolve()
    digest = hashlib.sha256()
    try:
        for first in sorted(base.iterdir(), key=lambda item: item.name):
            digest.update(b"1:" + first.name.encode() + (b"/" if first.is_dir() else b"=%d" % first.stat().st_size))
            if first.is_dir():
                for second in sorted(first.iterdir(), key=lambda item: item.name):
                    digest.update(b"2:" + second.name.encode() +
                                  (b"/" if second.is_dir() else b"=%d" % second.stat().st_size))
    except OSError:
        return {"assets_root": str(base), "assets_listing_sha256": None}
    return {"assets_root": str(base), "assets_listing_sha256": digest.hexdigest()}


def counter_identity():
    """sha256 of the installed RoboCasa counter fixture source and whether it orders its geoms by insertion."""
    try:
        import robocasa.models.fixtures.counter as counter
        source = Path(counter.__file__).read_bytes()
    except Exception:
        return {"counter_py_sha256": None, "counter_geom_order": None}
    order = ("insertion" if COUNTER_FIX in source and COUNTER_UNORDERED not in source
             else "heap_address" if COUNTER_UNORDERED in source else "unknown")
    return {"counter_py_sha256": hashlib.sha256(source).hexdigest(), "counter_geom_order": order}


def sources_identity():
    """sha256 of the installed RoboCasa files that build the environment (OFFICIAL_SOURCES' paths): ``{path: sha256 or
    None}``. Located through the package's import spec, without importing it."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("robocasa")
        base = Path(next(iter(spec.submodule_search_locations))).parent
    except Exception:
        return {"robocasa_sources": {name: None for name in OFFICIAL_SOURCES}}
    sources = {}
    for name in OFFICIAL_SOURCES:
        try:
            sources[name] = hashlib.sha256((base / name).read_bytes()).hexdigest()
        except OSError:
            sources[name] = None
    return {"robocasa_sources": sources}


def default_assets_root():
    """The asset tree the worker's RoboCasa reads: ROBOCASA_ASSETS_PATH, else the package's own models/assets."""
    if os.environ.get("ROBOCASA_ASSETS_PATH"):
        return os.environ["ROBOCASA_ASSETS_PATH"]
    try:
        import robocasa
        return str(Path(robocasa.__file__).resolve().parent / "models" / "assets")
    except Exception:
        return None


def stack_identity(environ=None, assets_root=None):
    """What the snapshot's random state is valid on: the interpreter, the STACK_PACKAGES versions (RoboCasa's from
    ``robocasa_identity``, with its version source, its distributions and its package digest), the RoboCasa files that
    build the environment, the counter fixture, the hash seed and thread counts, the asset tree and the worker source.
    Observer only."""
    environ = os.environ if environ is None else environ
    identity = {"python": ".".join(str(part) for part in sys.version_info[:3])}
    identity.update({package: _version(package) for package in STACK_PACKAGES})
    identity.update(robocasa_identity())
    identity.update(sources_identity())
    identity.update(counter_identity())
    identity.update({name.lower(): environ.get(name) for name in TRIAL_ENVIRONMENT})
    identity.update(assets_identity(assets_root if assets_root is not None else default_assets_root()))
    identity["worker_source_sha256"] = worker_source_sha256()
    return identity


def check_official_stack(stack):
    """Refuse (ValueError ``robocasa_official_stack_mismatch:<field>:<found>``) a stack on which the restored state
    would not be the official loop's: a RoboCasa release other than 1.0.1 (the ``robocasa`` distribution's version, or
    the module's ``__version__`` when another distribution provides the package), numpy or MuJoCo off its pins, an
    environment construction file other than the official one (OFFICIAL_SOURCES), a counter fixture without the
    insertion-ordered geom list, or a hash seed other than 0. robosuite is recorded, not pinned (the installed fork adds
    a camera to the Omron base and reports robosuite's version), and so are RoboCasa's distributions and package digest
    (``robocasa_identity``): the official group may pin the digest once a run has measured it."""
    for package, pinned in OFFICIAL_PINS.items():
        if stack.get(package) != pinned:
            raise ValueError(f"robocasa_official_stack_mismatch:{package}:{stack.get(package)} (requires {pinned})")
    sources = stack.get("robocasa_sources") if isinstance(stack.get("robocasa_sources"), dict) else {}
    for name, pinned in OFFICIAL_SOURCES.items():
        if sources.get(name) != pinned:
            raise ValueError(f"robocasa_official_stack_mismatch:{name}:{sources.get(name)} (requires the RoboCasa 1.0.1 "
                             f"file, sha256 {pinned})")
    if stack.get("counter_geom_order") != "insertion":
        raise ValueError(f"robocasa_official_stack_mismatch:counter_geom_order:{stack.get('counter_geom_order')} "
                         "(requires robocasa/models/fixtures/counter.py with list(dict.fromkeys(valid_geoms)))")
    if stack.get("pythonhashseed") != "0":
        raise ValueError(f"robocasa_official_stack_mismatch:pythonhashseed:{stack.get('pythonhashseed')} (requires 0)")


def snapshot_bytes(snapshot):
    """The file bytes of a snapshot: canonical JSON (sorted keys, compact separators) and a newline."""
    return (json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_snapshot(directory, snapshot, name=SNAPSHOT_FILE):
    """Write ``snapshot`` atomically to ``<directory>/<name>``; returns the sha256 of the bytes written."""
    data = snapshot_bytes(snapshot)
    path = Path(directory) / name
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return hashlib.sha256(data).hexdigest()


def read_snapshot(path):
    """``(snapshot, sha256 of the file bytes)`` of a snapshot file, or ValueError with a refusal code."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("robocasa_trial_snapshot_missing: " + path.name)
    data = path.read_bytes()
    try:
        snapshot = json.loads(data)
    except ValueError:
        raise ValueError("robocasa_trial_snapshot_invalid:json") from None
    if not isinstance(snapshot, dict) or snapshot.get("schema") != SCHEMA or snapshot.get("protocol") != PROTOCOL:
        raise ValueError("robocasa_trial_snapshot_invalid:schema")
    return snapshot, hashlib.sha256(data).hexdigest()


def verify_predecessor(path, sha256, *, task, split, seed, trial_index, stack):
    """The predecessor snapshot of trial ``trial_index`` (> 0) of (task, split, seed), verified before anything is
    built: ``(snapshot, sha256)``. Refusal codes: ``robocasa_trial_snapshot_missing`` (no file or no digest),
    ``robocasa_trial_snapshot_digest_mismatch``, ``robocasa_trial_snapshot_invalid:<what>``,
    ``robocasa_trial_snapshot_mismatch:<field>`` (task, split, seed, trial_index) and
    ``robocasa_trial_snapshot_stack_mismatch:<field>``. A snapshot of another kind than ``episode_end`` is accepted
    (the caller records its kind): its predecessor ended without a native terminal."""
    if path is None or sha256 is None:
        raise ValueError(f"robocasa_trial_snapshot_missing: trial {trial_index} needs its predecessor's snapshot and "
                         "its sha256")
    snapshot, digest = read_snapshot(path)
    if digest != sha256:
        raise ValueError("robocasa_trial_snapshot_digest_mismatch")
    for field, expected in (("task", task), ("split", split), ("seed", int(seed)), ("trial_index", int(trial_index) - 1)):
        if snapshot.get(field) != expected:
            raise ValueError(f"robocasa_trial_snapshot_mismatch:{field}:{snapshot.get(field)!r} (requires {expected!r})")
    if snapshot.get("kind") not in KINDS:
        raise ValueError("robocasa_trial_snapshot_invalid:kind")
    decode_states(snapshot.get("states") or {})
    recorded = snapshot.get("stack")
    if not isinstance(recorded, dict):
        raise ValueError("robocasa_trial_snapshot_invalid:stack")
    for field in sorted(set(recorded) | set(stack)):
        if recorded.get(field) != stack.get(field):
            raise ValueError(f"robocasa_trial_snapshot_stack_mismatch:{field}:{recorded.get(field)!r} "
                             f"(this worker: {stack.get(field)!r})")
    return snapshot, digest


def official_reset_ordinal(trial_index):
    """The official loop's reset of trial ``trial_index``: reset #0 is the gym constructor's, trial k is reset k+1."""
    return int(trial_index) + 1
