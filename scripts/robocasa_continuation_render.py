"""RoboCasa parity: the continuation turns a scripted RoboCasa episode receives, rendered by any source tree.

The startup payload is compared by ``scripts/robocasa_identity_render.py``; this script covers the turns sent after
an actor turn completes before the native terminal. It runs the tree's own benchmark continuation loop
(``wait_benchmark``) over the tree's own Store with a scripted actor: in each completed turn the actor previews a
stage program (``robot_action`` mode=preview, recorded as ``action.stage_preview`` like the RoboCasa tool does), and
the loop sends the continuation turn (generic text plus the bounded-continuation recovery context and advice). No
simulator, model, GPU or network is involved. The script never inserts its own checkout, so it renders any
revision on ``PYTHONPATH``:

* the port (``auriga.apps`` layout): the continuation policy the Workbench derives from a config file
  (``--config``, default ``configs/robocasa-v1-parity.json``); a config with ``robocasa.horizon=official`` renders a
  worker that declares a native-step limit (``horizon_capabilities``, ``HORIZON_BUDGET``);
* a v1 checkout (Auriga-Robocasa e3313d6, flat ``auriga`` layout), which always sends its own continuation. Run it
  on a private copy (``git archive``) with ``PYTHONDONTWRITEBYTECODE=1``.

    PYTHONPATH=<v1-copy> python <port>/scripts/robocasa_continuation_render.py --out v1.json
    PYTHONPATH=<port> python scripts/robocasa_continuation_render.py --out port.json

``tests/fixtures/robocasa_v1_continuation.json`` is the v1 render; the tests render the port's parity condition
against it byte for byte.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = dict(run_id="continuation-render", episode_id="episode", env_instance_id="env", env_generation=1)
OBSERVATION = dict(observation_id="obs-render", episode_id="episode", sim_step=40, step_domain="native",
                   robot_state_ref="artifact:robot-state-40")
# Declared by the RoboCasa worker: no native-step limit; the Harness then reports every budget value as unknown.
CAPABILITIES = dict(action_budget=dict(native_step_limit=None, source="robocasa_ignore_done"), environment="robocasa")
BUDGET = dict(native_steps_limit=None, native_steps_remaining=None, native_steps_used=None,
              per_request_native_limit=None, source="native_execution_accounting", unknown_values_are_null=True)
# robocasa.horizon=official (port only): the worker declares the task's horizon (750 control steps, OpenDrawer's), which
# is all the continuation reads of its capabilities, and the Harness reports the steps left after the scripted episode's
# 3 native steps.
HORIZON_LIMIT = 750
HORIZON_BUDGET = dict(BUDGET, native_steps_limit=HORIZON_LIMIT, native_steps_remaining=HORIZON_LIMIT - 3,
                      native_steps_used=3)


def horizon_capabilities():
    """The capabilities of a port worker under robocasa.horizon=official, as the continuation reads them: the declared
    native step limit (HORIZON_LIMIT steps)."""
    return dict(action_budget=dict(native_step_limit=HORIZON_LIMIT), environment="robocasa")
GRASP = [{"kind": "grasp", "position_m": [1.0, 0.0, 0.9]}]
MOVED = [{"kind": "grasp", "position_m": [0.9, 0.0, 0.9]}]
# Stage previews per completed actor turn (stages, preview status, unreachable targets); a turn may preview nothing.
SCRIPT = (
    [(GRASP, "unreachable", ["approach"])],                 # first final: the baseline of the progress tracker
    [(GRASP, "unreachable", ["approach"])],                 # the same candidate again: no new evidence
    [(MOVED, "planned", [])],                               # a changed candidate: new evidence
    [],                                                     # nothing new
    [(MOVED, "planned", []), (GRASP, "unreachable", ["approach", "lift"])],
    [],
    [],
)
# (name, features.recovery_evidence): the tested-candidate ledger with and without the evidence switch.
SCENARIOS = (("recovery_evidence", True), ("bounded_only", False))


def _tree():
    import auriga
    return "port" if (Path(auriga.__file__).resolve().parent / "apps").is_dir() else "v1"


def _modules(tree):
    if tree == "port":
        from auriga.apps.evaluation.episode import wait_benchmark
        from auriga.core.storage.store import Store
    else:
        from auriga.evaluation.episode import wait_benchmark
        from auriga.store import Store
    return Store, wait_benchmark


def port_config(config_path, ignore_local_config=False):
    """A port config file, layered as the gateway layers it (with the tree's machine-local configs/auriga.local.json
    unless ``ignore_local_config``)."""
    from contextlib import nullcontext
    from unittest import mock
    from auriga.core import config as module
    patch = (mock.patch.object(module, "LOCAL_CONFIG_PATH", Path(config_path).with_name("no-local-config.json"))
             if ignore_local_config else nullcontext())
    with patch:
        return module.Config.load(config_path, environ={})


def port_policy(config_path, ignore_local_config=False):
    """The ContinuationPolicy the port's Workbench derives from a config file (port_config)."""
    from auriga.apps.gateway.workbench import _continuation_policy
    return _continuation_policy(port_config(config_path, ignore_local_config))


class ScriptedActor:
    """Records each completed turn's stage previews in the Store as the RoboCasa tool and the Harness do."""

    def __init__(self, store, session):
        self.store, self.session, self.calls = store, session, 0

    def act(self, previews):
        for stages, status, unreachable in previews:
            self.calls += 1
            call_id = f"call-{self.calls}"
            correlation = dict(thread_id=self.session.thread_id, turn_id=self.session.turn_id, tool_call_id=call_id)
            arguments = dict(mode="preview", stages=stages)
            self.store.save("tool_call", call_id, dict(params=dict(callId=call_id, tool="robot_action",
                                                                   arguments=arguments), correlation=correlation))
            rows = [dict(index=0, kind=stages[0]["kind"], reachable=status == "planned",
                         unreachable_targets=list(unreachable))]
            self.store.event("action.stage_preview", dict(status=status, observation_id=OBSERVATION["observation_id"],
                                                          physics_advanced=False, stages=rows),
                             correlation, world_kind="internal", sim_step=OBSERVATION["sim_step"],
                             step_domain=OBSERVATION["step_domain"])


async def _scenario(Store, wait_benchmark, root, recovery_evidence, policy, capabilities=CAPABILITIES, budget=BUDGET):
    store = Store(root, dict(IDENTITY))
    try:
        store.save("observation", OBSERVATION["observation_id"], dict(OBSERVATION))
        done = threading.Event()
        done.set()
        session = SimpleNamespace(state="completed", turn_done=done, turn_id="turn-1", thread_id="thread",
                                  model_limit_reached=threading.Event(),
                                  model_proxy=SimpleNamespace(limit_notified=False, request_count=1))
        harness = SimpleNamespace(episode_done=threading.Event(), episode_terminal=None, accepting=True,
                                  native_action_count=3, started_at=time.monotonic(),
                                  last_native_progress_at=time.monotonic(), active_action=None,
                                  latest=dict(observation_id=OBSERVATION["observation_id"]),
                                  capabilities=json.loads(json.dumps(capabilities)), action_budget=lambda: dict(budget))
        workbench = SimpleNamespace(session=session, harness=harness, store=store, completion_guidance="none",
                                    config=SimpleNamespace(features=SimpleNamespace(bounded_continuation=True,
                                                                                    recovery_evidence=recovery_evidence)),
                                    identity=dict(episode_id=IDENTITY["episode_id"]), initial_observation_id=None,
                                    current_unknown_actions=lambda: [], has_active_programs=lambda: False,
                                    program_continuation_state=lambda: dict(blocked=False, pending_reviews=[]),
                                    control_lock=asyncio.Lock())
        if policy is not None:
            workbench.continuation_policy = policy
        actor = ScriptedActor(store, session)
        actor.act(SCRIPT[0])
        turns = []

        def run_turn(prompt):
            turns.append(prompt)
            session.turn_id = f"turn-{len(turns) + 1}"
            session.model_proxy.request_count += 1
            if len(turns) < len(SCRIPT):
                actor.act(SCRIPT[len(turns)])
            else:
                harness.episode_done.set()
        session.run_turn = run_turn
        await asyncio.wait_for(wait_benchmark(workbench, asyncio.Event()), 30)
        events = [event["payload"] for event in store.events(limit=1000)
                  if event["type"] == "benchmark.actor_turn_continuation"]
        return dict(turns=turns, recovery_contexts=[event.get("recovery_context") for event in events],
                    stop_reason=getattr(harness, "wait_stop_reason", None))
    finally:
        store.close()


def render_continuations(config=None, ignore_local_config=False):
    """The continuation turns of every scenario rendered by the tree on PYTHONPATH (see the module docstring)."""
    tree = _tree()
    Store, wait_benchmark = _modules(tree)
    policy, declared = None, dict(capabilities=CAPABILITIES, budget=BUDGET)
    if tree == "port":
        from auriga.apps.gateway.workbench import _continuation_policy
        loaded = port_config(config or ROOT / "configs/robocasa-v1-parity.json", ignore_local_config)
        policy = _continuation_policy(loaded)
        if loaded.robocasa.horizon == "official":
            declared = dict(capabilities=horizon_capabilities(), budget=HORIZON_BUDGET)
    scenarios = {}
    for name, recovery_evidence in SCENARIOS:
        with tempfile.TemporaryDirectory() as directory:
            scenarios[name] = asyncio.run(_scenario(Store, wait_benchmark, Path(directory), recovery_evidence, policy,
                                                    **declared))
    return dict(tree=tree, scenarios=scenarios)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", help="port only: the config file whose continuation policy is rendered "
                                         "(default configs/robocasa-v1-parity.json)")
    parser.add_argument("--ignore-local-config", action="store_true",
                        help="port only: do not layer the tree's machine-local configs/auriga.local.json")
    arguments = parser.parse_args(argv)
    result = render_continuations(arguments.config, arguments.ignore_local_config)
    Path(arguments.out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"rendered {result['tree']} continuation turns -> {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
