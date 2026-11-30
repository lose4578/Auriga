"""Explicit environment construction; injected backends use the same Harness port."""
from types import MappingProxyType


def _robodojo():
    from .robodojo.robodojo import RobotBackend
    return RobotBackend


def _robocasa():
    from .robocasa.backend import RobotBackend
    return RobotBackend


def _robocoliseum():
    from .robocoliseum import RobotBackend
    return RobotBackend


# Environment name -> loader of its backend class. A backend module is imported only when its environment is used.
ENVIRONMENT_BACKENDS = MappingProxyType({"robodojo": _robodojo, "robocasa": _robocasa, "robocoliseum": _robocoliseum})


def backend_class(environment):
    """The backend class of ``environment`` (its module imported on use), or None for an unregistered environment.

    Besides its operations a backend class declares the facts others read without starting it: ``native_failures``
    (retryable_native_failures), ``read_native_verdict`` (recorded_native_verdict), ``chain_artifacts``
    (chain_artifacts), ``finish_trial_timeout_s`` (trial_finish_timeout_s), ``actor_harness_source``
    (actor_harness_source), ``actor_harness_source_files`` (actor_harness_source_files), ``run_provenance``
    (run_provenance), ``native_terminal_authority`` (native_terminal_authority), ``relay_transport_evidence`` and
    ``relay_pinned_status_retry`` (model_relay_options), ``model_budget_frozen_before_requests``
    (model_budget_frozen_before_requests), ``per_robot_frames`` (per_robot_frames), ``query_disclosure`` (what its
    read-only queries disclose, core/observation_policy.py run_actor_policy) and the startup facts of the Workbench:
    ``benchmark_name`` (the benchmark the native task prompt names), ``arx_operation_notes`` (the default operation
    notes, written for the ARX X5 unified actions, apply to its robot) and ``public_task_rules`` (the RoboDojo public
    task-rule catalogue and instruction overrides apply to its tasks)."""
    loader = ENVIRONMENT_BACKENDS.get(environment)
    return loader() if loader is not None else None


def create_backend(*, config, **kwargs):
    """Resolve an environment first; its adapter validates the robot binding."""
    try:
        backend = ENVIRONMENT_BACKENDS[config.backend.environment]
    except KeyError:
        raise ValueError(f"unsupported_environment: {config.backend.environment}") from None
    return backend()(config=config, **kwargs)


def retryable_native_failures(environment=None):
    """Native failures the backend of ``environment`` declares retryable infrastructure (its ``native_failures``).

    Every backend owns its declarations (``RobotProcess.native_failures``: the fixed failure text, the native-log
    and worker-reply signatures); the evaluation queue reads the declarations of its frozen configuration's
    environment here. An unregistered environment declares none, so nothing it reports is retried automatically.
    ``None`` returns every registered backend's declarations, each once, in registry order.
    """
    if environment is not None:
        backend = ENVIRONMENT_BACKENDS.get(environment)
        return tuple(getattr(backend(), "native_failures", ())) if backend is not None else ()
    declared = []
    for backend in ENVIRONMENT_BACKENDS.values():
        declared += [failure for failure in getattr(backend(), "native_failures", ()) if failure not in declared]
    return tuple(declared)


def recorded_native_verdict(worker_dir, environment=None):
    """The ended verdict a backend's worker recorded privately in its directory ``worker_dir`` at the native terminal
    (the backend class's ``read_native_verdict``; RoboCasa's ``native_verdict.json``), or None. ``environment`` names
    the backend; None asks every registered backend that declares the reader. Needs neither a live worker nor a
    backend instance: the evaluation queue reads ``<run>/private/robot`` after the gateway exited."""
    loaders = (ENVIRONMENT_BACKENDS.values() if environment is None
               else [ENVIRONMENT_BACKENDS[environment]] if environment in ENVIRONMENT_BACKENDS else [])
    for loader in loaders:
        read = getattr(loader(), "read_native_verdict", None)
        verdict = read(worker_dir) if callable(read) else None
        if verdict is not None:
            return verdict
    return None


def chain_artifacts(environment):
    """The files of a finished run that a chained evaluation-queue case may inherit from its predecessor (the backend
    class's ``chain_artifacts``: paths relative to the run directory, e.g. RoboCasa's private trial snapshot); empty
    for an unregistered environment or a backend that declares none."""
    backend = backend_class(environment)
    return tuple(getattr(backend, "chain_artifacts", ())) if backend is not None else ()


def trial_finish_timeout_s(environment, native_step_limit):
    """s the backend of ``environment`` allows the observer end of a sequential trial (its class's
    ``finish_trial_timeout_s``: the hold steps to a horizon of ``native_step_limit`` steps); 0 for an unregistered
    environment or a backend without sequential trials. The evaluation queue extends a stopping trial's grace by it."""
    backend = backend_class(environment)
    timeout = getattr(backend, "finish_trial_timeout_s", None) if backend is not None else None
    return float(timeout(native_step_limit)) if callable(timeout) else 0.0


def actor_harness_source(environment=None):
    """Whether the backend of ``environment`` gives the actor the published Harness source (its
    ``actor_harness_source``): read-only at ``/harness`` in the agent sandbox, or the staged copy the instructions
    name without it. The snapshot documents the ARX/RoboDojo tool implementation; a backend whose actor tools are
    its own declares False, and its actor gets neither the mount nor the pointer (Codex session and Workbench). An
    unregistered environment keeps the source (the historical behaviour).
    """
    backend = backend_class(environment)
    return bool(getattr(backend, "actor_harness_source", True)) if backend is not None else True


def actor_harness_source_files(environment=None):
    """Files the backend of ``environment`` adds to the actor's Harness source snapshot (its
    ``actor_harness_source_files``): paths relative to the ``auriga`` package, published next to the shared
    ``cortex/session/actor_source.SOURCE_FILES`` (``actor_source.published_files``), e.g. RoboColiseum's own actor
    tool modules that its published tools import. Empty for an unregistered environment or a backend that declares
    none (RoboDojo, RoboCasa), so their snapshot is exactly ``SOURCE_FILES``."""
    backend = backend_class(environment)
    return tuple(getattr(backend, "actor_harness_source_files", ())) if backend is not None else ()


def run_provenance(environment, capabilities=None):
    """``(data_origin, runtime_protocol)`` a run's manifest records. A backend class that declares ``run_provenance``
    records its declaration (RoboColiseum: robocoliseum_runtime / robocoliseum-native-v1, while its capabilities name
    the GenieSim CoRobot wire); every other run records what its ``capabilities`` declare (RoboCasa:
    robocasa_runtime / robocasa-native-v1), defaulting to RoboDojo's robodojo_runtime / robodojo-native-v1."""
    backend = backend_class(environment)
    declared = getattr(backend, "run_provenance", None) if backend is not None else None
    if declared is not None:
        return tuple(declared)
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    return (capabilities.get("data_origin", "robodojo_runtime"),
            capabilities.get("runtime_protocol", "robodojo-native-v1"))


def native_terminal_authority(environment):
    """The authority an ended native terminal of the backend of ``environment`` names when the terminal itself
    declares none (its class's ``native_terminal_authority``): the episode summary records it on that terminal
    (apps/evaluation/episode.py episode_summary), and scoring.terminal_authority then uses it instead of deriving
    one from the run's runtime protocol. None for an unregistered environment or a backend that declares none
    (RoboDojo, RoboCasa: derived from the protocol)."""
    backend = backend_class(environment)
    declared = getattr(backend, "native_terminal_authority", None) if backend is not None else None
    return declared if isinstance(declared, str) and declared else None


def model_budget_frozen_before_requests(environment):
    """Whether a Codex run of ``environment`` records its model-request ledger (``runtime/model_requests``: the
    completion budget ``limit``, its ``counting`` and the ``transport_recovery`` policy) before its relay admits the
    first request (its backend class's ``model_budget_frozen_before_requests``), so that a resume after zero
    completed requests keeps the budget and recovery policy it started with. False for an unregistered environment
    or a backend that declares nothing (RoboDojo, RoboCasa): the ledger appears with the first relay event, and a run
    without one resumes under the configured budget. A run without a budget (model.max_completed_responses null)
    records it first whatever the backend declares (cortex/session/codex.py CodexSession._prepare)."""
    backend = backend_class(environment)
    return bool(getattr(backend, "model_budget_frozen_before_requests", False)) if backend is not None else False


def per_robot_frames(environment):
    """Whether each robot of a run of ``environment`` reports its own calibrated reference frame (its backend
    class's ``per_robot_frames``; RoboColiseum: RoboDojo env_origin, G2 base_link). Such a run publishes the
    per-robot-frame geometry_query/depth_query texts: request_schema(per_robot_frames=True) and
    public_definitions(per_robot_frames=True) (runtime/tools/builtins.create_registry), the owner's geometry help
    (runtime/tools/handlers.geometry_query) and the capability-dependent depth help (perception/depth/depth_runtime.py).
    False for an unregistered environment or a backend that declares nothing (RoboDojo, RoboCasa): every
    observation uses env_origin, and the env_origin texts are published."""
    backend = backend_class(environment)
    return bool(getattr(backend, "per_robot_frames", False)) if backend is not None else False


def model_relay_options(environment):
    """The ModelRequestProxy options (cortex/session/model_proxy.py) the backend of ``environment`` declares for its
    Codex model relay: ``transport_evidence`` (its ``relay_transport_evidence``: one POST per counted attempt, with
    private transport diagnostics) and ``pinned_status_retry`` (its ``relay_pinned_status_retry``: an HTTP failure
    whose provider error is a configuration error keeps the pinned status classifier's retry verdict). Both are False
    for an unregistered environment or a backend that declares neither (RoboDojo, RoboCasa)."""
    backend = backend_class(environment)
    return dict(transport_evidence=bool(getattr(backend, "relay_transport_evidence", False)),
                pinned_status_retry=bool(getattr(backend, "relay_pinned_status_retry", False)))
