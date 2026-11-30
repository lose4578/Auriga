"""Loopback workbench, persistent SSE, read-only PTY, and run supervision."""

import asyncio
import json
import secrets
import time
import fcntl
import hashlib
import zlib
from pathlib import Path


from ...cortex.session.codex import CodexSession, CODEX_SDK_VERSION, CODEX_CLI_VERSION
from ...cortex.agents.base import AgentCapabilityError, read_agent_identity, session_backend_kind, session_capabilities
from ...cortex.agents.factory import EVIDENCE_CLIENT_RELAY, backend_requirements, create_session, evidence_client
from ...cortex.session.model_proxy import DEFAULT_MAX_RETRIES, RETRY_POLICY
from ...core.contracts import canonical, new_id, digest, IDENTITY
from ...core.presentation.actor_payload import ACTOR_PAYLOAD_PROFILES
from ...runtime.harness import Harness, REMINDER_IN_COMPACT_REQUEST, REMINDER_IN_TOOL_RESULT
from ...runtime.tools.builtins import create_registry, CONFIG_TOOL_NAMES
from ...robot.backends.factory import backend_class, create_backend, run_provenance
from ...core.storage.store import Store
from ...cortex.session.terminal import Terminal
from ...runtime.programs.runner import ProgramRunner
from ...perception.scene.scene_service import SceneService, TERMINAL as JOB_TERMINAL
from ...cortex.session.usage import load_price_card
from ...core.observation_policy import (ACTOR_PROFILES, LEGACY_ACTOR_PROFILE, actor_information_disclosure, actor_policy,
                                         has_calibration, allows_depth, compliance_profile, run_actor_policy)
from ...perception.depth.depth_runtime import INSTRUCTIONS as DEPTH_INSTRUCTIONS
from ...cortex.supervision.completion_guidance import (COMPLETION_GUIDANCE_MODES, COMPLETION_GUIDANCE_SOURCE,
                                  COMPLETION_GUIDANCE_TRIGGER, INITIAL_COMPLETION_GUIDANCE,
                                  hook_completion_guidance)
from ...cortex.context.task_notes import resolve_task_notes, handoff_policy
from ...runtime.actions.home_check import HOME_CHECK_POLICY
from ...cortex.supervision.actor_stall import ACTOR_STALL_POLICY, ACTOR_PROGRESS_POLICY, ACTOR_EVIDENCE_POLICY, PERSIST_POLICY
from ..library.scoring import SCORING_POLICY
from ...runtime.supervision import INACTIVITY_TIMEOUT_S
from ..evaluation.episode import (BENCHMARK_CONTINUATION, G2_CONTINUATION, NEUTRAL_CONTINUATION, ContinuationPolicy,
                                  record_evaluation, record_video)

from ...core.config import Config, cli_overrides, default_grasp_memory_dir, namespace_values
from ...core.storage.images import store_image_settings

from ...cortex.context.task_planning import PLANNING_VERSION
from ...cortex.context.public_task_rules import public_task_rules, robocasa_public_task_rules
from ...cortex.context.task_instruction_overrides import apply_task_instruction_override, task_instruction_override
from ...cortex.context.actor_instructions import CALIBRATED_OBSERVATION_INSTRUCTIONS, LEGACY_OBSERVATION_INSTRUCTIONS
from .routes import WorkbenchRoutes

_UNSET = object()

DEFAULT_PROMPT = """Development acceptance: inspect robot_capabilities and robot_observe. Using only those RGB images and measured robot state, choose one arm and move its EE a small safe distance of at most 10 mm in free space, preserving orientation and gripper. Set timeout_s=60 for this one movement. Execute at most one movement. Inspect the actual final feedback and RGB. Report request versus measurement, errors, and any uncertainty. This is an interface smoke test, not completion of the RoboDojo task. Do not inspect simulator task files or evaluation state."""


def _configured_tool_specs(config, tool_specs=(), owner=None):
    """Load optional tools only when enabled; bind reads to the owning workbench."""
    if config.features.robotic_view:
        from ...runtime.tools.plugins.robotic_view import make_robotic_view_tool, read_robotic_view

        def read_view(arguments, correlation):
            if owner is None:
                raise RuntimeError('robotic_view_owner_not_bound')
            return read_robotic_view(owner.harness, arguments, correlation)

        tool_specs = (*tool_specs, make_robotic_view_tool(read_view))
    if config.features.stereo_guide:
        from ...runtime.tools.plugins.stereo_guide import make_stereo_guide_tool, read_stereo_guide

        def read_stereo(arguments, correlation):
            if owner is None:
                raise RuntimeError('stereo_guide_owner_not_bound')
            return read_stereo_guide(owner.harness, arguments, correlation)

        tool_specs = (*tool_specs, make_stereo_guide_tool(read_stereo))
    if config.backend.environment == "robocasa":
        tool_specs = (*tool_specs, *_robocasa_tool_specs(config, owner))
    return tool_specs


def _robocasa_tool_specs(config, owner):
    """The RoboCasa365 tools (runtime/tools/plugins/robocasa*.py), bound late to the owning workbench's Harness.

    robot_action replaces the built-in by declaration; the world-point, privileged-task and object-table tools exist
    only when their robocasa switches are on, and every camera enum names the run's published cameras: the camera set
    of robocasa.cameras (plus navview with robocasa.legacy_navview_camera), as the worker publishes them. The
    world-point reads exist when the worker records world points (RoboCasaConfig.world_points: the parity condition's
    RPent record or the worker's own observation record). Their texts are the v1 definitions with
    robocasa.legacy_observation_contract, the current contracts otherwise; the robot_action contract documents the
    per-stage native steps with robocasa.stage_step_receipts and the preview's step estimates with
    robocasa.preview_step_estimates, with the official horizon (a declared native step limit) its execute display
    and its estimating preview show native_steps_remaining, robocasa.speed_control, robocasa.step_economy and
    robocasa.motion_early_stop extend it with the stage speed fields, the step savings and the early stop, and
    robocasa.carry_safety with the carry-safety rules and their stage field."""
    from ...robot.backends.robocasa.binding import get_robocasa_robot
    from ...runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
    settings = config.robocasa
    cameras = get_robocasa_robot(config.backend.robot_model_id).camera_ids(settings.legacy_navview_camera,
                                                                            settings.cameras)
    legacy_text = settings.legacy_observation_contract

    def harness():
        if owner is None:
            raise RuntimeError('robocasa_tools_owner_not_bound')
        return owner.harness

    specs = make_robocasa_tools(RoboCasaToolPort.bind(harness), cameras=cameras,
                                world_maps=settings.world_points, task_queries=settings.legacy_task_queries,
                                legacy_text=legacy_text, stage_steps=settings.stage_step_receipts,
                                step_limit=settings.horizon == "official" and not legacy_text,
                                step_estimates=settings.preview_step_estimates,
                                speed_control=settings.speed_control, step_economy=settings.step_economy,
                                carry_safety=settings.carry_safety, motion_early_stop=settings.motion_early_stop)
    if settings.object_table:
        from ...perception.external.robocasa_object_table import ObjectTableSettings, ObjectTableState, handle
        from ...runtime.tools.plugins.robocasa_object_table import make_robocasa_object_table_tool
        table = ObjectTableSettings(settings.sam_endpoint, settings.sam_timeout_s, settings.object_table_max_rows,
                                    cameras)
        state = ObjectTableState()
        specs.append(make_robocasa_object_table_tool(
            lambda arguments, correlation: handle(harness(), state, table, arguments, correlation), cameras=cameras,
            legacy_text=legacy_text))
    return specs


def _continuation_policy(config):
    """The run's generic continuation turn (evaluation.episode.ContinuationPolicy), chosen once from its config.

    RoboDojo keeps the historical text. A RoboCasa run receives the neutral text, which asserts nothing about the
    task state, with the neutral recovery wording (no success, completion or termination rule), unless
    robocasa.legacy_continuation restores the v1 continuation turn: the historical text and the recovery advice
    without native-step budgets (the RoboCasa backend declares no native-step limit). robocasa.continuation='none'
    sends no continuation: an actor turn end ends the episode (``ContinuationPolicy(None)``). A RoboColiseum run
    always receives the G2 text, which asserts no task state, never the home reminder (G2 has no home-pose
    completion rule)."""
    if config.backend.environment == "robocoliseum":
        return ContinuationPolicy(G2_CONTINUATION, home_reminder=False)
    if config.backend.environment != "robocasa":
        return ContinuationPolicy()
    if config.robocasa.continuation == "none":
        return ContinuationPolicy(None)
    if config.robocasa.legacy_continuation:
        return ContinuationPolicy(BENCHMARK_CONTINUATION, unbudgeted_recovery=True)
    return ContinuationPolicy(NEUTRAL_CONTINUATION, neutral_recovery=True)


class Workbench(WorkbenchRoutes):
    def __init__(self, root, task=_UNSET, gpu=_UNSET, max_actions=_UNSET, robot=None,
                 resume=_UNSET, replay=_UNSET, observation_profile=_UNSET, seed=_UNSET, layout_id=_UNSET,
                 price_card=None, pi05=_UNSET, visual_review_model=_UNSET, actor_payload_profile=_UNSET,
                 enable_wait=_UNSET, tracking_guard=_UNSET, joint_replan=_UNSET, completion_guidance=_UNSET,
                 motion_review=_UNSET, default_task_notes=_UNSET, vision_compare=_UNSET,
                 robotic_view=_UNSET, stereo_guide=_UNSET,
                 depth_skills=_UNSET, depth_auto_feedback=_UNSET, depth_event_payload=_UNSET, config=None, tool_specs=()):
        if observation_profile is not _UNSET and replay is not True:
            actor_policy(observation_profile)
        supplied = {key: value for key, value in locals().copy().items()
                    if value is not _UNSET and key in namespace_values(Config()) and key != 'price_card'}
        for name in ('enable_wait', 'tracking_guard', 'joint_replan', 'motion_review', 'pi05', 'default_task_notes', 'vision_compare',
                     'robotic_view', 'stereo_guide', 'depth_skills', 'depth_auto_feedback', 'depth_event_payload'):
            if name in supplied and type(supplied[name]) is not bool:
                raise ValueError('invalid_control_feature_flag')
        if actor_payload_profile is not _UNSET and actor_payload_profile not in ACTOR_PAYLOAD_PROFILES:
            raise ValueError('invalid_actor_payload_profile')
        if completion_guidance is not _UNSET and completion_guidance not in COMPLETION_GUIDANCE_MODES:
            raise ValueError('invalid_completion_guidance')
        selected = (config if config is not None else Config.load()).with_overrides(cli_overrides(supplied))
        requested_backend = selected.agent.backend
        resume, replay = selected.run.resume, selected.run.replay
        invocation_port = selected.run.port
        self.root = Path(root).resolve()
        occupied = self.root.exists() and any(path.name not in {'experiment.json', 'runtime.json'} for path in self.root.iterdir())
        if occupied and not (resume or replay):
            raise ValueError('run_directory_already_used: choose a fresh --run-dir or --resume')
        if (resume or replay) and not occupied:
            raise ValueError('resume_requires_existing_run')
        manifest = json.loads((self.root / 'manifest.json').read_text()) if (resume or replay) else {}
        if resume or replay:
            if manifest.get('effective_config') is not None:
                archived = dict(manifest['effective_config'])
                archived_features = dict(archived.get('features', {}))
                archived_features.setdefault('default_task_notes', False)
                archived_features.setdefault('vision_compare', True)
                archived_features.setdefault('actor_payload_profile', 'full_v1')
                archived_features.setdefault('completion_guidance', manifest.get('completion_guidance', {}).get('mode', 'none'))
                archived_features.setdefault('airborne_handoff', True)
                archived_features.setdefault('joint_replan', manifest.get('joint_replan', {}).get('enabled', False))
                for flag in ('bounded_continuation', 'motion_safety_guard', 'trajectory_preview', 'manipulation_protocol'):
                    archived_features.setdefault(flag, False)
                for flag in ('task_scheduling', 'operation_candidates', 'preview_intent', 'recovery_evidence', 'robotic_view', 'stereo_guide', 'self_briefing'):
                    archived_features.setdefault(flag, False)
                archived_features.setdefault('action_trajectory_delivery', 'automatic')
                archived['features'] = archived_features
                selected = Config.from_dict(archived)
            else:
                # Translate the actual historical fields without consulting a new
                # config file for features absent from old experiments.
                saved = {'run': {key: manifest[key] for key in ('task', 'seed', 'layout_id', 'max_actions', 'benchmark', 'task_notes', 'task_notes_source') if key in manifest},
                         'features': dict(observation_profile=manifest.get('observation_profile') if manifest.get('observation_profile') in ACTOR_PROFILES else LEGACY_ACTOR_PROFILE,
                            motion_review=manifest.get('motion_review', False),
                            vision_compare=manifest.get('vision_compare', True),
                            default_task_notes=manifest.get('task_notes_config', {}).get('default_enabled', False),
                            actor_payload_profile=manifest.get('actor_payload_profile', 'full_v1'),
                            enable_wait=manifest.get('enable_wait', False),
                            tracking_guard=manifest.get('tracking_guard', {}).get('enabled', False),
                            joint_replan=manifest.get('joint_replan', {}).get('enabled', False),
                            airborne_handoff=True,
                            bounded_continuation=False, motion_safety_guard=False,
                            trajectory_preview=False, manipulation_protocol=False,
                            task_scheduling=False, operation_candidates=False,
                            preview_intent=False, recovery_evidence=False,
                            robotic_view=False, stereo_guide=False, self_briefing=False,
                            completion_guidance=manifest.get('completion_guidance', {}).get('mode', 'none'),
                            pi05=manifest.get('pi05_enabled', False), visual_review_model=manifest.get('visual_review_model'))}
                if manifest.get('grasp_memory_dir'):
                    saved['features']['grasp_memory_dir'] = manifest['grasp_memory_dir']
                if 'task_notes_config' in manifest:
                    saved['run']['task_notes'] = manifest['task_notes_config'].get('custom_text')
                    saved['run']['task_notes_source'] = manifest['task_notes_config'].get('custom_source')
                saved['run']['wall_budget_s'] = manifest.get('actor_wait_budget_s')
                saved['model'] = {key: manifest[old] for key, old in (('name', 'model'), ('effort', 'effort')) if manifest.get(old)}
                if manifest.get('image_settings'):
                    saved['images'] = dict(manifest['image_settings'])
                    saved['images'].setdefault('reuse_exact_images', False)
                # Host paths can be selected on legacy runs that never recorded
                # deployment settings. Their experiment semantics stay frozen.
                saved.update(backend=selected.backend.to_dict(), policy=selected.policy.to_dict())
                saved['model']['codex_home'] = selected.model.codex_home
                selected = Config.from_dict(saved)
        selected = selected.with_overrides({'run': dict(run_dir=str(self.root), resume=resume, replay=replay, port=invocation_port)})
        if not has_calibration(selected.features.observation_profile):
            selected = selected.with_overrides({'features': {'motion_review': False, 'robotic_view': False, 'stereo_guide': False}})
        configured_specs = _configured_tool_specs(selected, tool_specs, self)
        unknown_tools = set(selected.features.disabled_tools) - create_registry(configured_specs).names - CONFIG_TOOL_NAMES
        if unknown_tools:
            raise ValueError('unknown_disabled_tools:' + ','.join(sorted(unknown_tools)))
        if not replay and "task_plan" in selected.features.disabled_tools:
            raise ValueError("required_task_plan_tool_cannot_be_disabled")
        if not replay:
            # Refuse a backend/feature combination before any run state, robot or native process exists.
            backend_requirements(selected)
        self.config = selected
        run, features = selected.run, selected.features
        if getattr(selected.robocoliseum, "submission_compliance", False) and not (resume or replay):
            # robocoliseum.submission_compliance: no operation_memory record of an earlier episode may be read.
            memory_root = Path(features.grasp_memory_dir).expanduser()
            if memory_root.is_dir() and any(memory_root.iterdir()):
                raise ValueError("submission_compliance_requires_fresh_grasp_memory: pass an empty per-episode "
                                 "--grasp-memory-dir")
        # robocoliseum.submission_compliance: how the actor's host file access is closed (sandbox, the launch-time
        # host guard, which refuses here before any actor starts, or the recorded local waiver); manifest field.
        from ...core.submission_host_guard import launch_record as submission_file_access
        self.submission_file_access = None if replay else submission_file_access(selected)
        task, gpu, seed, layout_id, max_actions = run.task, run.gpu, run.seed, run.layout_id, run.max_actions
        observation_profile = features.observation_profile
        actor_payload_profile, enable_wait = features.actor_payload_profile, features.enable_wait
        tracking_guard, joint_replan, motion_review = features.tracking_guard, features.joint_replan, features.motion_review
        pi05, visual_review_model, completion_guidance = features.pi05, features.visual_review_model, features.completion_guidance
        if not replay:
            actor_policy(observation_profile)
        if price_card is None and selected.model.price_card and not (resume or replay):
            price_card = load_price_card(selected.model.price_card)
        default_task_notes, vision_compare = features.default_task_notes, features.vision_compare
        self.default_task_notes = default_task_notes
        self.archived_task_notes = ({
            "text": manifest.get("task_notes"), "source": manifest.get("task_notes_source"),
            "config": manifest.get("task_notes_config", {
                "default_enabled": False, "default_version": None,
                "custom_text": manifest.get("task_notes"), "custom_source": manifest.get("task_notes_source"),
            }),
        } if resume or replay else None)
        if resume and getattr(selected.robocoliseum, "submission_compliance", False):
            # robocoliseum.submission_compliance: a resumed episode resends its archived notes unchecked by Config.
            from ...core.submission_compliance import archived_notes_violations
            names = archived_notes_violations(self.archived_task_notes)
            if names:
                raise ValueError("submission_compliance_forbids:" + ",".join(names))
        self.archived_public_task_rules = manifest.get("public_task_rules") if resume or replay else None
        self.archived_instruction_override = manifest.get("task_instruction_override") if resume or replay else None
        self.completion_guidance = completion_guidance
        self.initial_observation_id = None
        self.actor_payload_profile, self.enable_wait, self.tracking_guard = actor_payload_profile, enable_wait, tracking_guard
        self.joint_replan = joint_replan
        self.vision_compare = vision_compare
        self.observation_profile = observation_profile
        self.motion_review = motion_review
        # What the backend declares its read-only queries disclose (robot/backends/factory.py backend_class).
        self.query_disclosure = getattr(backend_class(selected.backend.environment), "query_disclosure", None)
        if resume and (manifest.get("observation_profile") not in ACTOR_PROFILES or
                       manifest.get("actor_information_policy") not in {actor_policy(observation_profile),
                           run_actor_policy(observation_profile, manifest.get("capabilities"), self.query_disclosure)}):
            raise ValueError("resume_requires_clean_actor_history: create a fresh run and thread")
        if resume:
            previous_card = manifest.get("price_card")
            if price_card is not None and price_card != previous_card:
                raise ValueError("resume_price_card_conflict: use offline report for a different schedule")
            price_card = previous_card
        self.grasp_memory_check = None
        profile = compliance_profile(self.config)
        if profile and not (resume or replay):
            # The compliant condition carries no memory across episodes or attempts: before any run state exists the
            # episode's own grasp-memory directory must be named and absent or empty (the store is created below).
            from ..evaluation.retry import fresh_memory_state
            memory = Path(self.config.features.grasp_memory_dir).expanduser().resolve()
            if memory == default_grasp_memory_dir():
                raise ValueError(f"robocasa_compliance_requires_own_grasp_memory_dir:{profile}: the shared default "
                                 "store carries memory across episodes")
            try:
                state = fresh_memory_state(memory)
            except ValueError as error:
                raise ValueError(f"robocasa_compliance_requires_empty_grasp_memory_dir:{profile}: {error}") from None
            self.grasp_memory_check = dict(grasp_memory_dir=str(memory), state=state, policy="fresh_per_episode")
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_lock = (self.root/"gateway.lock").open("a")
        try: fcntl.flock(self.run_lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError("run_gateway_already_owned")
        self.resume, self.replay = resume, replay
        self.identity = {key:manifest[key] for key in IDENTITY} if (resume or replay) else dict(run_id=self.root.name, episode_id=new_id("ep"), env_instance_id=new_id("env"), env_generation=1)
        self.store = Store(self.root, self.identity)
        self.identity.update(self.store.read_state("runtime", "identity", self.identity))
        # Identity of the agent session that recorded this run (runtime/agent; runtime/codex for older archives).
        self.previous_agent = read_agent_identity(self.store) if resume else None
        recorded_backend = (self.previous_agent or {}).get("backend")
        # Both the backend this invocation asked for and the archived configuration must match the recorded session.
        if recorded_backend is not None and {requested_backend, self.config.agent.backend} != {recorded_backend}:
            self.store.close()
            self.run_lock.close()
            raise ValueError(f"resume_agent_backend_changed: the run was recorded with agent backend {recorded_backend}; "
                             f"resume with --agent-backend {recorded_backend} or start a fresh run")
        if resume:
            worker = self.store.read_state("runtime", "robot") or {}
            pid = worker.get("pid")
            if pid and Path(f"/proc/{pid}/cmdline").exists():
                command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
                # Every Auriga-owned worker runs as a module under auriga.robot.backends (RoboDojo, RoboCasa).
                if "auriga.robot.backends." in command and str(self.root/"private"/"robot") in command:
                    self.store.close()
                    self.run_lock.close()
                    raise ValueError("resume_requires_previous_owned_robot_worker_exit")
            previous = dict(self.identity)
            self.identity.update(episode_id=new_id("ep"), env_generation=self.identity["env_generation"]+1)
            self.store.set_state("runtime", "identity", dict(self.identity))
            self.store.event("environment.recovery_reset", {"previous_identity":previous,"physics_restore":False})
        self.task, self.seed, self.layout_id = task, seed, layout_id
        self.pi05_enabled, self.gpu = pi05, gpu
        self.visual_review_model = visual_review_model
        # Snapshot every local implementation module, including optional adapters,
        # so adding a module cannot silently omit it from run provenance.
        source_paths = sorted(Path(__file__).parents[2].rglob("*.py"))
        source_paths += [Path(__file__).parents[2] / "cortex/context/robodojo_task_rules.json",
                         Path(__file__).parents[2] / "cortex/context/robocasa_task_rules.json",
                         Path(__file__).parents[2] / "cortex/context/robocasa_task_rules_v2.json",
                         Path(__file__).parents[2] / "cortex/context/task_instruction_overrides.json",
                         Path(__file__).parents[2] / "cortex/session/codex_responses.json"]
        self.source_hashes = {str(path.relative_to(Path(__file__).parents[2])): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in source_paths}
        self.source_ref = None
        if not replay:
            sources = {name: (Path(__file__).parents[2] / name).read_text() for name in self.source_hashes}
            self.source_ref = self.store.put_artifact(canonical(sources).encode(), "runtime_source", "application/json", "observer")
        self.robot = robot if robot is not None else create_backend(task=task, gpu_id=gpu, seed=seed, layout_id=layout_id, run_dir=self.root / "private" / "robot", observation_profile=observation_profile, tracking_guard=tracking_guard, joint_replan=joint_replan, config=self.config)
        actual_images = store_image_settings(self.store, self.config.images.to_dict())
        self.config = self.config.with_overrides({"images": actual_images})
        self.grasp_memory_store = None
        if not replay:
            memory_path = Path(self.config.features.grasp_memory_dir).expanduser().resolve()
            self.grasp_memory_store = Store(memory_path, self.identity)
        from ...runtime.stage_budget_harness import harness_class  # robocoliseum.stage_budget
        harness_type, harness_extra = harness_class(self.config)
        self.harness = harness_type(self.store, self.robot, max_actions, actor_payload_profile=actor_payload_profile, enable_wait=enable_wait,
                               observation_profile=observation_profile, motion_review=self.motion_review,
                               grasp_memory_store=self.grasp_memory_store, vision_compare=vision_compare, config=self.config,
                               task_plan_required=True, tool_specs=configured_specs, **harness_extra)
        from ...core.storage.frame_retention import install as install_storage  # W2 storage.* (default off)
        install_storage(self.harness, self.config)
        if self.config.backend.environment == 'robocoliseum':
            self.robot.on_episode_end = self.harness._native_progress
        if resume: self.harness.accepting=True  # Fresh environment generation; old unknown receipts remain immutable.
        self.session = create_session(self.config, self.root, self.store, self.harness.handle_tool,
                                      price_card=price_card, task_planning=self.harness.task_planning)
        codex_backend = self._backend_kind() == "codex"
        self.harness.delivery_channel = "codex_tool" if codex_backend else "agent_tool"
        # Codex re-injects the decision context into its own compaction request; every other backend gets it from
        # the Harness on the next actor tool response after the session reports a context reset (design §4.5).
        self.harness.decision_reminder_channel = (REMINDER_IN_COMPACT_REQUEST if codex_backend
                                                  else REMINDER_IN_TOOL_RESULT)
        if not (resume or replay):
            (self.root / 'effective_config.json').write_text(json.dumps(self.config.to_dict(), indent=2) + '\n')
        self.session.on_disconnect=self.harness.request_stop
        self.session.on_context_reset = self.harness.model_context_reset
        self.session.transport_recovery_gate = self.transport_recovery_block
        self.session.tool_parallel_safe = self.harness.tool_registry.parallel_safe
        # Published ToolSpec.parallel per actor tool (True | False | "request_dependent"), for MCP readOnlyHint.
        self.session.tool_parallel_hints = {tool["name"]: tool["parallel"]
                                            for tool in self.harness.tool_registry.manifest(self.harness)["tools"]}
        self.terminal = None
        self.status = "starting"
        self.starting = True
        self.control_responses = {}
        self.control_lock = asyncio.Lock()
        self.scene_service = None
        self.scene_forwarder = None
        self.controller = None
        self.loop = None
        self.closed = False

    def _notes_task(self, kind):
        """robocoliseum.s2_robot_notes_scope: the task name whose ``kind`` notes apply ('g2op': self.task)."""
        if getattr(self.config.robocoliseum, "s2_robot_notes_scope", "g2op") == "g2op":
            return self.task
        from ...robot.backends.robocoliseum.embodiments import notes_task
        return notes_task(self.task, kind, self.config.robocoliseum)

    def _family_notes(self, kind):
        """robocoliseum.s2_robot_notes_scope='all': wbc/dexmanip notes from their robot module, or None."""
        if getattr(self.config.robocoliseum, "s2_robot_notes_scope", "g2op") == "g2op":
            return None
        from ...robot.backends.robocoliseum.embodiments import family_notes
        return family_notes(self.task, kind, self.config.robocoliseum)

    def _season2_task_text(self, rules_text):
        """robocoliseum.forward_segments / task_mechanism_notes: (rules_text, prompt-record fields).

        Both default off; then rules_text is returned unchanged and no record field is added."""
        rc = self.config.robocoliseum
        records, parts = {}, []
        if rc.forward_segments:
            reader = getattr(self.robot, "public_task_segments", None)
            segments = reader() if callable(reader) else None
            records["public_task_segments"] = dict(segments=segments, delivered=bool(segments),
                                                   source="genie36_params_segments")
            if segments:
                parts.append("Step descriptions sent by the simulator with this task (public authored text, in order; "
                             "they describe the intended steps, not the scoring rules, and may leave out checked details):\n"
                             + "\n".join(f"{index}. {text}" for index, text in enumerate(segments, 1)))
            if getattr(rc, "first_segment_only", False):
                # robocoliseum.first_segment_only (iteration 2 dex lever): step 1 only, then stillness.
                from ...robot.backends.robocoliseum.first_segment import TEXT as first_segment_text
                records["first_segment_only"] = dict(delivered=bool(segments))
                if segments:
                    parts.append(first_segment_text)
        if rc.task_mechanism_notes:
            from ...robot.backends.robocoliseum.task_mechanism_notes import notes_text as mechanism_notes_text
            version = rc.task_mechanism_notes_version
            notes_task = self._notes_task("mechanism")
            mechanism = mechanism_notes_text(notes_task, version)
            if version == "v6":
                # v6 (p2c): the wbc notes keep the robot module's stage summary (s2_robot_notes_scope='all').
                mechanism = "\n".join(text for text in (mechanism, self._family_notes("mechanism")) if text)
            else:
                mechanism = mechanism or self._family_notes("mechanism")
            records["task_mechanism_notes"] = dict(task=self.task, text=mechanism or None, delivered=bool(mechanism))
            if notes_task != self.task:
                records["task_mechanism_notes"]["notes_task"] = notes_task
            if version != "v1":
                records["task_mechanism_notes"]["version"] = version
            if mechanism:
                parts.append(mechanism)
        if getattr(rc, "hang_grasp_hint", False):
            # robocoliseum.hang_grasp_hint (round 5): body-grasp preference for tasks with a Hang stage.
            from ...robot.backends.robocoliseum.task_mechanism_notes import hang_grasp_hint_text
            hint = hang_grasp_hint_text(self._notes_task("hang_grasp_hint"))
            records["hang_grasp_hint"] = dict(task=self.task, delivered=bool(hint))
            if hint:
                parts.append(hint)
        if getattr(rc, "hang_thread_protocol", False):
            # robocoliseum.hang_thread_protocol (round 6): threading and 3D release check for the cup-tree hang task.
            from ...robot.backends.robocoliseum.task_mechanism_notes import hang_thread_protocol_text
            protocol = hang_thread_protocol_text(self._notes_task("hang_thread_protocol"))
            records["hang_thread_protocol"] = dict(task=self.task, delivered=bool(protocol))
            if protocol:
                parts.append(protocol)
        for switch, function in (("pour_spawn_frame_note", "pour_spawn_frame_note_text"),
                                 ("ink_overlap_note", "ink_overlap_note_text"),
                                 ("pour_primitive", "pour_primitive_note_text")):
            if switch == "pour_primitive" and getattr(rc, "submission_compliance", False):
                # robocoliseum.submission_compliance: the robocoliseum_pour tool stays; its note is keyed on the
                # local task name and states task-asset dimensions, so it is not sent.
                continue
            if getattr(rc, switch, False):
                # robocoliseum.pour_spawn_frame_note / ink_overlap_note (p2a): checker-frame and ink notes for the
                # pour and write tasks (notes task of the switch's own kind, like hang_thread_protocol);
                # robocoliseum.pour_primitive (p2b): the robocoliseum_pour guidance line for the pour task.
                from ...robot.backends.robocoliseum import task_mechanism_notes
                note = getattr(task_mechanism_notes, function)(self._notes_task(switch))
                records[switch] = dict(task=self.task, delivered=bool(note))
                if note:
                    parts.append(note)
        if parts:
            rules_text = "\n".join(([rules_text] if rules_text else []) + parts)
        return rules_text, records

    async def start(self, prompt, benchmark=False, task_notes=None, task_notes_source=None, wall_budget_s=None):
        if self.resume and hasattr(self, 'config'):
            benchmark = self.config.run.benchmark
            task_notes, task_notes_source = self.config.run.task_notes, self.config.run.task_notes_source
            wall_budget_s = self.config.run.wall_budget_s
        if not self.replay and hasattr(self, 'config'):
            self.config = self.config.with_overrides({'run': dict(prompt=None if benchmark else prompt, benchmark=benchmark,
                task_notes=task_notes, task_notes_source=task_notes_source, wall_budget_s=wall_budget_s)})
            (self.root / 'effective_config.json').write_text(json.dumps(self.config.to_dict(), indent=2) + '\n')
        if self.replay:
            self.starting=False
            self.status="replay"
            self.harness.accepting=False
            self.scene_service=SceneService(self.root/"twin-service", image_settings=getattr(self.harness, "image_settings", self.config.images.to_dict()), **{key: value for key, value in getattr(self, "config", Config()).scene.to_dict().items() if key not in {"root", "port"}})
            self.harness.scene=self.scene_service.scene
            observations=self.store.records("observation")
            self.harness.latest=observations[-1] if observations else None
            self.harness.capabilities=self.store.read_state("runtime","capabilities") or self.store.read("configuration","robot_capabilities")
            info=read_agent_identity(self.store) or {}
            enter_replay=getattr(self.session, "enter_replay", None)
            if callable(enter_replay):
                enter_replay(info.get("thread_id"))
            else:
                self.session.thread_id=info.get("thread_id")
                self.session.state="replay"
            self.terminal=Terminal(self.root,self.root)
            saved_terminal=json.loads((self.root/"terminal.json").read_text()) if (self.root/"terminal.json").exists() else {}
            self.terminal.session_id=saved_terminal.get("session_id",self.terminal.session_id)
            self.terminal.thread_id=self.session.thread_id
            self.terminal._closed=True
            return
        robocasa = self.config.backend.environment == "robocasa"
        # A RoboCasa run states its own startup contract (cortex/context/robocasa_guidance.py) unless
        # robocasa.legacy_observation_contract restores the v1 text with the fixed ARX execution text.
        robocasa_contract = robocasa and not self.config.robocasa.legacy_observation_contract
        facts = backend_class(self.config.backend.environment)
        # The default operation notes are ARX X5 notes: a backend that declares they do not apply to its robot
        # (RoboCasa) withholds them and records why.
        notes_withheld = (not self.resume and benchmark and self.default_task_notes
                          and not getattr(facts, "arx_operation_notes", True))
        notes = self.archived_task_notes if self.resume else resolve_task_notes(
            default_enabled=benchmark and self.default_task_notes and not notes_withheld,
            custom_text=task_notes, custom_source=task_notes_source,
            manipulation_protocol=self.config.features.manipulation_protocol,
            task_scheduling=self.config.features.task_scheduling, operation_candidates=self.config.features.operation_candidates)
        from ...cortex.context.actor_instructions import task_notes as current_task_notes
        if not self.resume:
            notes = current_task_notes(notes)
        if notes_withheld:
            notes["config"]["default_withheld"] = dict(configured=True, reason="arx_operation_notes_not_applicable_to_backend")
        task_notes, task_notes_source = notes["text"], notes["source"]
        handoff = handoff_policy(self.config.features.airborne_handoff,
                                 handoff_preference=self.config.features.handoff_preference)
        # The public task-rule catalogue and the instruction overrides are RoboDojo's; a backend declares whether they
        # apply to its tasks (RoboCasa: no). A RoboCasa run lists its task's public success conditions instead when
        # robocasa.public_task_rules is on (the frozen RoboCasa365 catalogue of robocasa.public_task_rules_catalog; a
        # task without an entry is refused here, before the robot starts, as at launch).
        robodojo_catalogues = benchmark and getattr(facts, "public_task_rules", True)
        robocasa_rules = benchmark and robocasa and self.config.robocasa.public_task_rules
        rules = (self.archived_public_task_rules if self.resume
                 else public_task_rules(self.task) if robodojo_catalogues
                 else robocasa_public_task_rules(self.task, self.config.robocasa.public_task_rules_catalog)
                 if robocasa_rules else None)
        instruction_override = (self.archived_instruction_override if self.resume
                                else task_instruction_override(self.task, self.config.features.task_instruction_overrides)
                                if robodojo_catalogues else None)
        self.loop = asyncio.get_running_loop()
        self_briefing_at = self_briefing_task_text = None
        evaluator_notes_record = None
        season2_records = {}
        briefing_rules_text = False  # w34_profile='v4a': the rules text without the evaluator notes
        self.self_briefing = None
        try:
            if isinstance(self.harness, Harness):
                # Scene reconstruction is not implemented for actor tasks. Keep the
                # local geometry store, but do not start an unused scene service.
                self.harness.programs = ProgramRunner(self.harness.program_services())
            if not self.harness.accepting:
                return
            await asyncio.to_thread(self.harness.start)
            self.initial_observation_id = (getattr(self.harness, "latest", None) or {}).get("observation_id")
            if self.pi05_enabled:
                from ...runtime.policy.action_policy import OpenPIProcessPolicy
                self.harness.action_policy = await asyncio.to_thread(OpenPIProcessPolicy,
                    Path(self.config.policy.python),
                    Path(self.config.policy.checkpoint),
                    gpu=self.gpu, log_path=self.root / "private/pi05.log", timeout=120,
                    server_url=self.config.policy.server_url)
            if self.config.features.wall_oss:
                from ...runtime.policy.delegate_policy import XPolicyLabProcessPolicy
                settings = self.config.wall_oss
                urls = (settings.server_url, *settings.server_urls)
                # Several equivalent servers: a stable per-run choice spreads concurrent episodes.
                server_url = urls[zlib.crc32(self.identity["run_id"].encode()) % len(urls)]
                self.harness.store.event("policy_delegation.server_selected", dict(server_url=server_url,
                    candidates=len(urls), gate=settings.gate), source="policy_delegation")
                self.harness.delegate_policy = await asyncio.to_thread(XPolicyLabProcessPolicy,
                    server_url, python=settings.python, timeout_s=settings.timeout_s,
                    replan_steps=settings.replan_steps, log_path=self.root / "private/wall_oss.log",
                    evaluation_id=self.identity["run_id"], trial_id=f"{self.task}-{self.identity['run_id']}")
            rules_text = None                  # the public task rules the task prompt lists (benchmark runs only)
            if benchmark:
                instruction = self.harness.latest.get("task_instruction")
                if not instruction: raise ValueError("native_task_instruction_missing")
                instruction, rules_text = apply_task_instruction_override(instruction, rules, instruction_override)
                if self.config.backend.environment == 'robocoliseum':
                    # Season II default-off task-text additions (segments, curated asset mechanics).
                    rules_text, season2_records = self._season2_task_text(rules_text)
                if (self.config.backend.environment == 'robocoliseum'
                        and self.config.robocoliseum.evaluator_semantics_notes):
                    # robocoliseum.evaluator_semantics_notes: static cited checker semantics by task family.
                    from ...robot.backends.robocoliseum.evaluator_notes import notes_text
                    profile = self.config.robocoliseum.w34_profile
                    notes_task = self._notes_task("evaluator")
                    semantics_notes = notes_text(notes_task, profile, self.config.robocoliseum.stage_budget,
                                                 self.config.robocoliseum.evaluator_notes_g2_liftup,  # distinct from the task-notes record `notes`
                                                 season2=self.config.robocoliseum.evaluator_notes_season2,
                                                 season2_finemanip=self.config.robocoliseum.evaluator_notes_season2_finemanip,
                                                 season2_finemanip_version=self.config.robocoliseum.evaluator_notes_season2_finemanip_version,
                                                 season2_version=self.config.robocoliseum.evaluator_notes_season2_version,
                                                 pour_spawn_frame=getattr(self.config.robocoliseum,
                                                                          "evaluator_notes_pour_spawn", False))
                    if not semantics_notes and self.config.robocoliseum.evaluator_notes_season2:
                        semantics_notes = self._family_notes("evaluator") or semantics_notes
                    evaluator_notes_record = dict(task=self.task, text=semantics_notes or None,
                                                  delivered=bool(semantics_notes), channel="task_text_rules")
                    if notes_task != self.task:
                        evaluator_notes_record["notes_task"] = notes_task
                    if getattr(self.config.robocoliseum, "evaluator_notes_pour_spawn", False):
                        # robocoliseum.evaluator_notes_pour_spawn: S2_NOTES['pour_volume_spawn'] replaced 'pour_volume'.
                        evaluator_notes_record["pour_volume_note"] = "pour_volume_spawn"
                    if profile == "v4a":
                        # w34_profile='v4a': the notes stay out of the self-briefing task text.
                        evaluator_notes_record.update(profile=profile, self_briefing=False)
                        briefing_rules_text = rules_text
                    if semantics_notes:
                        rules_text = rules_text + "\n" + semantics_notes if rules_text else semantics_notes
                # The RoboCasa contract does not say when or why the episode ends.
                prompt = (f"Complete the following native {self._benchmark_name()} task: {instruction}\n"
                          "Use permitted RGB, measured state and tools; inspect actual feedback. "
                          + ("" if robocasa_contract else
                             "The environment ends execution automatically on its terminal condition. ")
                          + "Do not read simulator files or evaluator state.")
                if rules_text:
                    prompt += "\n" + rules_text
                if getattr(self.config.features, "self_briefing", False) and not self.resume:
                    # Notes, when generated, are inserted here: after the task text and public rules.
                    self_briefing_at = len(prompt)
                    briefing_rules = rules_text if briefing_rules_text is False else briefing_rules_text
                    self_briefing_task_text = instruction + ("\n" + briefing_rules if briefing_rules else "")
                prompt += "\nCurrent native execution budget: " + canonical(self.harness.action_budget())
            initial_guidance = (INITIAL_COMPLETION_GUIDANCE
                                if benchmark and not self.resume and self.completion_guidance in {"initial", "both"}
                                else None)
            if initial_guidance:
                prompt += f"\nPublic completion guidance: {initial_guidance}"
            if task_notes:
                prompt += "\nTask notes:\n" + task_notes
            home_check = getattr(self.harness, "home_check", None)
            state_aware_hook = self.completion_guidance in {"hook", "both"}
            # Chosen once; wait_benchmark sends exactly this text and wording, and the record below states it.
            policy = self.continuation_policy = _continuation_policy(self.config)
            # No continuation (robocasa.continuation='none'): an actor turn end ends the episode, nothing is sent.
            continues = policy.text is not None
            home_reminder = state_aware_hook and policy.home_reminder
            guidance_record = {
                "mode": self.completion_guidance, "source": COMPLETION_GUIDANCE_SOURCE,
                "initial_trigger": "initial_actor_prompt" if initial_guidance else None,
                "initial_prompt": initial_guidance,
                "initial_observation_id": self.initial_observation_id,
                "continuation_trigger": COMPLETION_GUIDANCE_TRIGGER if benchmark and continues else None,
                "continuation_condition": ("actor_turn_completed_before_native_terminal"
                                           if benchmark and continues else None),
                "continuation_policy": ("none" if not continues else
                                        HOME_CHECK_POLICY if benchmark and home_reminder else "generic"),
                "home_reference": home_check.reference_record() if home_check is not None else None,
                # The selected prompt depends on the current measured state;
                # actual decisions and delivery attempts are recorded per turn.
                "continuation_prompt": policy.text if benchmark and not state_aware_hook else None,
                "continuation_prompts": {
                    "away": (hook_completion_guidance(self.initial_observation_id) if policy.home_reminder
                             else policy.text),
                    "home": policy.text, "unknown": policy.text,
                } if benchmark and state_aware_hook and continues else None}
            if benchmark and self.config.features.bounded_continuation and continues:
                from ...cortex.supervision import recovery_guidance as recovery_module
                evidence = self.config.features.recovery_evidence
                unbudgeted = (policy.unbudgeted_recovery
                              and recovery_module.declares_no_step_limit(self.harness.capabilities))
                # The neutral wording names the native-step budget when the backend declares a limit.
                budgeted = policy.neutral_recovery and recovery_module.declares_step_limit(self.harness.capabilities)
                guidance_record["recovery_guidance"] = dict(
                    version=recovery_module.EVIDENCE_VERSION if evidence else recovery_module.VERSION,
                    instructions=recovery_module.advice(evidence=evidence, unbudgeted=unbudgeted,
                                                        neutral=policy.neutral_recovery, budgeted=budgeted),
                    context=("current actor observation" + ("" if unbudgeted else " and native budget")
                             + "; measured home status"))
                if policy.neutral_recovery:
                    guidance_record["recovery_guidance"]["wording"] = "neutral_budgeted" if budgeted else "neutral"
            prompt_record = {"prompt": prompt, "native_instruction": (getattr(self.harness, "latest", None) or {}).get("task_instruction"), "benchmark": benchmark,
                             "public_task_rules": rules,
                             "task_instruction_override": instruction_override,
                             "task_planning": {"version": PLANNING_VERSION, "required_before_robot_actions": True,
                                               "tool_choices": "advisory", "revisions": "actor_discretion"},
                             "task_notes": task_notes, "task_notes_source": task_notes_source,
                             "task_notes_config": notes["config"],
                             "handoff_policy": handoff,
                             "completion_guidance": guidance_record}
            if evaluator_notes_record is not None:
                prompt_record["evaluator_semantics_notes"] = evaluator_notes_record
            prompt_record.update(season2_records)  # empty unless a Season II task-text switch is on
            self.store.save("configuration", "task_prompt-" + digest(prompt_record), prompt_record)
            if not self.harness.accepting:
                return
            if getattr(self.robot, "process", None):
                self.store.set_state("runtime", "robot", {"pid":self.robot.process.pid,"run_dir":str(self.root/"private"/"robot")})
            # Published Harness source (design R4.4) for a backend that publishes it (factory.actor_harness_source):
            # mounted at /harness by the sandbox, named by the instructions below otherwise. CodexSession._prepare
            # refreshes the same copy; the environment's backend may add files (factory.actor_harness_source_files).
            from ...cortex.session.actor_source import snapshot_actor_source
            (self.root / "private").mkdir(mode=0o700, exist_ok=True)
            snapshot_actor_source(self.root / "private" / "actor-source", self.config.backend.environment)
            from ...cortex.context.actor_instructions import instructions as actor_instructions
            from ...robot.backends.factory import actor_harness_source
            source_root = None if self.config.features.sandbox_enabled else self.root / "private" / "actor-source"
            operation_memory = "operation_memory" not in self.config.features.disabled_tools
            if robocasa:
                from ...cortex.context import robocasa_guidance
                settings = self.config.robocasa
                # What the run publishes decides the contract text: the actor catalog after the worker's declarations.
                catalog = {tool["name"]: tool for tool in self.harness.tool_registry.catalog(self.harness, role="actor")}
                world_points = robocasa_guidance.world_point_tools(catalog)
                observation_contract = robocasa_guidance.observation_contract(
                    [camera["camera_id"] for camera in (self.harness.latest or {}).get("cameras") or ()],
                    world_points=world_points, torso=not settings.legacy_worker_contract,
                    calibration=has_calibration(self.observation_profile), legacy=not robocasa_contract)
            else:
                observation_contract = (DEPTH_INSTRUCTIONS if allows_depth(self.observation_profile) else
                    CALIBRATED_OBSERVATION_INSTRUCTIONS if has_calibration(self.observation_profile)
                    else LEGACY_OBSERVATION_INSTRUCTIONS)
            # A backend with its own execution contract replaces the shared ARX sections (actor_instructions task /
            # execution); the defaults keep the historical text.
            contract, handoff_text = {}, handoff["text"]
            if robocasa_contract:
                # The RoboCasa execution contract replaces the ARX execution text; the single arm has no handoff policy.
                contract = dict(task=robocasa_guidance.TASK_INSTRUCTIONS, execution=robocasa_guidance.EXECUTION_INSTRUCTIONS)
                handoff_text = None
            elif self.config.backend.environment == "robocoliseum":
                from ...runtime.actions.robocoliseum import instructions as g2_instructions
                execution_contract = g2_instructions()
                if self.config.robocoliseum.stage_budget != "off":
                    from ...robot.backends.robocoliseum.stage_budget import instructions as stage_budget_instructions
                    rc = self.config.robocoliseum
                    execution_contract += "\n" + (
                        stage_budget_instructions(rc.stage_budget, rc.w34_profile, rc.stage_step_limits)
                        if rc.w34_profile == "v4a" else stage_budget_instructions(rc.stage_budget))
                if self.config.robocoliseum.chunk_dispatch:
                    from ...robot.backends.robocoliseum.dispatch_budget import instructions as dispatch_instructions
                    rc = self.config.robocoliseum
                    execution_contract += "\n" + dispatch_instructions(
                        rc.stage_step_limits, rc.keepalive_hold_s if rc.keepalive_notice else 0.,
                        rc.keepalive_notice_version, compliant=rc.submission_compliance)
                    if rc.inference_physics_note:  # robocoliseum.inference_physics_note: end of the dispatch paragraph
                        from ...robot.backends.robocoliseum.dispatch_budget import physics_note
                        execution_contract += " " + physics_note(compliant=rc.submission_compliance)
                elif self.config.robocoliseum.inference_physics_note:
                    from ...robot.backends.robocoliseum.dispatch_budget import physics_note
                    execution_contract += "\n" + physics_note(
                        compliant=self.config.robocoliseum.submission_compliance)
                if self.config.robocoliseum.s2_manipulation_guidance:
                    from ...robot.backends.robocoliseum.s2_guidance import instructions as s2_guidance_instructions
                    execution_contract += "\n" + s2_guidance_instructions(
                        self.config.robocoliseum.s2_manipulation_guidance_version,
                        compliant=self.config.robocoliseum.submission_compliance)
                # robocoliseum.s2_handling_guidance / s2_cloth_guidance: one paragraph each ([] while both are off).
                from ...robot.backends.robocoliseum.dex_guidance import instructions as dex_guidance_instructions
                for paragraph in dex_guidance_instructions(self.config.robocoliseum):
                    execution_contract += "\n" + paragraph
                if self.config.robocoliseum.step_economy != "off":  # robocoliseum.step_economy: fewer-rows preference
                    from ...robot.backends.robocoliseum.step_economy import TEXT as step_economy_text
                    execution_contract += "\n" + step_economy_text
                if self.config.robocoliseum.program_run_libraries_note:
                    from ...runtime.actions.robocoliseum import PROGRAM_RUN_LIBRARIES_NOTE
                    execution_contract += "\n" + PROGRAM_RUN_LIBRARIES_NOTE
                if self.config.robocoliseum.stage_clock:  # robocoliseum.stage_clock: stage_mark tool rules
                    from ...robot.backends.robocoliseum.stage_clock import instructions as stage_clock_instructions
                    execution_contract += "\n" + stage_clock_instructions(self.config.robocoliseum.stage_step_limits)
                if self.config.robocoliseum.insert_primitive:  # robocoliseum.insert_primitive: robot_insert rules
                    from ...runtime.actions.robocoliseum_insert import INSTRUCTIONS as insert_instructions
                    execution_contract += "\n" + insert_instructions
                if self.config.robocoliseum.chassis_control:  # robocoliseum.chassis_control: robot_base_move rules
                    from ...robot.backends.robocoliseum.embodiments.wbc import instructions as base_move_instructions
                    execution_contract += "\n" + base_move_instructions(self.config.robocoliseum)
                observation_contract = ("Formal RGB and robot proprioception are available. Depth and camera calibration "
                    "are usable only where supplied in the same formal observation; missing fields remain unavailable. "
                    "Metric queries return the calibrated reference frame, normally base_link, in metres. "
                    "Neither segmentation nor depth provides hidden object state, contact truth or task scores.")
                contract = dict(execution=execution_contract)
            # The backend decides whether its actor gets the Harness source (the Codex session mounts it at /harness
            # under the same rule; the RoboCasa actor gets neither the mount nor a pointer, as in the v1 adaptation: the
            # source documents the ARX/RoboDojo tooling); the sandbox text names the package proxy only with
            # features.sandbox_package_egress.
            harness_source = actor_harness_source(self.config.backend.environment)
            package_install = self.config.features.sandbox_package_egress
            # Under a compliance profile the operation memory is the episode's own (fresh per attempt).
            episode_memory = compliance_profile(self.config) is not None
            instructions = actor_instructions(observation_contract, handoff_text, source_root=source_root,
                operation_memory=operation_memory, harness_source=harness_source, package_install=package_install,
                episode_memory=episode_memory, **contract)
            if robocasa and settings.guidance:
                # With the public task rules listed in the task prompt the guidance adds its one check sentence, which
                # under catalogue version 2 (visible evidence in the rules) names the camera images too.
                instructions += "\n\n" + robocasa_guidance.guidance(
                    request_limit=self.config.model.max_completed_responses, legacy=not robocasa_contract,
                    object_table=settings.object_table if not robocasa_contract else "object_table" in world_points,
                    world_points={"back_project_batch", "query_world_map", "robot_action target_px"} <= set(world_points),
                    task_rules=bool(rules_text), task_rules_catalog=settings.public_task_rules_catalog)
            if self.visual_review_model and not {"vision_review", "operation_verify"}.intersection(self.config.features.disabled_tools):
                from ...cortex.context.operation_verification import INSTRUCTIONS as verification_instructions
                instructions += "\n" + verification_instructions.replace("operation_verify", "vision_review(evidence_mode='operation')")
            from ...perception.external.obs3d import developer_instructions as obs3d_instructions
            instructions += obs3d_instructions(self.config.features)
            from ...cortex.context.delegation_gate import developer_instructions as delegation_instructions
            instructions += delegation_instructions(self.config)
            if getattr(self.config.features, "pose_skill", False):
                from ...perception.external.pose_skill import INSTRUCTIONS as pose_skill_instructions
                instructions += pose_skill_instructions
            if getattr(self.config.features, "held_perception", False):  # features.held_perception: one sentence
                from ...perception.external.held_perception import INSTRUCTION as held_perception_instruction
                instructions += "\n" + held_perception_instruction
            if self.config.images.feedback_policy == "adaptive":
                instructions += "\nAutomatic RGB may omit unchanged views; this does not prove unchanged object state. Read a needed saved view with history_view_observation."
            # Automatic initialization uses the same capability delivery path as a read.
            if isinstance(self.harness, Harness):
                capability_result = self.harness.invoke("robot_capabilities", {"detail": "summary"},
                    {"tool_call_id": "initialize-capabilities"}, role="actor")
                capability_result = self.harness.actor_output.present(capability_result)
                instructions += "\nRobot runtime capabilities\n" + capability_result["contentItems"][0]["text"]
                self.store.event("robot_capabilities.initialized", {"delivered": True})
            # Read the same robot-only API exposed to the actor. This costs no
            # actor turn, advances no simulation time and opens no task assets.
            if callable(getattr(self.harness, "robot_information", None)):
                robot_information = self.harness.robot_information()
            else:
                from ...robot.model.robot_information import robot_information as read_robot_information
                robot_information = read_robot_information(
                    (self.harness.capabilities or {}).get("robot_model_id") or "unknown")
            self.store.set_state("runtime", "robot_information", robot_information)
            # The RoboCasa contract delivers no robot-information briefing: this robot has no registered record (the
            # record would only say so), and its trailing sentence names robot_information, calibration and
            # geometry_image reads the run does not publish.
            self.store.event("robot_information.initialized", dict(
                robot_id=robot_information.get("robot_id"), available=robot_information.get("available"),
                section="default", order=(["harness_instructions", "task", "task_notes"] if robocasa_contract
                                          else ["robot_information", "harness_instructions", "task", "task_notes"])))
            if isinstance(self.harness, Harness):
                robot_information = self.harness.actor_output.present(robot_information)
            from ...robot.model.robot_information import robot_information_text
            geometry_guidance = ("The original URDF is supplied above. Read its STL/GLB meshes from the native ZIP with client.artifact using resource_ref when you need surface geometry. "
                                 if "urdf" in robot_information and robot_information.get('reference', {}).get('geometry', {}).get('resource_ref') else "")
            if not robocasa_contract:
                instructions = (robot_information_text(robot_information)
                    + "\n\nHarness instructions\n" + instructions
                    + "\n" + geometry_guidance
                    + "Calibration, when available, is anchored to its observation, not a substitute for current measured motion. robot_information can repeat these inputs, calibration rereads the latest published camera/base calibration, and section=all returns the detailed physical reference. "
                      "geometry_image is an optional illustrative drawing, not live visual evidence.")
            # A recorded identity without a thread (empty native record) starts a fresh thread, as before.
            if self.resume and (self.previous_agent or {}).get("thread_id"):
                self.harness.thread_id = await asyncio.to_thread(self.session.start, self.actor_tools(), instructions, self.previous_agent["thread_id"])
            else:
                self.harness.thread_id = await asyncio.to_thread(self.session.start, self.actor_tools(), instructions)
            self.harness.model_proxy = getattr(self.session, "model_proxy", None)
            # Forced full delivery (design §4.3) for a backend that cannot yet prove what its model still holds;
            # read after start() so a session may settle its delivery mode while starting. Codex: "delta".
            self.harness.context_epoch_volatile = getattr(self.session, "context_delivery", "delta") == "full"
            if isinstance(self.harness, Harness):
                # The capabilities already delivered in startup belong to the
                # newly created model context, not the pre-start empty identity.
                self.harness._capability_delivery.project(self.harness.capabilities,
                    epoch=self.harness._model_context_epoch(), current_action_budget=self.harness.action_budget())
            if not self.harness.accepting:
                return
            if self.visual_review_model:
                from ...cortex.session.visual_review import VisualReviewer
                options = {}
                if self._evidence_client() == EVIDENCE_CLIENT_RELAY:
                    # agent.evidence.upstream (when set) becomes the relay's "evidence" binding (design §9.4).
                    from ...cortex.agents.evidence import bind_evidence_upstream
                    upstream = bind_evidence_upstream(self.session, self.config)
                    if upstream != "actor":
                        options["upstream"] = upstream
                self.harness.visual_reviewer = VisualReviewer(self._evidence_agent(**options))
            if self_briefing_at is not None:
                # features.self_briefing: one fresh helper turn of the actor model before the first actor turn.
                from ...cortex.context import self_briefing as briefing
                agent = self._evidence_agent(model=self.session.model,
                    base_instructions=briefing.BASE_INSTRUCTIONS,
                    developer_instructions=briefing.DEVELOPER_INSTRUCTIONS, source=briefing.SOURCE)
                record = await asyncio.to_thread(briefing.generate, agent, self.store,
                    getattr(self.harness, "latest", None), self_briefing_task_text)
                if record["status"] == "applied":
                    prompt = prompt[:self_briefing_at] + briefing.section(record["notes"]) + prompt[self_briefing_at:]
                record["actor_prompt"] = prompt
                self.self_briefing = record
                self.store.save("configuration", "self_briefing-" + digest(record), record)
                if not self.harness.accepting:
                    return
            # An empty thread has no rollout; start the task once before attaching TUI.
            if not self.resume:
                await asyncio.to_thread(self.session.run_turn, prompt)
            if not self.harness.accepting and not getattr(self.harness, "episode_terminal", None):
                return
            attach = self._terminal_attach_spec() if getattr(self, 'config', Config()).features.terminal else None
            if attach is not None:
                self.terminal = Terminal(self.root, attach["cwd"], command_prefix=attach["command_prefix"],
                                         env=attach["env"])
                await self.terminal.start(attach["attach_uri"], attach["thread_id"])
            if not self.harness.accepting and not getattr(self.harness, "episode_terminal", None):
                return
            self.status = "running"
            codex_backend = self._backend_kind() == "codex"
            capabilities = self.harness.capabilities or {}
            # The ARX joint-space guards act only through the unified arm robot_action.
            unified = (capabilities.get("unified_action") or {}).get("available") is not False
            # A backend's declared queries (RoboCasa world maps, privileged task predicates) name the policy.
            query_disclosure = getattr(self, "query_disclosure", None)
            disclosure = actor_information_disclosure(capabilities, query_disclosure)
            # Run-level provenance as the environment's backend declares it (factory.run_provenance).
            data_origin, runtime_protocol = run_provenance(self.config.backend.environment, capabilities)
            manifest = dict(schema_version="0.1", **self.identity,
                            data_origin=data_origin,
                            actor_information_policy=run_actor_policy(self.observation_profile, capabilities,
                                                                      query_disclosure),
                            **({"actor_information_disclosure": disclosure} if disclosure else {}),
                            motion_review=self.motion_review, vision_compare=self.vision_compare,
                            task_planning=dict(version=PLANNING_VERSION, required_before_robot_actions=True,
                                               tool_choices="advisory", revisions="actor_discretion"),
                            grasp_memory_dir=str(self.grasp_memory_store.root) if self.grasp_memory_store else None,
                            observation_profile=(getattr(self.harness,"latest",None) or {}).get("observation_profile", "synthetic_fixture"), clock_policy="paused_between_gateway_operations",
                            model=self.session.model, provider=self.session.provider, effort=self.session.effort,
                            price_card=self.session.price_card, codex_sdk=CODEX_SDK_VERSION if codex_backend else None,
                            codex_cli=CODEX_CLI_VERSION if codex_backend else None,
                            codex_cli_executable=str(self.session.cli_executable) if codex_backend else None,
                            capabilities=self.harness.capabilities,
                            image_settings=self.store.read_state("runtime", "image_settings"),
                            model_image_policy=self.store.read_state("runtime", "model_image_policy"),
                            actor_payload_profile=self.actor_payload_profile, enable_wait=self.enable_wait,
                            tracking_guard={"enabled": self.tracking_guard and unified, "threshold_rad": .5,
                                            "consecutive_native_steps": 5, "scope": "active_arm_ee_motion"},
                            joint_replan={"enabled": self.joint_replan and unified, "scope": "backend_free_ee",
                                          "candidate": "nearest_limit_valid_periodic_endpoint",
                                          "selection": "native_success_and_shorter_resampled_path",
                                          "minimum_remaining_wall_s": 15},
                            task=self.task, seed=self.seed, layout_id=self.layout_id,
                            max_actions=self.harness.max_actions if isinstance(self.harness, Harness) else None,
                            actor_wait_budget_s=wall_budget_s,
                            runtime_protocol=runtime_protocol,
                            model_request_limit=self.config.model.max_completed_responses,
                            model_request_count_basis="delivered usable completed actor, visual-helper and compaction responses; failed/incomplete attempts excluded",
                            model_attempt_max_retries=DEFAULT_MAX_RETRIES,
                            model_request_timeout_s=None, model_auto_retries=DEFAULT_MAX_RETRIES, model_retry_policy=RETRY_POLICY,
                            no_progress_timeout_s=INACTIVITY_TIMEOUT_S, startup_timeout_s=900,
                            progress_clock="last_model_code_robot_or_simulator_activity",
                            read_only_queries_between_actions=None,
                            pi05_enabled=self.pi05_enabled, visual_review_model=self.visual_review_model,
                            source_sha256=self.source_hashes, benchmark=benchmark,
                            # v4: v3 plus an actor turn end as the task limit actor_finished (no continuation).
                            benchmark_terminal_policy=(None if not benchmark else "native_terminal_and_task_limits_v3"
                                                       if self.continuation_policy.text is not None
                                                       else "native_terminal_and_task_limits_v4"),
                            actor_stall_policy=ACTOR_STALL_POLICY if benchmark else None,
                            actor_progress_policy=(ACTOR_EVIDENCE_POLICY if self.config.features.recovery_evidence else ACTOR_PROGRESS_POLICY)
                                if benchmark and self.config.features.bounded_continuation else None,
                            **({"actor_persist_policy": PERSIST_POLICY}
                               if benchmark and self.config.features.persist_until_terminal != "off" else {}),
                            scoring_policy=SCORING_POLICY,
                            completion_guidance=guidance_record,
                            source_ref=self.source_ref,
                            task_notes=task_notes, task_notes_source=task_notes_source,
                            task_notes_config=notes["config"],
                            handoff_policy=handoff,
                            public_task_rules=rules,
                            task_instruction_override=instruction_override,
                            thread_id=self.session.thread_id,
                            app_server_pid=self.session.process.pid if codex_backend else None,
                            terminal_session_id=self.terminal.session_id if self.terminal else None,
                            terminal_pid=self.terminal.process.pid if self.terminal else None,
                            effective_config=getattr(self, "config", Config()).to_dict(),
                            tool_catalog=self.harness.tool_registry.manifest(self.harness),
                            local_scene=self.harness.scene.capabilities())
            if not codex_backend:
                # Codex-only provenance keys are absent for other backends; agent_backend carries theirs.
                for key in ("codex_sdk", "codex_cli", "codex_cli_executable", "app_server_pid"):
                    manifest.pop(key)
            manifest["agent_backend"] = self._agent_provenance()
            if self.visual_review_model or (benchmark and self.config.features.self_briefing):
                # Effective evidence helper client (design §9.6); absent without an evidence feature, so
                # default Codex manifests keep their key set.
                manifest["evidence_client"] = self._evidence_client()
            if self.self_briefing is not None:
                manifest["self_briefing"] = self.self_briefing
            if getattr(self, "grasp_memory_check", None) is not None:
                # Compliant condition: the episode's grasp memory was checked absent or empty before it started.
                manifest["grasp_memory_check"] = self.grasp_memory_check
            if self.sequential_trial:
                # Observer identity of a sequential trial (absent otherwise, so other manifests keep their key set).
                run = self.config.run
                manifest["trial_index"] = run.trial_index
                manifest["trial_protocol"] = dict(protocol=self.config.robocasa.trial_protocol,
                                                  trial_index=run.trial_index,
                                                  inherited_artifact=run.inherited_artifact,
                                                  inherited_artifact_sha256=run.inherited_artifact_sha256)
            if getattr(self, "submission_file_access", None) is not None:
                # robocoliseum.submission_compliance: how the actor's host file access was closed.
                manifest["submission_file_access"] = self.submission_file_access
            self.store.set_state("runtime", "identity", dict(self.identity))
            (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2))
            self.store.event("run.started", {"manifest_ref": "manifest.json"}, {"thread_id": self.session.thread_id})
        finally:
            try:
                if not self.harness.accepting and not getattr(self.harness, "episode_terminal", None):
                    self.status = "unknown"
                    try:
                        await asyncio.to_thread(self.robot.close)
                    finally:
                        try:
                            if self.terminal:
                                await self.terminal.close()
                        finally:
                            await asyncio.to_thread(self.session.close)
                    unresolved = self.current_unknown_actions()
                    self.status = "unknown" if self.harness.active_action or unresolved else "stopped"
                    self.store.event("run." + self.status, {"reason": "stop_during_startup"})
            finally:
                self.starting = False

    def _benchmark_name(self):
        """The benchmark the native task prompt names, as the environment's backend declares it (RoboDojo, RoboCasa365,
        RoboColiseum)."""
        return getattr(backend_class(self.config.backend.environment), "benchmark_name", "RoboDojo")

    # ---- agent session protocol, read tolerantly -------------------------------------------------------------
    # Sessions implement auriga.cortex.agents.base.AgentSession. Duck-typed, Codex-shaped sessions (test fakes,
    # pre-protocol objects) lack the protocol members; they are served by the Codex implementation of the member,
    # i.e. exactly the attribute probing the gateway used before the protocol existed.

    def _backend_kind(self):
        """The session's backend kind; duck-typed sessions without ``backend_kind`` are Codex-shaped."""
        return session_backend_kind(self.session)

    def _session_capability(self, name):
        """``session.capabilities.<name>``; duck-typed sessions without capabilities get the Codex value."""
        return bool(getattr(session_capabilities(self.session, CodexSession.capabilities), name, False))

    def _terminal_attach_spec(self):
        """Live native TUI attachment, or None when the backend has no terminal (skipped, not an error)."""
        if not self._session_capability("terminal_attach"):
            return None
        spec = getattr(self.session, "terminal_attach_spec", None)
        return spec() if callable(spec) else CodexSession.terminal_attach_spec(self.session)

    def _owned_session_processes(self):
        owned = getattr(self.session, "owned_processes", None)
        return list(owned()) if callable(owned) else CodexSession.owned_processes(self.session)

    def _evidence_client(self):
        """Effective evidence helper client of this run: "codex_agent" (Codex default) or "relay"."""
        return evidence_client(self.config, self._backend_kind())

    def _evidence_agent(self, **options):
        """Evidence helper for visual review / self-briefing from ``session.evidence_agent(**options)``.

        Codex: ``CodexEvidenceAgent`` unless ``agent.evidence.client="relay"``; other backends: ``RelayEvidenceClient``.
        Duck-typed, Codex-shaped sessions without the protocol member get the Codex selection for this run's config.
        """
        factory = getattr(self.session, "evidence_agent", None)
        if callable(factory):
            return factory(**options)
        if self._evidence_client() == EVIDENCE_CLIENT_RELAY:
            from ...cortex.agents.evidence import RelayEvidenceClient
            return RelayEvidenceClient(self.session, **options)
        from ...cortex.session.codex_evidence_agent import CodexEvidenceAgent
        return CodexEvidenceAgent(self.session, **options)

    def _agent_provenance(self):
        provenance = getattr(self.session, "provenance", None)
        return provenance() if callable(provenance) else CodexSession.provenance(self.session)

    def actor_tools(self):
        if hasattr(self, 'harness'):
            return self.harness.tool_registry.catalog(self.harness, role='actor')
        from types import SimpleNamespace
        config = getattr(self, 'config', Config())
        runtime = SimpleNamespace(config=config, disabled_tools=config.features.disabled_tools,
            observation_profile=getattr(self, 'observation_profile', config.features.observation_profile),
            motion_review=getattr(self, 'motion_review', config.features.motion_review),
            enable_wait=getattr(self, 'enable_wait', False),
            vision_compare=getattr(self, 'vision_compare', config.features.vision_compare),
            visual_reviewer=getattr(self, 'visual_review_model', None),
            action_policy=True if getattr(self, 'pi05_enabled', False) else None,
            delegate_policy=True if config.features.wall_oss else None,
            capabilities=None, programs=True)
        return create_registry(runtime=runtime).catalog(runtime, role='actor')

    def drain_scene_events(self):
        if not self.scene_service: return
        cursor=self.store.read_state("runtime","scene_cursor",0)
        end = self.scene_service.store.event_cursor()
        while cursor < end:
            page = self.scene_service.event_page(cursor)
            if not page["events"]:
                break
            for event in page["events"]:
                self.store.ingest_event(event)
            cursor = page["next_cursor"]
            self.store.set_state("runtime", "scene_cursor", cursor)

    async def forward_scene_events(self):
        while True:
            self.drain_scene_events()
            await asyncio.sleep(.05)

    def submit_scene_thread(self, request, correlation):
        async def submit():
            job = self.scene_service.submit(request, "build_scene", identifier="job-"+digest(correlation)[:32])
            self.store.event("scene.job_linked", {"job_id":job["job_id"]}, correlation, world_kind="internal")
            return job
        return asyncio.run_coroutine_threadsafe(submit(),self.loop).result(15)

    def snapshot(self):
        if self.controller and self.controller["expires_at"] < time.time(): self.controller=None
        return dict(**self.identity, status=self.status, thread_id=self.session.thread_id, turn_id=self.session.turn_id,
                    codex_status=self.session.state, agent_backend=self._backend_kind(), agent_status=self.session.state,
                    action_count=self.harness.action_count, accepting_actions=self.harness.accepting,
                    active_action=self.harness.active_action, motion_status=self.harness.states.get(self.harness.active_action,{}).get("status","idle"),
                    controller={"owner_client_id":self.controller["client_id"] if self.controller else None,"expires_at":self.controller["expires_at"] if self.controller else None,"can_claim":self.controller is None},
                    pending_requests=[r for r in self.store.states("native_request") if r["status"]=="pending"],
                    token_accounting=self.store.read_state("runtime", "token_accounting"),
                    terminal=self.terminal.status() if self.terminal else None, capabilities=self.harness.capabilities)

    def authorize_writer(self, value, origin):
        self.snapshot()
        if not self.controller:
            if origin: raise ValueError("input_owner_claim_required")
            return
        if value.get("client_id") != self.controller["client_id"] or not secrets.compare_digest(str(value.get("writer_token","")),self.controller["token"]):
            raise ValueError("input_owner_conflict")
        self.controller["expires_at"]=time.time()+30

    async def execute_control(self, value, origin=None):
        command, identifier = value.get("command"), value["request_id"]
        if self.replay: raise ValueError("replay_is_read_only")
        if command in ("claim_input","renew_input","release_input"):
            client_id=value.get("client_id")
            if not isinstance(client_id,str) or not 0<len(client_id)<=128: raise ValueError("invalid_client_id")
            self.snapshot()
            if command=="claim_input":
                if self.controller and self.controller["client_id"]!=client_id: raise ValueError("input_owner_conflict")
                if self.controller: self.authorize_writer(value,origin)
                if not self.controller: self.controller={"client_id":client_id,"token":secrets.token_urlsafe(32),"expires_at":time.time()+30}
            else:
                self.authorize_writer(value,origin)
                if command=="release_input": self.controller=None
            return {"request_id":identifier,"status":"released" if not self.controller else "owned","writer_token":self.controller["token"] if self.controller else None,"expires_at":self.controller["expires_at"] if self.controller else None}
        if command=="stop": return await self.stop(identifier)
        self.authorize_writer(value,origin)
        if command=="reply":
            result=await asyncio.to_thread(self.session.reply,value["native_request_id"],value["response"])
            return {**result,"control_request_id":identifier}
        if command=="reset":
            if self.starting or self.session.state=="running" or self.harness.active_action: raise ValueError("reset_requires_idle_turn_and_motion")
            if self.harness.programs:
                programs = self.harness.programs.snapshot()
                if programs['active_jobs'] or programs['unresolved_jobs']:
                    raise ValueError("reset_requires_program_stop")
            if self.scene_service:
                for job in self.scene_service.jobs():
                    if job["status"] not in JOB_TERMINAL: self.scene_service.transition(job,job["status"],cancel_requested=True,cancel_reason="environment_reset")
                deadline=time.monotonic()+10
                while self.scene_service.processes and time.monotonic()<deadline: await asyncio.sleep(.05)
                if self.scene_service.processes: raise ValueError("scene_workers_stop_unconfirmed")
            observation=await asyncio.to_thread(self.harness.reset,value.get("seed",0),value.get("layout_id",0))
            if self.scene_service: self.scene_service.closing=False
            self.status="running" if self.harness.accepting else "stopped"
            return {"request_id":identifier,"status":"reset","observation_id":observation["observation_id"],**self.identity}
        if command=="steer":
            # Mid-turn operator input: joins the running turn; stop/hold remain the way to halt motion.
            text=value.get("prompt")
            if not isinstance(text,str) or not text.strip() or len(text)>16000: raise ValueError("invalid_task_prompt")
            if not self._session_capability("steer"): raise AgentCapabilityError("steer_unsupported_by_backend")
            if self.starting or self.session.state!="running": raise ValueError("no_active_turn_to_steer")
            turn_id=await asyncio.to_thread(self.session.steer,text)
            return dict(request_id=identifier,thread_id=self.session.thread_id,turn_id=turn_id,status="steered")
        if command=="prompt":
            if self.starting or not self.harness.accepting or self.session.state=="running" or self.harness.active_action: raise ValueError("run_not_ready_for_new_task")
            prompt=value.get("prompt")
            if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>16000: raise ValueError("invalid_task_prompt")
            turn_id=await asyncio.to_thread(self.session.run_turn,prompt)
            return dict(request_id=identifier,thread_id=self.session.thread_id,turn_id=turn_id,status="running")
        raise ValueError("unsupported_control_command")

    def current_unknown_actions(self):
        from ...core.presentation.feedback_delivery import execution_unconfirmed
        programs = getattr(self.harness, 'programs', None)
        if programs and programs.unresolved_jobs():
            return True
        reset=self.store.read_state("runtime","reset")
        if reset and reset["status"]=="unknown" and hasattr(self,"identity") and all(reset.get(key)==self.identity[key] for key in IDENTITY): return True
        for identifier,state in self.harness.states.items():
            if not execution_unconfirmed(state): continue
            if not hasattr(self,"identity"): return True
            try: request=self.store.read("action_request",identifier)
            except KeyError: return True
            if all(request.get(key)==self.identity[key] for key in IDENTITY): return True
        return False

    def transport_recovery_block(self):
        """A model resend is safe only while the paused world has no pending action."""
        harness = self.harness
        if self.closed or not harness.accepting:
            return "harness_not_accepting"
        if harness.episode_done.is_set():
            return "native_episode_ended"
        if harness.active_action:
            return "action_in_progress"
        if self.current_unknown_actions():
            return "action_status_unknown"
        if self.has_active_programs():
            return "program_active"
        return None

    def has_active_programs(self):
        programs = getattr(self.harness, "programs", None)
        return bool(programs and programs.snapshot()['active_jobs'])

    def program_continuation_state(self):
        """Only an acknowledged review pause permits another benchmark turn."""
        programs = getattr(self.harness, "programs", None)
        return programs.continuation_state() if programs else dict(blocked=False, pending_reviews=[])

    async def abort_startup(self, starting):
        """Unblock the original startup owner without leaving late-created children."""
        signalled = {}
        while not starting.done():
            processes = (("robot", getattr(self.robot, "process", None)),
                         *Workbench._owned_session_processes(self),
                         ("terminal", getattr(self.terminal, "process", None)))
            for role, process in processes:
                if process is None or process.poll() is not None:
                    continue
                previous = signalled.get(process)
                signal_name = "SIGTERM" if previous is None else "SIGKILL"
                if previous is not None and (previous[2] == "SIGKILL" or time.monotonic() - previous[1] < 5):
                    continue
                try:
                    process.terminate() if previous is None else process.kill()
                except ProcessLookupError:
                    continue
                signalled[process] = (role, time.monotonic(), signal_name)
                if role == "robot":
                    self.robot.startup_forced_termination = signal_name
                self.store.event("run.startup_process_signalled", dict(role=role, pid=process.pid, signal=signal_name))
            await asyncio.sleep(.05)
        for process, (role, _, signal_name) in signalled.items():
            self.store.event("run.startup_process_exit", dict(role=role, pid=process.pid,
                signal=signal_name, process_exit_confirmed=process.poll() is not None, returncode=process.returncode))

    async def stop(self, request_id):
        if request_id in self.control_responses:
            return self.control_responses[request_id]
        self.status = "stop_requested"
        self.harness.request_stop()  # Close motion admission before cancelling any owned program.
        if getattr(self.harness,"programs",None):
            self.harness.programs.cancel_all()
        if getattr(self,"scene_service",None):
            await self.scene_service.stop_jobs()
            self.drain_scene_events()
        if self.starting:
            response = dict(request_id=request_id, status="stop_requested", reason="waiting_for_startup_to_release_owned_resources")
            self.control_responses[request_id] = response
            self.store.event("run.stop_requested", response)
            return response
        try:
            await asyncio.wait_for(asyncio.to_thread(self.session.interrupt), timeout=45)
            deadline = asyncio.get_running_loop().time() + 45
            while (self.harness.active_action or self.session.state == "running" or self.has_active_programs()) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.05)
            unresolved = self.current_unknown_actions()
            self.status = "stopped" if self.harness.active_action is None and self.session.state != "running" and not self.has_active_programs() and not unresolved else "unknown"
        except Exception as error:
            self.status = "unknown"
            self.store.event("run.stop_unknown", {"reason": str(error)})
            deadline = asyncio.get_running_loop().time() + 45
            while (self.harness.active_action or self.has_active_programs()) and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(.05)
        if (getattr(self.harness, "episode_terminal", None) and self.harness.active_action is None
                and not self.has_active_programs() and not self.current_unknown_actions()):
            # Native completion is already latched and motion admission closed.
            # An actor interrupt failure must not discard the robot's result.
            if self.session.state == "running":
                try:
                    await asyncio.wait_for(asyncio.to_thread(self.session.close), timeout=45)
                except Exception as error:
                    self.store.event("codex.close_after_native_terminal_failed", {"error_type":type(error).__name__})
            self.status = "stopped"
        self.flush_frame_retention()
        response = dict(request_id=request_id, status=self.status)
        self.control_responses[request_id] = response
        self.store.event("run." + self.status, response)
        return response

    def flush_frame_retention(self, timeout=0):
        """storage.progress_frames='exposed_only': prune the queued actions once nothing moves.

        ``timeout`` (s) bounds the wait for the robot lock (0 in ``stop``,
        which runs on the event loop; 10 in ``close``, which runs in a thread).
        """
        retention = getattr(self.harness, "frame_retention", None)
        if retention is None or self.harness.active_action is not None:
            return None
        try:
            return retention.flush(timeout=timeout)
        except Exception as error:  # storage pruning never changes a run outcome
            self.store.event("storage.frame_retention_failed", {"error_type": type(error).__name__})
            return None

    async def close(self):
        if self.closed: return getattr(self, "cleanup_report", None)
        self.closed=True
        report = self.cleanup_report = {"steps": {}, "errors": [], "robot": None}

        async def cleanup(name, operation):
            try:
                result = await operation()
                report["steps"][name] = "completed"
                return result
            except Exception as error:
                report["steps"][name] = "failed"
                report["errors"].append({"step": name, "error": f"{type(error).__name__}: {error}"})

        await cleanup("motion_admission", lambda: asyncio.to_thread(self.harness.request_stop))
        if self.session.state == "running" or self.harness.active_action or self.has_active_programs():
            await cleanup("stop", lambda: self.stop(new_id("shutdown")))
        # Release the worker before session.close waits for tool-handler threads.
        # Every cleanup step is independent: a broken PTY/policy/model must not
        # bypass the owned simulator's native close and bounded process fallback.
        report["robot"] = await cleanup("robot", lambda: asyncio.to_thread(self.robot.close))
        if self.terminal:
            await cleanup("terminal", self.terminal.close)
        if getattr(self.harness, "action_policy", None) is not None:
            await cleanup("policy", lambda: asyncio.to_thread(self.harness.action_policy.close))
        if getattr(self.harness, "delegate_policy", None) is not None:
            await cleanup("delegate_policy", lambda: asyncio.to_thread(self.harness.delegate_policy.close))
        await cleanup("session", lambda: asyncio.to_thread(self.session.close))
        if getattr(self.harness,"programs",None):
            await cleanup("programs", lambda: asyncio.to_thread(self.harness.programs.close))
        if self.scene_service:
            await cleanup("scene_jobs", self.scene_service.stop_jobs)
            await cleanup("scene_events", lambda: asyncio.to_thread(self.drain_scene_events))
        if self.scene_forwarder:
            self.scene_forwarder.cancel()
            await asyncio.gather(self.scene_forwarder,return_exceptions=True)
        if self.scene_service:
            await cleanup("scene_service", self.scene_service.close)
        if getattr(self, "grasp_memory_store", None) is not None:
            await cleanup("grasp_memory_store", lambda: asyncio.to_thread(self.grasp_memory_store.close))
        if getattr(self.harness, "frame_retention", None) is not None:
            await cleanup("frame_retention", lambda: asyncio.to_thread(self.flush_frame_retention, 10))
        await cleanup("store", lambda: asyncio.to_thread(self.store.close))
        await cleanup("run_lock", lambda: asyncio.to_thread(self.run_lock.close))
        return report

    def require_observer_idle(self):
        if (self.replay or self.starting or self.harness.active_action or (self.session.state == "running" and not getattr(self.harness, "episode_terminal", None))
                or self.current_unknown_actions() or self.has_active_programs()):
            raise ValueError("observer_operation_requires_idle_run")

    @property
    def sequential_trial(self):
        """Whether this benchmark episode is one trial of a sequential trial protocol (RoboCasa
        robocasa.trial_protocol='official_sequential', the robot backend's ``sequential_trial``)."""
        return bool(getattr(getattr(self, "robot", None), "sequential_trial", False))

    def observer_finish_trial(self, cause=None):
        """Observer end of a sequential trial (Harness.finish_trial), after the actor's part ended and before the
        observer evaluation; requires an idle run, like the evaluation."""
        self.require_observer_idle()
        return self.harness.finish_trial(cause)

    def observer_evaluate(self):
        with self.harness.robot_lock:
            self.require_observer_idle()
            return record_evaluation(self.store, self.identity, self.robot.evaluate(final_check=True))

    def observer_video(self):
        with self.harness.robot_lock:
            self.require_observer_idle()
            return record_video(self.store, self.identity, self.robot.save_video())
