"""Static registrations; a new ToolSpec requires no dispatcher edits."""
from copy import deepcopy
from functools import partial

from ...perception.depth.depth_runtime import DEPTH_KINDS, DEPTH_TOOLS
from ...core.observation_policy import DEVELOPMENT_TOOLS, allows_depth, compliance_profile, has_calibration
from . import handlers
from .definitions import public_definitions
from .output_contracts import CONTRACTS, ENVELOPE, UNCONSTRAINED
from .registry import ToolRegistry, ToolSpec


# Retired tool names remain valid disabled_tools entries so archived configurations still launch.
CONFIG_TOOL_NAMES = frozenset({
    'depth_move', 'grasp_memory', 'grasp_plan', 'manipulation_run', 'operation_verify', 'robot_execute_ee',
    'robot_execute_plan', 'robot_execute_queue', 'robot_gripper', 'robot_inspect_trajectory',
    'robot_move_dual_grasp', 'robot_move_ee', 'robot_move_grasp', 'robot_preview_cost', 'robot_preview_motion',
    'scene_capabilities', 'scene_job_status', 'scene_query', 'scene_snapshot', 'scene_update', 'skill_run',
})


def unavailable(name, runtime, args):
    profile = runtime.observation_profile
    if name in DEVELOPMENT_TOOLS | {'robot_contact_overlay', 'robot_action'} and not has_calibration(profile):
        return 'tool_unavailable_without_permitted_calibration'
    depth_query = name == 'depth_query' or (name == 'geometry_query' and args.get('request', {}).get('kind') in DEPTH_KINDS)
    if name in DEPTH_TOOLS or depth_query:
        if not allows_depth(profile):
            return 'depth_not_enabled_for_run'
        if depth_query and 'depth_query' in runtime.disabled_tools:
            return 'tool_disabled_by_config:depth_query'
    if name == 'robot_action':
        capability = (runtime.capabilities or {}).get('unified_action', {})
        if capability.get('available') is False or runtime.features.motion_execution_mode != 'resampled':
            return 'unified_action_unavailable_for_backend'
    if name == 'robot_wait' and not runtime.enable_wait:
        return 'bounded_wait_not_enabled_for_run'
    if name == 'vision_compare' and not runtime.vision_compare:
        return 'vision_compare_not_enabled_for_run'
    if name in {'vision_review', 'operation_verify'} and not runtime.visual_review:
        return 'visual_review_not_enabled_for_run'
    if name == 'vision_review' and args.get('evidence_mode') == 'operation' and 'operation_verify' in runtime.disabled_tools:
        return 'tool_disabled_by_config:operation_verify'
    if name == 'robot_policy_step' and not runtime.policy:
        return 'policy_not_enabled_for_run'
    if name == 'robot_policy_delegate' and not runtime.delegate_policy:
        return 'wall_oss_not_enabled_for_run'
    if name in {'program_run', 'program_status'} and not runtime.programs:
        return 'program_runner_not_started'
    return None


def action_effect(args):
    mode = args.get('mode', 'preview')
    if mode == 'preview' and args.get('auto_execute_if_clean'):
        return 'physical'
    return {'preview': 'plan', 'inspect': 'read', 'execute': 'physical', 'direct': 'physical', 'execute_if_clean': 'physical'}[mode]


def memory_effect(args):
    request = args.get('request', {})
    if request.get('kind') in {'help', 'query'}:
        return 'read'
    return 'shared_memory' if request.get('scope') == 'shared' else 'record'


def plan_effect(args):
    return 'read' if args.get('operation') == 'read' else 'record'


def geometry_effect(args):
    return 'record' if args.get('request', {}).get('kind') in {'register_target', 'refresh_target', 'forget_target', 'grasp_candidates', 'place_candidates'} else 'read'


# Request-dependent ToolSpec.parallel classifiers (moved verbatim from the former
# codex.py name allowlist). True = mutates no Harness/world state for this request.
def geometry_parallel(args):
    # Only an explicit commit_scene (top level or inside request) is ordered.
    request = args.get('request')
    commit = args.get('commit_scene') or (isinstance(request, dict) and request.get('commit_scene'))
    return not commit


def depth_parallel(args):
    # RGB-D kinds (measurements, candidates, target handles) are ordered.
    request = args.get('request')
    return isinstance(request, dict) and request.get('kind') not in DEPTH_KINDS


def observe_parallel(args):
    # Re-cropping a saved observation captures nothing; a fresh capture replaces harness.latest.
    return args.get('observation_id') is not None and args.get('crop') is not None


def plan_parallel(args):
    return args.get('operation') == 'read'


def memory_parallel(args):
    request = args.get('request')
    return isinstance(request, dict) and request.get('kind') in {'help', 'query'}


def _bind(handler, runtime):
    def invoke(context, arguments, correlation):
        if runtime is None:
            raise ValueError('builtin_tool_runtime_not_bound')
        return handler(runtime, arguments, correlation)
    return invoke


def output_schemas(name):
    # Field contracts describe typed results; they are not a second robot/job
    # state machine. Owners still validate observations, plans and receipts.
    if name in UNCONSTRAINED:
        return dict(data=dict(description='Compatibility: ' + UNCONSTRAINED[name] + '; only JSON serialization is required.'))
    if name in CONTRACTS:
        return deepcopy(CONTRACTS[name])
    return dict(data=deepcopy(ENVELOPE))


def create_registry(extra_specs=(), *, runtime=None):
    from ...perception.external.vggt_height import mode as vggt_height_mode
    from ...perception.external.object_table import enabled as object_table_enabled
    from ...perception.external.scene3d import enabled as scene3d_enabled
    from ...perception.external.obs3d import flags as obs3d_flags, action_overlay as obs3d_action_overlay
    from ...perception.external.pose_skill import enabled as pose_skill_enabled
    selected, object_table, scene3d = vggt_height_mode(runtime), object_table_enabled(runtime), scene3d_enabled(runtime)
    observe3d = obs3d_flags(runtime)
    if any(observe3d):
        observe3d = (*observe3d, obs3d_action_overlay(runtime))
    pose_skill = pose_skill_enabled(runtime)
    config = getattr(runtime, 'config', None)
    # backend.environment='robocoliseum' selects the RoboColiseum contracts. They also build from a bare Config (the
    # gateway cli.py disabled_tools check passes one), so the backend is read from runtime.config or the runtime itself.
    backend_config = getattr(runtime, 'config', runtime)
    environment = getattr(getattr(backend_config, 'backend', None), 'environment', None)
    robocoliseum = environment == 'robocoliseum'
    # Robots that report their own calibrated frames get the per-robot-frame geometry/depth texts.
    from ...robot.backends.factory import per_robot_frames as backend_per_robot_frames
    per_robot_frames = backend_per_robot_frames(environment)
    # Under a compliance profile operation memory is the episode's own (no memory across episodes).
    episode_memory = compliance_profile(config) is not None
    if hasattr(config, 'wall_oss'):
        from ...cortex.context.delegation_gate import monitor_steps, published_budget
        gate, budget = config.wall_oss.gate, published_budget(config.wall_oss)
        monitor = (monitor_steps(config.wall_oss), config.wall_oss.monitor_takeover_consecutive,
                   config.wall_oss.call_budget_fraction)
    else:
        gate, budget, monitor = 'none', 400, (64, 1, 0.8)
    definitions = {item['name']: item for item in (public_definitions(vggt_height=selected or False, object_table=object_table,
                                                                      scene3d=scene3d, observe3d=observe3d,
                                                                      pose_skill=pose_skill, wall_oss_gate=gate,
                                                                      wall_oss_call_budget=budget, wall_oss_monitor=monitor,
                                                                      episode_memory=episode_memory,
                                                                      per_robot_frames=per_robot_frames)
                   if (selected or object_table or scene3d or any(observe3d))
                   else public_definitions(pose_skill=pose_skill, wall_oss_gate=gate, wall_oss_call_budget=budget,
                                           wall_oss_monitor=monitor, episode_memory=episode_memory,
                                           per_robot_frames=per_robot_frames))}
    effects = dict(robot_action=action_effect, robot_wait='physical', robot_policy_step='physical',
        robot_policy_delegate='physical',
        program_run='physical', task_plan=plan_effect, operation_memory=memory_effect,
        history_annotate_action='record', depth_query=geometry_effect, geometry_query=geometry_effect)
    parallel = dict(geometry_query=geometry_parallel, depth_query=depth_parallel, robot_observe=observe_parallel,
        task_plan=plan_parallel, operation_memory=memory_parallel, robot_information=True,
        robot_contact_overlay=True, robot_action_status=True, robot_capabilities=True, history_list_actions=True,
        history_view_observation=True, history_read_trace=True, program_status=True, vision_compare=True,
        pose_plan=True)
    extra_specs = tuple(extra_specs)
    # The selected backend's own implementations of built-in names, bound to this runtime (RoboColiseum: its native
    # robot_action); each declares ToolSpec.replaces_builtin. tool_specs plugins (RoboCasa's robot_action) are bound
    # by their caller.
    backend_specs = _robocoliseum_replacements(runtime) if robocoliseum else ()
    if any(spec.replaces_builtin is not True for spec in backend_specs):
        raise ValueError('backend_tool_must_replace_builtin')
    # A spec declaring ToolSpec.replaces_builtin takes over that built-in's name; the built-in is not registered. A
    # backend implementation keeps the built-in's catalog position; a tool_specs plugin registers in its own
    # tool_specs position, after the built-ins.
    in_place = {spec.name: spec for spec in backend_specs}
    replaced = {spec.name for spec in (*backend_specs, *extra_specs) if getattr(spec, 'replaces_builtin', False) is True}
    if replaced - definitions.keys():
        raise ValueError('replaces_unknown_builtin:' + ','.join(sorted(replaced - definitions.keys())))
    specs = []
    for name, definition in definitions.items():
        if name in replaced:
            if name in in_place:
                specs.append(in_place[name])
            continue
        if robocoliseum:
            definition = _robocoliseum_definition(name, definition, backend_config)
        roles = {'actor', 'program', 'trusted_legacy'}
        if name in {'program_run', 'program_status', 'robot_policy_step', 'robot_policy_delegate'}:
            roles.remove('program')
        legacy_schema = None
        if name == 'task_plan':
            # These trusted adapters already provide their historical field diagnostics.
            legacy_schema = {'type': 'object'}
        specs.append(ToolSpec(definition, _bind(getattr(handlers, name), runtime), frozenset(roles),
            effects.get(name, 'read'), partial(unavailable, name), legacy_schema,
            api_version='1.1' if name == 'robot_action' else '1.0',
            output_schemas=output_schemas(name), parallel=parallel.get(name, False)))
    if robocoliseum:
        specs = _robocoliseum_specs(specs, runtime, backend_config)
    return ToolRegistry([*specs, *extra_specs])


def _robocoliseum_replacements(runtime):
    """backend.environment='robocoliseum': its implementation of the built-in robot_action (native G2 commands)."""
    from ..actions.robocoliseum import make_tool
    return (make_tool(runtime),)


def _robocoliseum_definition(name, definition, config):
    """backend.environment='robocoliseum': the G2 contract of a built-in declaration it keeps."""
    if name == 'robot_wait':
        from ...robot.backends.robocoliseum.wait_contract import wait_definition
        definition = wait_definition(config)
    if name == 'robot_information':
        definition = deepcopy(definition)
        definition['inputSchema']['properties']['section']['enum'] = ['default', 'kinematics', 'control', 'all', 'calibration']
        definition['inputSchema']['properties'].pop('resource_id', None)
        definition['inputSchema']['examples'] = [{}, {'section': 'calibration'}, {'section': 'kinematics'}]
        definition['description'] = ('Read G2 robot-only kinematics and native command conventions without moving. '
            'default supplies the IK URDF and interface conventions; kinematics supplies its parsed joint tree; '
            'control supplies units and solver objective; all repeats the full reference. calibration reads the latest '
            'formal camera calibration, preserving unavailable cameras. This IK-only URDF does not provide calibrated '
            'gripper/scoop contact offsets or task-object collision geometry. Omit robot_id for the current robot.')
    if any(getattr(config.robocoliseum, key, False) for key in ('tcp_contract', 'urdf_on_request', 'geometry_contract')):
        from ...robot.backends.robocoliseum.base_contract import rewrite_definition
        definition = rewrite_definition(name, definition, config)
    return definition


def _robocoliseum_specs(specs, runtime, config):
    """backend.environment='robocoliseum': the tools it publishes after the built-ins, in this order."""
    from ...perception.depth.segmented_surface import make_tool
    specs = [spec for spec in specs if spec.definition['name'] != 'object_table']
    specs.append(make_tool(runtime))
    rc = getattr(config, 'robocoliseum', None)
    if getattr(rc, 'contact_geometry', 'off') != 'off':
        from ...robot.backends.robocoliseum.contact_geometry import adjust_specs  # robocoliseum.contact_geometry
        specs = adjust_specs(specs, runtime)
    if getattr(rc, 'stage_clock', False):  # robocoliseum.stage_clock: stage_mark tool
        specs.append(_stage_mark_spec(runtime, rc))
    if getattr(rc, 'insert_primitive', False):  # robocoliseum.insert_primitive: robot_insert tool
        from ..actions.robocoliseum_insert import make_tool as make_insert_tool
        specs.append(make_insert_tool(runtime))
    if getattr(rc, 'pour_primitive', False):  # robocoliseum.pour_primitive: robocoliseum_pour tool
        from ..actions.robocoliseum_pour import make_tool as make_pour_tool
        specs.append(make_pour_tool(runtime))
    if getattr(rc, 'chassis_control', False):  # robocoliseum.chassis_control: robot_base_move tool (wbc robot)
        from ..actions.robocoliseum_base_move import make_tool as make_base_move_tool
        specs.append(make_base_move_tool(runtime))
    return specs


def _stage_mark_spec(runtime, rc):
    from ...core.tool_output import ToolOutput
    from ...robot.backends.robocoliseum.stage_clock import tool_definition

    def invoke(context, arguments, correlation):
        mark = getattr(runtime, 'stage_mark', None)
        if not callable(mark):
            raise ValueError('stage_mark_requires_stage_clock_harness')
        return ToolOutput(mark(arguments, correlation), projection='owner_record').response()
    return ToolSpec(tool_definition(rc.stage_step_limits), invoke, frozenset({'actor', 'program', 'trusted_legacy'}),
                    'record', output_schemas=dict(data=deepcopy(ENVELOPE)))
