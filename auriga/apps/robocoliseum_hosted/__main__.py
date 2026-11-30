"""Hosted mode CLI: ``agent`` (one tunnel agent) and ``check`` (render every served robot, start nothing)."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal
import sys

from .embodiments import DEFAULT_WBC_EMBODIMENT, EMBODIMENTS, WBC_EMBODIMENTS
from .episode import Settings


def _settings(args):
    task_map = json.loads(Path(args.task_map).read_text()) if args.task_map else {}
    if not isinstance(task_map, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in task_map.items()):
        raise SystemExit("--task-map must be a JSON object of request task_name -> Auriga run.task")
    return Settings(
        base_config=Path(args.config).expanduser().resolve(),
        profiles=Path(args.profiles).expanduser().resolve() if args.profiles else None, native_root=Path(args.native_root).expanduser().resolve(),
        runs_root=Path(args.runs_root).expanduser().resolve(), slot=args.slot, gpu=args.gpu, port=args.port,
        port_span=args.port_span, wbc_embodiment=args.wbc_embodiment,
        enabled=tuple(args.embodiment) if args.embodiment else None,
        answer_budget_s=args.answer_budget_s, download_reserve_s=args.download_reserve_s,
        native_download_reserve_s=args.native_download_reserve_s,
        hard_grace_s=args.hard_grace_s, downlink_mbps=args.downlink_mbps, capture_clock=args.capture_clock,
        sim_stamp_deadline=args.sim_stamp_deadline, stale_frame_hold=args.stale_frame_hold,
        sim_stamp_margin_s=args.sim_stamp_margin_s, frame_late_s=args.frame_late_s,
        startup_timeout_s=args.startup_timeout_s, exit_grace_s=args.exit_grace_s,
        previous_exit_wait_s=args.previous_exit_wait_s,
        endpoint_env=args.endpoint_env, api_key_env=args.api_key_env, task_map=task_map,
        require_submission_compliance=not args.allow_noncompliant_config,
        host_file_guard=args.host_file_guard,
        host_guard_paths=tuple(str(Path(path).expanduser().resolve()) for path in args.host_guard_path or ()),
        allow_unsandboxed_actor=args.allow_unsandboxed_actor,
        route_probe_interval_s=args.route_probe_interval_s, route_probe_down_interval_s=args.route_probe_down_interval_s,
        route_probe_failures=args.route_probe_failures, route_probe_timeout_s=args.route_probe_timeout_s,
        pause_on_route_down=args.pause_on_route_down, route_down_pause_s=args.route_down_pause_s,
        route_episode_ok_window_s=args.route_episode_ok_window_s,
        replay_export=args.replay_export, replay_thumbnails=args.replay_thumbnails,
        replay_timeout_s=args.replay_timeout_s, model_route=args.model_route,
        failover_routes=tuple(":".join(entry[:3]) for entry in _failover(args)),
        route_failover_failures=args.route_failover_failures, route_failover_probe_s=args.route_failover_probe_s,
        route_probe_rate_limit_failures=args.route_probe_429_down,
        mujoco_timeout_s_per_row=args.mujoco_timeout_s_per_row, newton_first_stage=args.newton_first_stage,
        wuji_hand_preset=args.wuji_hand_preset, dex_guidance=args.dex_guidance, dex_persist=args.dex_persist,
        transport_recovery_max_episode_delay_s=(None if args.transport_recovery_max_episode_delay_s < 0
                                                else args.transport_recovery_max_episode_delay_s))


def _failover(args):
    """--failover-route values as [label, ENDPOINT_ENV, API_KEY_ENV, KEY_FILE or None]."""
    result = []
    for value in args.failover_route or ():
        parts = value.split(":", 3)
        if len(parts) not in (3, 4) or not all(parts[:3]):
            raise SystemExit("--failover-route must be LABEL:ENDPOINT_ENV:API_KEY_ENV[:KEY_FILE]")
        result.append(parts[:3] + [parts[3] if len(parts) == 4 else None])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("agent", "check"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="Auriga base config JSON (e.g. configs/robocoliseum-submission-s2.json)")
        p.add_argument("--profiles", help="per-robot overlays merged over the config's robocoliseum section "
                       "(configs/robocoliseum-submission-s2-profiles.json; needed with the submission config)")
        p.add_argument("--native-root", required=True, help="Genie Sim checkout (IK-SDK, robot_cfg, config/*.yaml)")
        p.add_argument("--runs-root", required=True, help="Session run directories: <runs-root>/<slot>/<seq>-<utc>-<session>/")
        p.add_argument("--slot", default="auriga_0", help="Agent slot; names the persisted agent_id file")
        p.add_argument("--gpu", type=int, default=0, help="Host GPU index of the episode process")
        p.add_argument("--port", type=int, default=47900, help="First loopback CoRobot port of this agent")
        p.add_argument("--port-span", type=int, default=20, help="Ports tried per session: [port, port+span)")
        p.add_argument("--wbc-embodiment", choices=WBC_EMBODIMENTS, default=DEFAULT_WBC_EMBODIMENT,
                       help="wbc robot overlay: with base control (default) or arms only (g2_crsb_90d_wbc: the "
                       "model is told the base cannot move)")
        p.add_argument("--mujoco-timeout-s-per-row", type=float, default=None,
                       help="dex lever (default off: the profile's 1.0 s): robocoliseum.timeout_s_per_row of the MuJoCo "
                       "Rubik episodes (0.5..10; e.g. 2.5). Online, Rubik episodes ended right after the one chunk that "
                       "ran slower than 1.0 s per row, past its rows x 1.0 s timeout")
        p.add_argument("--newton-first-stage", action="store_true",
                       help="dex lever (default off: the profile's hold-only policy): serve the Newton wok robot with "
                       "the first-stage policy: episodes launch with robocoliseum.first_segment_only, a closed hand's "
                       "arm moves at most 0.02 rad per row, and once the episode ends its work the robot is held "
                       "still at its last commanded rows until the layout ends")
        p.add_argument("--wuji-hand-preset", choices=("power", "pinch"), default=None,
                       help="dex lever (default off: the profile's 'power'): robocoliseum.hand_synergy_preset of the "
                       "Wuji robots; the robot note then states that synergy's contact point")
        p.add_argument("--dex-guidance", action="store_true",
                       help="dex lever (default off): the Wuji robots get one generic paragraph, the handling "
                       "preferences (robocoliseum.s2_handling_guidance v1; Isaac, MuJoCo, Newton) or the cloth "
                       "preferences (s2_cloth_guidance v1; libuipc)")
        p.add_argument("--dex-persist", action="store_true",
                       help="dex lever (default off): features.persist_until_terminal v1 on the Wuji robots only")
        p.add_argument("--embodiment", action="append", choices=sorted(EMBODIMENTS),
                       help="Serve only these robots (repeatable); others get refusal holds. Default: all")
        p.add_argument("--answer-budget-s", type=float, default=85., help="s after a frame arrived: ask for the keepalive hold")
        p.add_argument("--download-reserve-s", type=float, default=35.,
                       help="s of the reply limit kept for the frame download (main Isaac, ~6.5 MB with depth)")
        p.add_argument("--native-download-reserve-s", type=float, default=15.,
                       help="the same for native runtimes without depth (Newton, libuipc, MuJoCo Rubik)")
        p.add_argument("--hard-grace-s", type=float, default=8., help="s after the keepalive request before the relay's own hold")
        p.add_argument("--downlink-mbps", type=float, default=None, help="optional: subtract frame_bytes*8/downlink from the budget")
        p.add_argument("--capture-clock", action="store_true",
                       help="optional: subtract wall now - params.timestamps.states (needs synchronized clocks)")
        p.add_argument("--sim-stamp-deadline", action=argparse.BooleanOptionalAction, default=True,
                       help="move the keepalive request earlier when the simulator's stamp (params.timestamps.states) "
                       "leaves less than the static budget before its 120 s limit; the relay's own hold keeps "
                       "--hard-grace-s after it, so no deadline is later than the static one. Needs NTP-synchronized "
                       "clocks; a missing, future, implausible or skewed stamp is ignored, and a delay too large to "
                       "meet (or a resend with its first stamp) keeps the static deadlines (default on)")
        p.add_argument("--stale-frame-hold", action=argparse.BooleanOptionalAction, default=False,
                       help="opt-in: a frame whose stamp is already older than the reply limit gets the relay's hold at "
                       "once: no model call, no episode launch. Unverified that the simulator has given up on such a "
                       "frame (a resend keeps its first stamp; the main Isaac client may wait without a timeout)")
        p.add_argument("--sim-stamp-margin-s", type=float, default=5.,
                       help="s kept before the simulator's limit for the reply's own upload (with --sim-stamp-deadline)")
        p.add_argument("--frame-late-s", type=float, default=20.,
                       help="log FRAME_LATE (rate-limited) when a frame arrives more than this many s after the "
                       "simulator stamped it (0: off; the delays are recorded either way)")
        p.add_argument("--startup-timeout-s", type=float, default=180., help="s for an episode process to listen")
        p.add_argument("--exit-grace-s", type=float, default=60., help="s an episode process may take to exit after close")
        p.add_argument("--previous-exit-wait-s", type=float, default=120.,
                       help="s a new episode waits for the previous episode process of this agent to exit")
        p.add_argument("--allow-noncompliant-config", action="store_true",
                       help="check only (refused by agent): do not require robocoliseum.submission_compliance=true")
        p.add_argument("--host-file-guard", action="store_true",
                       help="run the actor unsandboxed behind robocoliseum.submission_host_guard: every launch is "
                            "refused unless no benchmark evaluator/task file or private Auriga source is readable "
                            "(use a stripped --native-root and a tree from scripts/rc2_submission_tree.py; recorded)")
        p.add_argument("--host-guard-path", action="append",
                       help="with --host-file-guard: a further path that must be unreadable (Genie checkouts, asset "
                            "releases, run archives outside the discovery anchors); repeatable")
        p.add_argument("--allow-unsandboxed-actor", action="store_true",
                       help="check only (refused by agent): render the actor unsandboxed with the "
                            "robocoliseum.submission_allow_unsandboxed_actor waiver; also required when the base "
                            "config already sets that waiver")
        p.add_argument("--endpoint-env", help="model route from the environment: base URL variable name")
        p.add_argument("--api-key-env", help="model route from the environment: API key variable name")
        p.add_argument("--task-map", help="JSON object: request task_name -> Auriga run.task (overrides the preset index)")
        p.add_argument("--transport-recovery-max-episode-delay-s", type=float, default=900.,
                       help="cap of model.transport_recovery.max_episode_delay_s in each episode (s; the base value "
                       "when lower; -1 keeps the base value): total cooldown an episode spends resending a failed "
                       "model request while its frames get keepalive holds")
        # Agent-only (accepted by check too, so one flag list serves both).
        p.add_argument("--official-scripts",
                       help="agent: challenge-route-inference/scripts directory (tunnel_client.py, agent_identity.py, common.py)")
        p.add_argument("--state-file", help="agent: per-job state file (JOB_UUID, JOB_TOKEN, TUNNEL_ENDPOINT); mode 0600")
        p.add_argument("--gateway-url", help="agent: tunnel endpoint; default TUNNEL_ENDPOINT from the state file")
        p.add_argument("--state-dir", help="agent: agent_id directory (default SIMUBOTIX_STATE_DIR or ~/.simubotix)")
        p.add_argument("--api-base", help="agent: optional read-only job check against this platform API before dialing")
        p.add_argument("--api-key-file", help="agent: file (mode 0600) holding the model key for --api-key-env, so no "
                       "shell or launcher environment holds it; closed (mode 0) while the agent runs with "
                       "--host-file-guard")
        p.add_argument("--route-probe-interval-s", type=float, default=300.,
                       help="agent: s between probes of the episodes' model and effort on --endpoint-env while the "
                       "route is up (0: no probe, no breaker)")
        p.add_argument("--route-probe-down-interval-s", type=float, default=60.,
                       help="agent: s between probes after a failed probe, while the route is down, and at most "
                       "this often after an episode report")
        p.add_argument("--route-probe-failures", type=int, default=2,
                       help="agent: consecutive failed probes that mark the route down (one after an episode report)")
        p.add_argument("--route-probe-timeout-s", type=float, default=90., help="agent: s one probe may take")
        p.add_argument("--pause-on-route-down", action=argparse.BooleanOptionalAction, default=True,
                       help="agent: exit with code 3 once the route has been down for --route-down-pause-s, so the "
                       "job pauses instead of spending cases (default on)")
        p.add_argument("--route-down-pause-s", type=float, default=900.,
                       help="agent: s the route may stay down before --pause-on-route-down exits (default 900, the "
                       "episodes' transport-recovery cap)")
        p.add_argument("--route-episode-ok-window-s", type=float, default=600.,
                       help="agent: a model call the running episode completed within this many s keeps the breaker "
                       "closed and the agent connected whatever the probe says")
        p.add_argument("--replay-export", metavar="URL",
                       help="agent: post each finished episode's replay package (request states, exact replies, "
                       "outcome; no images) to this host-side write-only collector: unix:///replay/collector.sock "
                       "(a dedicated mounted directory, sealed with --host-file-guard) or http://127.0.0.1:<port>. "
                       "Default off; an export failure never affects an episode")
        p.add_argument("--replay-thumbnails", choices=("off", "first", "all"), default="off",
                       help="agent: small JPEG thumbnails of the colour cameras in the package (default off; "
                       "'first' lets the replayer identify the instance)")
        p.add_argument("--model-route", help="label of the model route (primary, muze, micu ...): recorded per agent, "
                       "session, episode and replay package; the entry point sets it from AURIGA_MODEL_ROUTE")
        p.add_argument("--failover-route", action="append", metavar="LABEL:ENDPOINT_ENV:API_KEY_ENV[:KEY_FILE]",
                       help="in-episode model-route failover (repeatable, in order; default none: off): an alternate "
                       "route after the episodes' own; after --route-failover-failures consecutive failed model "
                       "attempts an episode resends to the next route inside the same call, probes its own route "
                       "every --route-failover-probe-s and switches back. KEY_FILE (agent, mode 0600) holds that "
                       "route's key like --api-key-file. With failover a down route never holds launches or pauses")
        p.add_argument("--route-failover-failures", type=int, default=2,
                       help="consecutive failed model attempts on the current route that switch an episode's route")
        p.add_argument("--route-failover-probe-s", type=float, default=600.,
                       help="s between an episode's probes of its own route while it runs on an alternate")
        p.add_argument("--route-probe-429-down", type=int, default=0, metavar="N",
                       help="agent: N consecutive HTTP 429 probes count as a failed probe (0, default: 429 stays "
                       "inconclusive)")
        p.add_argument("--replay-timeout-s", type=float, default=20.,
                       help="agent: s one replay upload may take from its connect to the collector's answer (it runs "
                       "in its own thread; the connect itself is bounded by 5 s and the next episode waits only for "
                       "that)")
    args = parser.parse_args(argv)
    if args.action == "agent" and not (args.official_scripts and args.state_file):
        parser.error("agent requires --official-scripts and --state-file")
    if args.action == "agent" and (args.allow_noncompliant_config or args.allow_unsandboxed_actor):
        # A platform job never runs a non-compliant or waived episode; the waivers serve `check` and the offline
        # mock-gateway tests (agent.run refuses them for any non-loopback tunnel endpoint as well).
        parser.error("agent refuses --allow-noncompliant-config and --allow-unsandboxed-actor (check only)")
    if args.api_key_file and args.action != "agent":
        parser.error("--api-key-file is an agent option")
    if args.action != "agent" and any(entry[3] for entry in _failover(args)):
        parser.error("--failover-route KEY_FILE is an agent option")
    if args.host_file_guard:
        # Before any credential is used: other processes of this user cannot read this one's environment.
        from auriga.core.credential_environment import protect_process
        protect_process()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = _settings(args)
    if args.action == "check":
        from .session import HostedBackend
        print(json.dumps(HostedBackend(settings).check(), indent=1))
        return 0

    def interrupted(signum, frame):
        raise KeyboardInterrupt("signal_" + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    from .agent import run
    return run(settings, official_dir=args.official_scripts, state_file=args.state_file,
               gateway_url=args.gateway_url, state_dir=args.state_dir, api_base=args.api_base,
               api_key_file=args.api_key_file,
               failover_key_files=tuple((entry[2], entry[3]) for entry in _failover(args) if entry[3]))


if __name__ == "__main__":
    sys.exit(main())
