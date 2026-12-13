"""Gripper events on StellarVLA-Atom's predicted rows (wall_oss.atom_level_updates = gripper, gate atom_l1_v1).

Atom's Atom Task (L1) labels were cut per arm where that arm's gripper closes or opens, and the label text switched at
that frame. A call that carries several motions of one step therefore switches to the next motion when the grippers of
the current motion have made and settled the changes the actor declared for it, before the policy continues under the
old text.

Each motion declares per arm the change that ends that arm's part (``left_arm_ends_on`` / ``right_arm_ends_on``:
``close``, ``open`` or ``none``). An event is a transition INTO the declared state; a gripper already in that state at
the motion start has to leave it first. Transitions in the other direction, transitions of an arm declared ``none`` and
further transitions of an arm whose event has fired do not end the motion; the state still follows them and they are
listed as ignored events. The motion ends once every arm declared ``close`` or ``open`` has completed both phases
below; a motion without a required event never ends here.

Two-phase transition + velocity-plateau settlement:

* Phase 1 (trigger): the commanded gripper (``<side>_ee_joint_state[0]``, ~1.0 open, falling towards 0 when closing)
  enters the target side of the hysteresis band — at most ``CLOSED_AT_MOST`` (0.80) for ``close``, at least
  ``OPEN_AT_LEAST`` (0.90) for ``open`` — and persists for ``PERSIST_ROWS`` (3) consecutive predicted rows (or up to
  the end of the predicted chunk when fewer rows remain).
* Phase 2 (settle): instead of cutting at a fixed 2 rows post-trigger (which cuts mid-close on thin objects whose ramp
  continues down to 0.05-0.35), execution continues until every required arm's commanded velocity plateaus
  (``|g[t] - g[t-1]| <= PLATEAU_EPS`` 0.015 for ``PLATEAU_ROWS`` 3 consecutive rows) OR ``max_close_settle_rows`` (10)
  / ``max_open_settle_rows`` (6) rows have elapsed post-trigger. If a required arm triggers near the end of the chunk
  and is still moving at ``limit - 1``, the full chunk is executed and settlement continues on the next replan chunk.
  With ``settle_within_chunk`` (``wall_oss.atom_l1_settle_within_chunk``) it never continues: the event is confirmed
  at the last executed row of that chunk instead (``settled_by`` ``chunk_end``), and the delegation loop then does not
  defer an unconfirmed close either.
* On ``close``, the delegation loop also verifies post-chunk physical ``robot_state`` jaw aperture (when exposed by the
  backend) before auto-advancing to the next motion (e.g. ``Place``): the jaws must have stopped, either nearly shut
  (aperture <= ``CLOSED_AT_MOST``) or stalled on an object (``verify_physical_close``); after
  ``max_close_settle_rows`` extra rows without confirmation the motion advances anyway and the timeout is recorded.
"""

SIDES = ("left", "right")
CLOSED_AT_MOST = 0.8
OPEN_AT_LEAST = 0.9
INITIAL_SPLIT = 0.85
PERSIST_ROWS = 3

PLATEAU_EPS = 0.015
PLATEAU_ROWS = 3
MAX_CLOSE_SETTLE_ROWS = 10
MAX_OPEN_SETTLE_ROWS = 6

# ARX X5 total jaw opening in metres (sum of both finger joints).
ARX_MAX_OPENING_M = 0.088807166
PHYSICAL_VELOCITY_MAX_M_S = 0.02

# Stalled-jaw confirmation of a close (normalised aperture = total opening / ARX_MAX_OPENING_M; see
# verify_physical_close). Chosen from the actuator, not fitted to one grasp: an unobstructed ARX jaw closes about
# 5 mm per finger per control step (RoboDojo smoke 2026-12-05, hang_mugs l0 left arm: 0.0423 -> 0.0372 -> 0.0160 m per
# finger over 1 and 4 steps), i.e. ~0.11 normalised per step and ~0.34 over PLATEAU_ROWS steps, while a jaw resting on
# an object drifts by at most ~0.01 per 4 steps (finger mismatch and contact creep of 0.2-0.5 mm).
# * STALL_EPS 0.02 (~1.8 mm of total opening): about 6 % of the free travel over the window, so a jaw moving at even a
#   tenth of its free speed exceeds it, and about twice the resting drift.
# * STALL_MIN_STEPS = PLATEAU_ROWS: the window is at least as long as the command-plateau test of the settle phase.
# * STALL_MIN_CLOSURE 0.05 (~4.4 mm, under half a step of free travel, ~5x the drift): the jaw must have closed by this
#   much from the open jaw of the current motion (its largest snapshot aperture since the motion started), so a
#   gripper that has not started moving is never taken for a stalled one.
STALL_EPS = 0.02
STALL_MIN_STEPS = PLATEAU_ROWS
STALL_MIN_CLOSURE = 0.05


def _command(row, side):
    try:
        value = row[side + "_ee_joint_state"][0]
    except (KeyError, IndexError, TypeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def classify(value):
    """'open' or 'closed' for a single command value (start of a call), None when unknown."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return "open" if value >= INITIAL_SPLIT else "closed"


def _beyond(state, value):
    """Whether ``value`` lies on the far side of the band from ``state``."""
    if value is None:
        return False
    return value <= CLOSED_AT_MOST if state == "open" else value >= OPEN_AT_LEAST


def measured_gripper_state(robot_state, side):
    """Extract ``(aperture_normalized, max_jaw_speed_m_s)`` for ``side`` from a ``robot_state`` dict.

    Returns ``(None, None)`` when the backend does not expose measured jaw opening.
    """
    arms = (robot_state or {}).get("arms") or {}
    gripper = (arms.get(side) or {}).get("gripper") or {}
    aperture = None
    raw_norm = gripper.get("measured_normalized")
    if isinstance(raw_norm, (int, float)) and not isinstance(raw_norm, bool):
        aperture = float(raw_norm)
    elif isinstance(gripper.get("opening_m"), (int, float)) and not isinstance(gripper.get("opening_m"), bool):
        aperture = float(gripper["opening_m"]) / ARX_MAX_OPENING_M
    else:
        pos = gripper.get("position_m")
        if isinstance(pos, (list, tuple)) and pos and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in pos
        ):
            aperture = sum(abs(float(x)) for x in pos) / ARX_MAX_OPENING_M
    speed = None
    vel = gripper.get("velocity_m_s")
    if isinstance(vel, (list, tuple)) and vel and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in vel
    ):
        speed = max(abs(float(x)) for x in vel)
    elif isinstance(vel, (int, float)) and not isinstance(vel, bool):
        speed = abs(float(vel))
    return aperture, speed


def stall_measurement(samples, policy_step, aperture, motion_start_step=None):
    """How far the jaw moved over the last ``STALL_MIN_STEPS``+ executed steps and how far it has closed from the open
    jaw of the current motion.

    ``samples``: ``(policy_step, aperture)`` snapshots of one arm, oldest first (post-chunk ``robot_state``, plus the
    call start); ``aperture`` is the current one at ``policy_step``. The window starts at the latest snapshot at least
    ``STALL_MIN_STEPS`` steps earlier; the reference is the largest aperture among the snapshots since
    ``motion_start_step`` (the snapshot at the motion start included; every snapshot when it is None, the latest one
    before it when the motion has none). Returns None when no snapshot is old enough.
    """
    samples = [(step, value) for step, value in samples or () if step < policy_step]
    earlier = [(step, value) for step, value in samples if step <= policy_step - STALL_MIN_STEPS]
    if aperture is None or not earlier:
        return None
    since_step, since = earlier[-1]
    motion = [(step, value) for step, value in samples if motion_start_step is None or step >= motion_start_step]
    reference_step, reference = max(motion or samples[-1:], key=lambda sample: sample[1])
    change, closed_by = abs(aperture - since), reference - aperture
    return dict(change=round(change, 5), over_steps=policy_step - since_step, since_policy_step=since_step,
                closed_by=round(closed_by, 5), reference_aperture=round(reference, 5),
                reference_policy_step=reference_step,
                stalled=change <= STALL_EPS and closed_by >= STALL_MIN_CLOSURE)


def verify_physical_close(robot_state, arm_events, *, history=None, policy_step=None, motion_start_step=None,
                          waited_rows=0, max_wait_rows=None):
    """Verify post-chunk physical ``robot_state`` confirms every closed arm has physically closed & stopped.

    Returns ``(confirmed: bool, details: dict)``; ``details[arm]`` holds the aperture, the stall measurement and
    ``confirmed_by`` (``closed_at_most`` | ``stalled`` | ``unmeasured`` | ``timeout``) or the ``reason`` it is not
    confirmed. When the backend exposes neither ``measured_normalized`` nor ``position_m`` for an arm, that arm is
    treated as unmeasured (confirmed=True) so minimal test fixtures pass.

    ``history`` ({arm: [(policy_step, aperture), ...]}) and ``policy_step`` enable the stall clause;
    ``motion_start_step`` (the policy step at which the current motion began) bounds the snapshots that give the open
    jaw the closure is measured from. ``waited_rows`` (rows executed since the first unconfirmed check of this close)
    and ``max_wait_rows`` bound the waiting.
    """
    # Fix (2026-12-05 smoke, Auriga abbb13b, organize_table layout 1, left arm grasping the alarm clock): the check
    # demanded aperture <= CLOSED_AT_MOST (0.80) only. With the command at 0.68-0.70 the measured aperture was 0.877 /
    # 0.877 / 0.866 / 0.862 at policy steps 90 / 94 / 98 / 102: four jaw_still_open deferrals in 4-row re-plans (16 extra
    # steps) while the fingers stood still at ~0.0385 m (the actuator closes freely ~0.02 m in 4 steps); it was confirmed
    # only when the aperture touched ~0.80, and the clock then slipped during transport. Any object wider than ~7 cm
    # (0.8 x 88.8 mm) could never be confirmed. The check is meant to hold the next motion while the jaws still travel
    # after the command plateaued, so it now also accepts stalled jaws (no motion over >= STALL_MIN_STEPS steps after a
    # clear closure, constants above): the clock is confirmed at step 94; the three narrow closes of the same run
    # (commands 0.095 / 0.185 / 0.52) stay confirmed at once by the first clause. Waiting is bounded by the caller.
    # Reference of the closure margin (2026-12-05 smoke, Auriga 0c08a93, same task and layout): the margin was measured
    # from the latest snapshot at or before the close trigger. There the jaw closed from 0.991 onto the clock while the
    # command was still falling towards 0.80 and rested at aperture ~0.885 (fingers ~0.039 + 0.039 m) from the step
    # after the trigger on; the trigger snapshot (step 80) had caught it at 0.920, so the closure since the trigger was
    # 0.035, under STALL_MIN_CLOSURE, while the jaw stood still for 16 steps under a slowly ramping command (0.727 ->
    # 0.700 over ~28 steps). The stall clause never held: three deferrals (steps 85 / 89 / 93), confirmed by timeout at
    # 97. How much of the travel falls before the trigger depends on the command ramp and the chunk boundaries, not on
    # the grasp. The margin only tells a jaw stopped on an object from a jaw that has not started moving, so it is now
    # measured from the open jaw of this motion, the largest snapshot aperture since the motion began: the clock is then
    # confirmed as stalled at step 89 (closure 0.106), the first run's clock still at step 94, and a gripper that never
    # moved still shows ~0 closure and is not confirmed by the stall clause.
    history = history or {}
    details = {}
    confirmed = True
    for item in arm_events:
        if item.get("gripper") != "closed":
            continue
        side = item["arm"]
        aperture, speed = measured_gripper_state(robot_state, side)
        arm_info = dict(aperture_normalized=aperture, speed_m_s=speed)
        stall = (stall_measurement(history.get(side), policy_step, aperture, motion_start_step)
                 if policy_step is not None else None)
        if stall is not None:
            arm_info["stall"] = stall
        if aperture is not None and aperture > CLOSED_AT_MOST and not (stall or {}).get("stalled"):
            arm_info["reason"] = "jaw_still_open"
            confirmed = False
        elif speed is not None and speed > PHYSICAL_VELOCITY_MAX_M_S:
            arm_info["reason"] = "jaw_still_moving"
            confirmed = False
        else:
            arm_info["confirmed_by"] = ("unmeasured" if aperture is None else
                                        "closed_at_most" if aperture <= CLOSED_AT_MOST else "stalled")
        details[side] = arm_info
    if max_wait_rows is not None:
        timed_out = not confirmed and waited_rows >= max_wait_rows
        for arm_info in details.values():
            arm_info["waited_rows"] = waited_rows
            if timed_out and "reason" in arm_info:
                arm_info["confirmed_by"] = "timeout"
        if timed_out:
            confirmed = True
    return confirmed, details


# Declared end event of an arm (wall_oss.atom_level_updates = gripper) -> the state its transition enters.
TARGETS = dict(close="closed", open="open")


class GripperTracker:
    """Per-arm open/closed state followed over the rows a call executes with two-phase velocity-plateau settlement.

    ``begin`` sets the declared end events of the current motion; ``scan`` returns the settled event dict once every
    required arm has transitioned and reached velocity plateau (or ``max_*_settle_rows``), or ``None`` if still
    pending (including when a trigger fired near the chunk boundary and must settle on the next replan chunk).
    """

    def __init__(
        self,
        initial=None,
        *,
        max_close_settle_rows=MAX_CLOSE_SETTLE_ROWS,
        max_open_settle_rows=MAX_OPEN_SETTLE_ROWS,
        plateau_eps=PLATEAU_EPS,
        plateau_rows=PLATEAU_ROWS,
        settle_within_chunk=False,
    ):
        initial = initial or {}
        self.state = {side: classify(initial.get(side)) for side in SIDES}
        self.max_close_settle_rows = int(max_close_settle_rows)
        self.max_open_settle_rows = int(max_open_settle_rows)
        self.plateau_eps = float(plateau_eps)
        self.plateau_rows = int(plateau_rows)
        # True: a settle that reaches the last executed row ends there (see scan) instead of continuing on the next chunk.
        self.settle_within_chunk = bool(settle_within_chunk)
        # events: the current motion's required events; fired: those of every motion; ignored: all other transitions.
        self.targets, self.events, self.fired, self.ignored, self.motion = {}, [], [], [], 0
        self.pending_settlement = None
        # Measured aperture per arm after every executed chunk (and at the call start): [(policy_step, aperture)].
        # The loop cannot see per-step finger positions (an EE chunk publishes no intermediate observation and its
        # policy capture keeps only the last step's inputs), so the stall test uses these post-chunk snapshots.
        self.apertures = {side: [] for side in SIDES}
        self.close_wait_since = None  # policy step of the first unconfirmed check of the current close
        self.motion_start_step = 0  # policy step at which the current motion began (open-jaw reference of a close)

    def begin(self, ends, motion, policy_step=None):
        """Start motion ``motion`` (1-based) with ``ends`` {left, right}: 'close' | 'open' | 'none' per arm, at policy
        step ``policy_step`` (default: the step of the latest aperture snapshot, else 0)."""
        self.targets = {side: TARGETS[ends[side]] for side in SIDES if ends.get(side) in TARGETS}
        self.events, self.motion = [], motion
        if policy_step is None:
            policy_step = max((samples[-1][0] for samples in self.apertures.values() if samples), default=0)
        self.motion_start_step = policy_step
        self.pending_settlement = None
        self.close_wait_since = None

    def record_aperture(self, policy_step, robot_state):
        """Keep the measured aperture of each arm (when the backend exposes it) at ``policy_step``."""
        for side in SIDES:
            aperture, _ = measured_gripper_state(robot_state, side)
            if aperture is None:
                continue
            samples = self.apertures[side]
            if samples and samples[-1][0] == policy_step:
                samples[-1] = (policy_step, aperture)
            else:
                samples.append((policy_step, aperture))

    def close_wait_rows(self, policy_step):
        """Rows executed since the first unconfirmed physical check of the current close (0 before any)."""
        return 0 if self.close_wait_since is None else max(0, policy_step - self.close_wait_since)

    def _max_settle_rows(self):
        if any(target == "closed" for target in self.targets.values()):
            return self.max_close_settle_rows
        return self.max_open_settle_rows

    def _step(self, rows, index, side):
        """The new state when a persisted change starts at ``rows[index]`` for ``side``, else None."""
        value = _command(rows[index], side)
        state = self.state[side]
        if state is None:
            self.state[side] = classify(value)
            return None
        if not _beyond(state, value):
            return None
        window = rows[index:index + PERSIST_ROWS]
        if all(_beyond(state, _command(row, side)) for row in window):
            return "closed" if state == "open" else "open"
        return None

    def _note(self, side, new, step):
        """Record a transition of ``side`` into ``new`` at policy step ``step``; True when it is the last required event
        of the motion."""
        entry = dict(motion=self.motion, arm=side, gripper="closed" if new == "closed" else "opened", policy_step=step)
        had = any(event["arm"] == side for event in self.events)
        if self.targets.get(side) == new and not had:
            self.events.append(entry)
            self.fired.append(entry)
            return len(self.events) == len(self.targets)
        self.ignored.append(dict(entry, reason=("arm_none" if side not in self.targets else
                                                "after_arm_event" if had else "other_direction")))
        return False

    def _advance(self, rows, index, offset):
        done = False
        for side in SIDES:
            new = self._step(rows, index, side)
            if new is not None:
                self.state[side] = new
                done = self._note(side, new, offset + index) or done
        return done

    def _settle_step(self, row, pending):
        """Advance Phase 2 settlement by one row. Returns 'plateau', 'max_settle', or None."""
        pending["post_trigger_rows"] += 1
        for side in pending["watched_arms"]:
            value = _command(row, side)
            prev = pending["prev_value"].get(side)
            if value is not None and prev is not None and abs(value - prev) <= self.plateau_eps:
                pending["plateau_streak"][side] += 1
            else:
                pending["plateau_streak"][side] = 0
            if value is not None:
                pending["prev_value"][side] = value
        if all(pending["plateau_streak"][side] >= self.plateau_rows for side in pending["watched_arms"]):
            return "plateau"
        if pending["post_trigger_rows"] >= pending["max_settle_rows"]:
            return "max_settle"
        return None

    @staticmethod
    def _build_event(pending, settled_row, settled_by, offset):
        reason = ("next_chunk_" + settled_by) if pending["crossed_chunk"] else settled_by
        return dict(
            row=settled_row if pending["crossed_chunk"] else pending["trigger_row"],
            trigger_row=None if pending["crossed_chunk"] else pending["trigger_row"],
            settled_row=settled_row,
            arm=pending["arm"],
            gripper=pending["gripper"],
            policy_step=pending["trigger_policy_step"],
            settled_policy_step=offset + settled_row,
            settled_by=reason,
            gripper_at_settle={side: pending["prev_value"].get(side) for side in pending["watched_arms"]},
            events=[dict(event) for event in pending["events"]],
        )

    def defer_close_confirmation(self, event, policy_step=None):
        """Re-arm settlement on the next chunk when post-chunk physical ``robot_state`` did not confirm closure.

        ``policy_step`` (the check's step) starts the count of waiting rows at the first deferral of this close."""
        if self.close_wait_since is None and policy_step is not None:
            self.close_wait_since = policy_step
        watched = [item["arm"] for item in event["events"]] or list(self.targets.keys())
        self.pending_settlement = dict(
            trigger_row=None,
            trigger_policy_step=event["policy_step"],
            arm=event["arm"],
            gripper=event["gripper"],
            events=[dict(item) for item in event["events"]],
            watched_arms=watched,
            post_trigger_rows=0,
            max_settle_rows=self._max_settle_rows(),
            plateau_streak={side: 0 for side in watched},
            prev_value={},
            crossed_chunk=True,
            awaiting_physical_close=True,
        )

    def scan(self, rows, limit, offset=0):
        """Follow ``rows[:limit]`` (the rows that will be executed; row 0 is policy step ``offset``) and return the
        settled event completing the current motion, or ``None`` if not yet triggered or still settling.

        When a required gripper transition fires near ``limit - 1`` and has not yet plateaued, ``scan`` keeps
        ``pending_settlement`` active and returns ``None`` so the full ``limit`` chunk executes instead of cutting
        mid-close; the next chunk's ``scan`` continues settlement from row 0. With ``settle_within_chunk`` the event is
        returned settled at ``limit - 1`` instead (``settled_by`` ``chunk_end``) and nothing is left pending.
        """
        n = min(limit, len(rows))
        if n <= 0:
            return None
        if self.pending_settlement is not None:
            pending = self.pending_settlement
            if pending.pop("awaiting_physical_close", False):
                pending["post_trigger_rows"] = 0
                pending["plateau_streak"] = {side: 0 for side in pending["watched_arms"]}
                pending["prev_value"] = {side: _command(rows[0], side) for side in pending["watched_arms"]}
                self._advance(rows, 0, offset)
                if pending["max_settle_rows"] <= 0:
                    self.pending_settlement = None
                    return self._build_event(pending, 0, "max_settle", offset)
                start_index = 1
            else:
                start_index = 0
            for index in range(start_index, n):
                self._advance(rows, index, offset)
                settled_by = self._settle_step(rows[index], pending)
                if settled_by is not None:
                    self.pending_settlement = None
                    return self._build_event(pending, index, settled_by, offset)
            pending["crossed_chunk"] = True
            return None

        for index in range(n):
            if self._advance(rows, index, offset):
                last = self.events[-1]
                watched = list(self.targets.keys())
                max_settle = self._max_settle_rows()
                pending = dict(
                    trigger_row=index,
                    trigger_policy_step=last["policy_step"],
                    arm=last["arm"],
                    gripper=last["gripper"],
                    events=[dict(event) for event in self.events],
                    watched_arms=watched,
                    post_trigger_rows=0,
                    max_settle_rows=max_settle,
                    plateau_streak={side: 0 for side in watched},
                    prev_value={side: _command(rows[index], side) for side in watched},
                    crossed_chunk=False,
                )
                if max_settle <= 0:
                    return self._build_event(pending, index, "max_settle", offset)
                for t in range(index + 1, n):
                    self._advance(rows, t, offset)
                    settled_by = self._settle_step(rows[t], pending)
                    if settled_by is not None:
                        return self._build_event(pending, t, settled_by, offset)
                if self.settle_within_chunk:
                    # wall_oss.atom_l1_settle_within_chunk (2026-12-07): the settle never carries into another
                    # inference. Observed difference: with earlier-style settings (24 executed rows per inference,
                    # 2 settle rows, a supervisor check every chunk), a trigger in the last rows of the executed part
                    # of a chunk left the settle pending, so one more inference was requested under the previous
                    # motion text, 1-2 of its rows ran before the switch (3 steps after the trigger instead of 1-2),
                    # and, as the supervisor cadence counts chunks, the supervisor was asked once more under the
                    # previous motion. The earlier harness ran such a chunk to its end and switched there, with no
                    # extra inference and no extra check. Differential execution of both harnesses on identical
                    # inputs also showed that the request after such a 1-2-row chunk repeated the previous frame id
                    # and carried fewer long-term memory frames. This concerned about 8-9% of gripper events (detector
                    # replay on recorded runs); supervisor checks inside the settle wait rose from 0.05 to 0.22 per
                    # episode, and "done" verdicts given while the object was held but not yet lifted appeared (0-2
                    # per 60 episodes, practically none with the earlier harness). Pooled success on a 60-case
                    # pick/place set: 65.0% of 300 episodes for the earlier harness, 58.9% of 1140 for this code
                    # with earlier-style settings. With the option the event is confirmed at the earlier of its
                    # settle end and the last executed row of this chunk, so the whole chunk runs and the next
                    # motion starts at the chunk end, as in the earlier harness.
                    return self._build_event(pending, n - 1, "chunk_end", offset)
                pending["crossed_chunk"] = True
                self.pending_settlement = pending
                return None
        return None

    def follow(self, rows, start, stop, offset=0):
        """Update the state over ``rows[start:stop]`` (executed rows after a completing event); their transitions are
        listed as ignored."""
        for index in range(start, min(stop, len(rows))):
            self._advance(rows, index, offset)
