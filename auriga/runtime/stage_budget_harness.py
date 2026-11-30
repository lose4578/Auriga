"""Harness variant for ``robocoliseum.stage_budget`` != 'off' (G2 only).

The base ``Harness.action_budget`` (published to the actor sandbox) is left
untouched. The Workbench selects this subclass only when the switch is on, so
with the switch off the class, its budget dicts and every derived payload are
the unchanged base ones. Every model-visible budget (task budget line,
observation ``action_budget``, receipt ``action_budget``,
``current_action_budget``) comes from ``action_budget``, so all of them gain the
same ``stage_budget`` block. With ``robocoliseum.w34_profile='v4a'`` the base
Harness is kept and the static limits go once into the developer instructions.
"""
from ..core.contracts import IDENTITY
from .harness import Harness


class StageBudgetHarness(Harness):
    def __init__(self, *args, stage_budget_mode, stage_step_limits, **kwargs):
        # Imported where used: a submission tree (scripts/rc2_submission_tree.py) has no stage_budget module.
        from ..robot.backends.robocoliseum import stage_budget
        if stage_budget_mode not in stage_budget.MODES or stage_budget_mode == "off":
            raise ValueError("stage_budget_harness_requires_enabled_mode")
        self.stage_budget_mode = stage_budget_mode
        self.stage_step_limits = stage_budget.parse_limits(stage_step_limits)
        super().__init__(*args, **kwargs)

    def action_budget(self):
        from ..robot.backends.robocoliseum import stage_budget
        budget = super().action_budget()
        budget["stage_budget"] = stage_budget.snapshot(
            self.stage_budget_mode, self.stage_step_limits, budget.get("native_steps_used"))
        return budget


class StageClockMixin:
    """``robocoliseum.stage_clock``: ``action_budget.stage_clock`` and the ``stage_mark`` tool
    (``robot/backends/robocoliseum/stage_clock.py``). Every model-visible budget gains the block, and each
    observation bundle records it, so a later mark can read the basis observation's step and dispatch totals."""

    def __init__(self, *args, stage_clock_limits=None, **kwargs):
        from ..robot.backends.robocoliseum import stage_clock
        self.stage_clock_limits = stage_clock.stage_limits(stage_clock_limits)
        self._stage_mark = None
        super().__init__(*args, **kwargs)
        stored = self.store.read_state("runtime", "stage_mark")
        if isinstance(stored, dict) and all(stored.get(name) == self.identity[name] for name in IDENTITY):
            self._stage_mark = stored.get("mark")

    def _dispatch_counters(self):
        reader = getattr(self.robot, "dispatch_counters", None)
        return reader() if callable(reader) else None

    def action_budget(self):
        from ..robot.backends.robocoliseum import stage_clock
        budget = super().action_budget()
        budget["stage_clock"] = stage_clock.snapshot(self.stage_clock_limits, self._stage_mark,
                                                     budget.get("native_steps_used"), self._dispatch_counters())
        return budget

    def stage_mark(self, arguments, correlation=None):
        from ..robot.backends.robocoliseum import stage_clock
        if not isinstance(arguments, dict) or set(arguments) != {"stage_index", "basis_observation_id"}:
            raise ValueError("stage_mark_requires_stage_index_and_basis_observation_id")
        identifier = arguments["basis_observation_id"]
        try:
            bundle = self.store.read("observation", identifier) if isinstance(identifier, str) else None
        except KeyError:
            bundle = None
        if bundle is None or any(bundle.get(name) != self.identity[name] for name in IDENTITY):
            raise ValueError("stage_mark_unknown_basis_observation")
        recorded = bundle.get("action_budget") or {}
        with self.lock:
            used = self.action_budget().get("native_steps_used")
            stage_clock.validate_mark(self.stage_clock_limits, arguments["stage_index"],
                                      recorded.get("native_steps_used"), used)
            if arguments["stage_index"] == 1:  # reset: stage 1 runs from the episode start, no basis needed
                mark = None
                self.store.event("stage_clock.cleared", dict(basis_observation_id=identifier,
                                                             previous=self._stage_mark), correlation or {})
            else:
                mark = stage_clock.make_mark(arguments["stage_index"], identifier, recorded["native_steps_used"],
                                             recorded.get("stage_clock"))
                self.store.event("stage_clock.marked", mark, correlation or {})
            self._stage_mark = mark
            self.store.set_state("runtime", "stage_mark", {**{name: self.identity[name] for name in IDENTITY},
                                                            "mark": mark})
            return dict(stage_clock=self.action_budget()["stage_clock"])


class DispatchAccountingMixin:
    """``robocoliseum.dispatch_accounting``: a private ``dispatch.counters`` event after every action (Bridge
    dispatch and keepalive totals, native steps). Storage only; nothing model-visible changes."""

    def execute(self, action, correlation=None, **kwargs):
        result = super().execute(action, correlation, **kwargs)
        reader = getattr(self.robot, "dispatch_counters", None)
        counters = reader() if callable(reader) else None
        if counters is not None:
            self.store.event("dispatch.counters", dict(counters, action_id=(result.get("request") or {}).get("action_id"),
                                                       native_steps_used=self.native_action_count
                                                       if self.native_budget_known else None),
                             correlation or {})
        return result


class GraspSettleAuditMixin:
    """``robocoliseum.grasp_settle_audit`` (round 5): a private ``grasp_settle.applied`` event after every action
    with the rows grasp_settle_rows added to the executed route. Storage only; nothing model-visible changes."""

    def execute(self, action, correlation=None, **kwargs):
        result = super().execute(action, correlation, **kwargs)
        reader = getattr(self.robot, "grasp_settle_record", None)
        action_id = (result.get("request") or {}).get("action_id") if isinstance(result, dict) else None
        record = reader(action_id) if callable(reader) else None
        if record is not None:
            receipt = result.get("receipt") or {}
            self.store.event("grasp_settle.applied", dict(record, receipt_status=receipt.get("status"),
                                                          completed_native_steps=receipt.get("completed_native_steps")),
                             correlation or {})
        return result


def _compose(base, rc):
    mixins, extra = [], {}
    if getattr(rc, "dispatch_accounting", False):
        mixins.append(DispatchAccountingMixin)
    if getattr(rc, "grasp_settle_audit", False):
        mixins.append(GraspSettleAuditMixin)
    if getattr(rc, "stage_clock", False):
        mixins.append(StageClockMixin)
        extra["stage_clock_limits"] = rc.stage_step_limits
    if not mixins:
        return base, extra
    return type("RoboColiseumRound2" + base.__name__, (*mixins, base), {}), extra


def harness_class(config):
    """(class, extra kwargs) for the configured mode; the base Harness when off.

    ``robocoliseum.stage_clock`` / ``dispatch_accounting`` / ``grasp_settle_audit`` add their mixins to whichever class the
    stage_budget mode selects; both off returns exactly the previous selection."""
    base, extra = _harness_class(config)
    if config.backend.environment != "robocoliseum":
        return base, extra
    composed, more = _compose(base, getattr(config, "robocoliseum", None))
    return composed, {**extra, **more}


def _harness_class(config):
    rc = getattr(config, "robocoliseum", None)
    mode = getattr(rc, "stage_budget", "off")
    if config.backend.environment != "robocoliseum" or mode == "off":
        return Harness, {}
    from ..robot.backends.robocoliseum import stage_budget
    if getattr(rc, "w34_profile", "v3") == "v4a":
        # The static limits are stated once in the developer instructions (stage_budget.instructions).
        # Validate here, at Workbench construction, so invalid limits refuse before any run state is written.
        if mode not in stage_budget.MODES:
            raise ValueError("invalid_stage_budget_mode")
        stage_budget.parse_limits(rc.stage_step_limits)
        return Harness, {}
    return StageBudgetHarness, dict(stage_budget_mode=mode, stage_step_limits=rc.stage_step_limits)
