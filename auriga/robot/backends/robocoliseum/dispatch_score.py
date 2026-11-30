"""Season II dispatch-score facts (private: never imported by a ``robocoliseum.submission_compliance`` run).

Genie 3.6 counts one policy dispatch per reply that carries actions to a
non-terminal request (``benchmark/policy/corobotpolicy.py:843``). Season II's
POLICY_BUDGET_WEIGHTED score gives each stage the baseline
``max(1, floor(floor(StepOut/30)*4/5))`` dispatches; the stage's points fall
linearly from the baseline to zero at 1.5x the baseline, and the completion
bonus needs every stage at or below its baseline
(``benchmark/policy_budget.py``).

``dispatch_budget`` (actor-readable when unsandboxed) holds only the compliant texts and imports this module for
the score sentence, the per-stage baselines and the physics note's task-check clause
(``core/submission_host_guard.HARNESS_PRIVATE``).
"""
from __future__ import annotations

from .dispatch_budget import PHYSICS_NOTE_COMPLIANT

REFERENCE_STEPS_PER_DISPATCH = 30


def baseline(step_out):
    return max(1, step_out // REFERENCE_STEPS_PER_DISPATCH * 4 // 5)


# robocoliseum.inference_physics_note (round 2): Genie 3.6 BenchmarkParams.pause_physics_during_inference
# defaults to False (config/params.py:179-182 at 083793f) and every local Season II smoke ran with pause=false;
# whether the hosted evaluation pauses is unknown. PHYSICS_NOTE_SOURCE is checked by
# tests/test_robocoliseum_r2.py against a Genie 3.6 checkout; it is not sent.
PHYSICS_NOTE = PHYSICS_NOTE_COMPLIANT.replace("keepalive holds advance native steps.",
                                              "keepalive holds advance native steps and task checks.")
PHYSICS_NOTE_SOURCE = ("config/params.py", 179, 182, "pause_physics_during_inference: bool = False")

# The dispatch-score sentence (policy_budget.py baselines from the StepOut limits).
SCORE_SENTENCE = (" The official score gives "
                  f"each stage a baseline of max(1, floor(floor(StepOut/{REFERENCE_STEPS_PER_DISPATCH})*4/5)) dispatches; "
                  "its points fall linearly from that baseline to zero at 1.5 times the baseline, and the completion bonus "
                  "requires every stage at or below its baseline.")
