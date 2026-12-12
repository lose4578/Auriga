"""StellarVLA-Atom task levels chosen by the actor (wall_oss.instruction_levels = model_choice, gate atom_levels_v1).

The actor's optional ``sub_task`` (L2) and ``left_arm_motion`` / ``right_arm_motion`` (L1) travel to the policy client
together with the episode's native task instruction (L3, required non-empty by the Atom server). ``render`` reproduces
Atom's own prompt lines (``wall_x.model.core.atom_memory.task_block``) so the receipt shows exactly what the policy read;
the wire check against the real server code compares the two.
"""

STILL = "Keep still"
FIELDS = ("sub_task", "left_arm_motion", "right_arm_motion")
MAX_CHARS = 300


def _clause(text):
    return text.strip().rstrip(".").strip()


def _is_still(text):
    return text is not None and _clause(text).casefold() == STILL.casefold()


def normalize(args, present=lambda text: text):
    """The three optional level texts of a call (stripped; None when absent). ``present`` is the actor-text scrubber."""
    levels = {}
    for name in FIELDS:
        value = args.get(name)
        if value is None:
            levels[name] = None
            continue
        if not isinstance(value, str):
            raise ValueError(f"invalid_{name}: expected a string")
        value = present(value).strip()
        if not value or not _clause(value):
            raise ValueError(f"invalid_{name}: empty after trimming")
        if len(value) > MAX_CHARS:
            raise ValueError(f"invalid_{name}: at most {MAX_CHARS} characters")
        levels[name] = value
    return levels


ARM_FIELDS = ("left_arm_motion", "right_arm_motion")
MAX_NEXT_MOTIONS = 3
# wall_oss.atom_level_updates = gripper: per arm of every motion item, the gripper change that ends that arm's part.
END_FIELDS = ("left_arm_ends_on", "right_arm_ends_on")
END_EVENTS = ("close", "open", "none")


def normalize_ends(item):
    """The declared end events {left_arm_ends_on, right_arm_ends_on} of one motion item (the call's arm fields or a
    next_motions item): each required, one of END_EVENTS; an arm that keeps still (left out or 'Keep still') is 'none'."""
    ends = {}
    for side, name in zip(("left", "right"), END_FIELDS):
        value = item.get(name)
        if value not in END_EVENTS:
            raise ValueError(f"invalid_{name}: required, one of close, open, none")
        motion = item.get(f"{side}_arm_motion")
        if value != "none" and (motion is None or _is_still(motion)):
            raise ValueError(f"invalid_{name}: an arm that keeps still ends on none")
        ends[name] = value
    return ends


def item_ends(item):
    """The declared end events {left, right} of one normalised motion item."""
    return {side: item[name] for side, name in zip(("left", "right"), END_FIELDS)}


def normalize_next_motions(value, present=lambda text: text, holds=False):
    """wall_oss.atom_level_updates = gripper: the motions that follow the first one in a call, in order, as a list of
    {left_arm_motion, right_arm_motion, left_arm_ends_on, right_arm_ends_on} (texts stripped, None when absent). At most
    MAX_NEXT_MOTIONS items, each with at least one active arm motion (both arms cannot be absent / 'Keep still') and
    both declared end events; every text is checked like the first motion's fields. ``holds``
    (wall_oss.atom_l1_hold_steps > 0): an item may also give no active arm motion at all, a hold item (both arms keep
    still, both end events none; see ``is_hold``)."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("invalid_next_motions: expected a list of motions")
    if len(value) > MAX_NEXT_MOTIONS:
        raise ValueError(f"invalid_next_motions: at most {MAX_NEXT_MOTIONS} motions follow the first one")
    items = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or not set(item) <= set(ARM_FIELDS + END_FIELDS):
            raise ValueError(f"invalid_next_motions[{index}]: expected an object with left_arm_motion and/or "
                             "right_arm_motion, left_arm_ends_on and right_arm_ends_on")
        if not holds and all(item.get(name) is None for name in ARM_FIELDS):
            raise ValueError(f"invalid_next_motions[{index}]: give left_arm_motion and/or right_arm_motion")
        try:
            levels = normalize({name: item.get(name) for name in ARM_FIELDS}, present)
            if not holds and all(v is None for v in item_atom(levels).values()):
                raise ValueError("give at least one active arm motion (both arms cannot be Keep still)")
            ends = normalize_ends(dict(item, **levels))
        except ValueError as error:
            raise ValueError(f"invalid_next_motions[{index}]: {error}") from None
        items.append(dict({name: levels[name] for name in ARM_FIELDS}, **ends))
    return items


def item_atom(item):
    """The Atom Task {left, right} (None = Keep still) of one motion item {left_arm_motion, right_arm_motion}."""
    return {side: (None if item.get(f"{side}_arm_motion") is None or _is_still(item[f"{side}_arm_motion"])
                   else item[f"{side}_arm_motion"]) for side in ("left", "right")}


# Restores the earlier harness's (0a55aaf) minimum motions per call and hold items as diagnostic options. Evidence: on the
# 60-case pick/place set the earlier harness scored 39-40/60 and the current one 28-36/60 under all config variants; the
# options are re-added to test whether the call structure explains the gap.
def is_hold(item):
    """wall_oss.atom_l1_hold_steps > 0: whether a normalised next_motions item is a hold item, in which both arms keep
    still (no arm motion, or 'Keep still'; normalize_ends makes both end events none). The policy is told 'Keep still'
    for both arms; the item ends after wall_oss.atom_l1_hold_steps executed steps."""
    return all(value is None for value in item_atom(item).values())


def min_motions_error(motions, minimum, holds=True):
    """The admission error of a call with fewer than ``minimum`` motion items (wall_oss.atom_l1_min_motions), else None.
    ``holds`` (wall_oss.atom_l1_hold_steps > 0): the error also names the hold item."""
    if motions >= minimum:
        return None
    error = ("next_motions_required: every call gives at least two consecutive motions; add the motion that follows the "
             "first one in next_motions")
    if holds:
        error += (", or, when nothing follows it within this call, a hold item (no left_arm_motion or right_arm_motion, "
                  "left_arm_ends_on and right_arm_ends_on none)")
    return error


def has_atom(levels):
    return bool(levels) and (levels.get("left_arm_motion") is not None or levels.get("right_arm_motion") is not None)


def wire(global_task, levels):
    """What the policy client sends: L3 text, L2 text or None, L1 {left, right[, left_described, right_described]} or None."""
    if not isinstance(global_task, str) or not global_task.strip():
        raise ValueError("atom_requires_nonempty_global_task")
    atom = None
    if has_atom(levels):
        atom = {side: (None if _is_still(levels.get(f"{side}_arm_motion")) else levels.get(f"{side}_arm_motion"))
                for side in ("left", "right")}
        for flag in ("left_described", "right_described"):
            if flag in levels and levels[flag] is not None:
                if type(levels[flag]) is not bool:
                    raise ValueError(f"invalid_{flag}: expected a boolean")
                atom[flag] = levels[flag]
    return dict(global_task=global_task.strip(), sub_task=levels.get("sub_task"), atom=atom)


def atom_line(atom):
    left_described = atom.get("left_described", True)
    right_described = atom.get("right_described", True)
    parts = []
    if left_described:
        parts.append(f"Left arm: {_clause(atom.get('left') or STILL)}")
    if right_described:
        prefix = "right arm" if parts else "Right arm"
        parts.append(f"{prefix}: {_clause(atom.get('right') or STILL)}")
    return "; ".join(parts) + "." if parts else ""


def render(wired, omit_global_task=False):
    """The task block the Atom prompt contains for ``wire(...)`` (Global Task / Sub Task / Atom Task lines).
    ``omit_global_task`` (wall_oss.atom_global_task = omit): the server leaves the Global Task line out."""
    lines = [] if omit_global_task else ["Global Task: " + wired["global_task"]]
    if wired.get("sub_task"):
        lines.append("Sub Task: " + _clause(wired["sub_task"]) + ".")
    if wired.get("atom") is not None:
        lines.append("Atom Task: " + atom_line(wired["atom"]))
    return "\n".join(lines)


def advances(wired, updates):
    """Whether the supervisor may advance the Atom Task of this call (wall_oss.atom_level_updates = supervisor): only a
    call with a Sub Task, which the arm motions belong to and which then decides when the call is done."""
    return updates == "supervisor" and bool(wired) and wired.get("atom") is not None and bool(wired.get("sub_task"))


def _same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and _clause(a).casefold() == _clause(b).casefold())


def next_atom(current, proposal):
    """The Atom Task a supervisor's ``next_motion`` {left, right} sets: ``{left, right}`` (None = Keep still).

    Raises ValueError for a malformed proposal, for both arms still, and for the current motions unchanged."""
    if not isinstance(proposal, dict) or not set(proposal) <= {"left", "right"}:
        raise ValueError("next_motion_malformed")
    texts = {}
    for side in ("left", "right"):
        value = proposal.get(side)
        if value is not None and not isinstance(value, str):
            raise ValueError("next_motion_malformed")
        texts[f"{side}_arm_motion"] = value if value is not None and _clause(value) else None
    atom = wire("-", normalize(texts))["atom"]
    if atom is None or (atom["left"] is None and atom["right"] is None):
        raise ValueError("next_motion_both_still")
    if all(_same(atom[side], (current or {}).get(side)) for side in ("left", "right")):
        raise ValueError("next_motion_unchanged")
    return atom


def supervisor_instruction(wired, updates="fixed"):
    """The level the supervisor judges for done: the most specific one sent, or the Sub Task when it may advance the
    arm motions (they then reach it in its own addendum)."""
    if advances(wired, updates):
        return _clause(wired["sub_task"]) + "."
    if wired.get("atom") is not None:
        text = "Arm motions: " + atom_line(wired["atom"])
        if wired.get("sub_task"):
            text += f" (within the step: {_clause(wired['sub_task'])}.)"
        return text
    if wired.get("sub_task"):
        return _clause(wired["sub_task"]) + "."
    return wired["global_task"]
