"""Episode-scoped ownership of planned Atom subtasks, independent of their wording."""
from ...core.contracts import IDENTITY, canonical
from .atom_levels import MAX_CHARS


class L2HandoffLock:
    @staticmethod
    def enabled(settings):
        return (settings is not None and settings.adapter == "atom" and settings.atom_mc_min_probability is not None
                and settings.atom_mc_l2_id_lock)

    def __init__(self, store, identity):
        self.store = store
        self.episode = canonical([identity[k] for k in IDENTITY])

    def catalog(self):
        try:
            catalog = self.store.read("atom_l2_catalog", self.episode)
        except KeyError:
            return {}
        # Store canonicalizes JSON object keys lexically (L2-10 sorts before L2-2).
        return {f"L2-{i}": catalog[f"L2-{i}"] for i in range(1, len(catalog) + 1)}

    def proposed_catalog(self, goals):
        if not isinstance(goals, list) or not goals:
            raise ValueError("l2_subtasks requires an ordered list of distinct goals")
        catalog = {}
        seen = set()
        for index, goal in enumerate(goals, 1):
            if not isinstance(goal, str) or not goal.strip(" .\t\r\n") or len(goal) > MAX_CHARS:
                raise ValueError("invalid_l2_subtask_goal")
            normalized = " ".join(goal.casefold().split()).rstrip(".").strip()
            if normalized in seen:
                raise ValueError("duplicate_l2_subtask_goal")
            seen.add(normalized)
            catalog[f"L2-{index}"] = goal.strip()
        current = self.catalog()
        if current and current != catalog:
            raise ValueError("atom_l2_catalog_is_fixed_for_this_episode")
        return catalog

    def save_catalog(self, catalog):
        self.store.save("atom_l2_catalog", self.episode, catalog)

    def _key(self, l2_id):
        return canonical([self.episode, l2_id])

    def locked(self, l2_id):
        return self.store.read_state("atom_l2_owner", self._key(l2_id)) is not None

    def bind(self, args, goal_field):
        l2_id = args.get("l2_id")
        catalog = self.catalog()
        if not isinstance(l2_id, str) or l2_id not in catalog:
            raise ValueError("unknown_l2_id: use an ID from task_plan.l2_subtasks")
        goal = catalog[l2_id]
        supplied = args.get(goal_field)
        if supplied is not None and supplied != goal:
            self.require_atom(l2_id)
            raise ValueError("l2_goal_mismatch: omit the goal text or use its registered wording")
        return {**args, goal_field: goal}

    def require_atom(self, l2_id):
        if self.locked(l2_id):
            raise ValueError(f"atom_l2_handed_back: Auriga owns {l2_id} for the rest of this episode")

    def take_over(self, l2_id, delegation_id, chunk, score, threshold):
        self.store.set_state("atom_l2_owner", self._key(l2_id), dict(l2_id=l2_id, owner="auriga",
            delegation_id=delegation_id, chunk=chunk, q_l2=score, threshold=threshold))
