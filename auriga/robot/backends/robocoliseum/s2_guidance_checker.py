"""Measured clauses of the Season II manipulation preferences (private: ``s2_guidance`` imports this module only
without ``robocoliseum.submission_compliance``; ``core/submission_host_guard.HARNESS_PRIVATE``).

Item (3)'s hold restates the Inside checker's two consecutive passes at the 30-row cadence; item (6)'s last clause
the pick-up checker testing only the lift.
"""
from __future__ import annotations

from .s2_guidance import COMPLIANT_CLAUSES, TEMPLATES

CHECKER_CLAUSES = {"hold": " for at least 60 rows (two consecutive checks)",
                   "pickup": "; the pick-up stage only checks the lift, not how the object is held."}
TEXTS = {version: text.format(**CHECKER_CLAUSES) for version, text in TEMPLATES.items()}
TEXT, TEXT_V2, TEXT_V3 = TEXTS["v1"], TEXTS["v2"], TEXTS["v3"]
# (measured, compliant) pairs: the compliant texts are the measured ones with these replacements.
COMPLIANT_EDITS = (("hold still" + CHECKER_CLAUSES["hold"], "hold still" + COMPLIANT_CLAUSES["hold"]),
                   (CHECKER_CLAUSES["pickup"], COMPLIANT_CLAUSES["pickup"]))
