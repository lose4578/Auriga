"""Frozen model-facing contracts of the RoboCasa world-map queries (RLinf/RPent ``robots/robocasa``, Apache-2.0).

``robocasa_tools.json`` keeps the two read-only query entries (``back_project_batch``, ``query_world_map``) of the
v1 adaptation's contract file byte for byte, as frozen from RPent d903f38; RPent's physical primitives are not
ported. The v1 tool texts (``robocasa.legacy_observation_contract``, which needs ``robocasa.legacy_world_maps``) build
their ToolSpecs from this data, so the descriptions and schemas the model sees are RPent's; the current contracts of
``runtime/tools/plugins/robocasa.py`` describe the same queries on either world-point record.
"""
import json
from pathlib import Path

CONTRACTS = Path(__file__).with_name("robocasa_tools.json")


def load_contracts():
    """The frozen query entries, in file order: ``[{name, description, inputSchema, effect}]``."""
    return json.loads(CONTRACTS.read_text())["tools"]
