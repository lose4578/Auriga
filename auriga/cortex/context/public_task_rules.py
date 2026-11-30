"""Frozen public task rules, never runtime evaluator state.

The RoboDojo sections, verbatim from the official task pages (``robodojo_task_rules.json``), and the RoboCasa365
success conditions of the Target50 tasks, restated from the public RoboCasa source at a pinned commit: version 1
(``robocasa_task_rules.json``) and version 2 (``robocasa_task_rules_v2.json``, the same rules with every fixture-joint
condition stated as the moving part, its axis relative to the fixture's front, its travel and the threshold as a
fraction of it, checked against the RoboCasa fixture models, and the visible effects the fixtures draw). Either way the
actor receives only the rule text; the record archived with the run also carries the catalogue version, its digest and
the provenance.
"""

import hashlib
import json
from pathlib import Path


CATALOG_PATH = Path(__file__).with_name("robodojo_task_rules.json")
ROBOCASA_CATALOG_PATH = Path(__file__).with_name("robocasa_task_rules.json")
ROBOCASA_CATALOG_V2_PATH = Path(__file__).with_name("robocasa_task_rules_v2.json")
# robocasa.public_task_rules_catalog: the catalogue versions a RoboCasa run can list, by setting value.
ROBOCASA_CATALOGS = ("v1", "v2")


def robocasa_catalog_path(catalog="v1"):
    """The RoboCasa365 task-rule catalogue file of ``catalog`` (robocasa.public_task_rules_catalog), read from the
    module paths at call time."""
    if catalog not in ROBOCASA_CATALOGS:
        raise ValueError(f"unknown_robocasa_task_rules_catalog:{catalog}")
    return ROBOCASA_CATALOG_PATH if catalog == "v1" else ROBOCASA_CATALOG_V2_PATH


def actor_task_rules_text(record):
    """Remove the historical citation heading, including when resuming a run."""
    text = (record or {}).get("text")
    if not text:
        return None
    heading, separator, body = text.partition("\n")
    if heading.startswith("Official RoboDojo public task rules ("):
        return "RoboDojo task rules:" + separator + body
    return text


def public_task_rules(task):
    data = CATALOG_PATH.read_bytes()
    catalog = json.loads(data)
    entry = catalog["tasks"].get(task)
    record = dict(task=task, version=catalog["version"],
                  catalog_sha256=hashlib.sha256(data).hexdigest(),
                  status="documented" if entry else "unavailable", text=None)
    if entry is None:
        return record
    rules = entry["public_rules"]
    if (not isinstance(rules, list) or not rules
            or any(not isinstance(rule, str) or not rule.strip() for rule in rules)
            or not entry["source_url"].startswith("https://robodojo-benchmark.com/")):
        raise ValueError("invalid_public_task_rules_catalog:" + task)
    record.update(source_url=entry["source_url"], public_rules=rules,
                  text="\n\n".join(rules))
    return record


def robocasa_public_task_rules(task, catalog="v1"):
    """The public success conditions of one RoboCasa365 task (robocasa.public_task_rules), as the record a run archives.

    ``catalog`` is robocasa.public_task_rules_catalog: ``v1`` (``robocasa_task_rules.json``, the default) or ``v2``
    (``robocasa_task_rules_v2.json``). ``text`` is what the actor reads: the catalogue's heading and one ``- `` line per
    rule, in catalogue order. The record adds the catalogue version and sha256, the RoboCasa source the rules were
    derived from (``derived_from``: package, version, repository, commit; version 2 adds the fixture models it was
    checked against) and the task's source lines (``source_lines``, ``<file>:<lines> (what)``); none of these reach the
    actor. A task without an entry is refused (``robocasa_public_task_rules_unavailable:<task>``): the switch never runs a
    task without its rules."""
    data = robocasa_catalog_path(catalog).read_bytes()
    document = json.loads(data)
    entry = document["tasks"].get(task) if isinstance(task, str) else None
    if entry is None:
        raise ValueError(f"robocasa_public_task_rules_unavailable:{task}: the RoboCasa365 task-rule catalogue "
                         "documents no such task; run a task it documents or set robocasa.public_task_rules=false")
    rules, heading, source = entry.get("public_rules"), document.get("heading"), entry.get("source")
    if (not isinstance(rules, list) or not rules
            or any(not isinstance(rule, str) or not rule.strip() or "\n" in rule for rule in rules)
            or not isinstance(heading, str) or not heading.strip() or "\n" in heading
            or not isinstance(source, list) or not source
            or any(not isinstance(line, str) or not line.startswith("robocasa/") for line in source)):
        raise ValueError("invalid_public_task_rules_catalog:" + task)
    return dict(task=task, catalog="robocasa365", version=document["version"],
                catalog_sha256=hashlib.sha256(data).hexdigest(), status="documented",
                derived_from=document["derived_from"], source_lines=source, public_rules=rules,
                text=heading + "\n" + "\n".join("- " + rule for rule in rules))
