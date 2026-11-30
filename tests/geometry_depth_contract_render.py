"""Render the model-visible geometry/depth contract of a source tree for byte-for-byte comparison.

The tree under test is selected only by ``PYTHONPATH``; this file never inserts its own checkout, so the same file
renders a reference revision read-only (golden capture) and the current tree (tests/test_geometry_depth_contract.py):

    cd <tree> && PYTHONPATH=.:tests python -B <this file> --variant robodojo --out robodojo.json
    cd <tree> && PYTHONPATH=.:tests python -B <this file> --variant robocoliseum --out robocoliseum.json

``robodojo`` renders RoboDojo/RoboCasa configurations (golden: main+RoboCasa a74e905); ``robocoliseum`` renders the
Season II submission configuration (golden: RoboColiseum s2-iter2 ff2208d). For every configuration it records the
actor catalogue names, the geometry_query/depth_query definitions, the geometry_query help reply and the
depth_query help/skill_help replies; ``robodojo`` also records the default public_definitions() of both tools and the
RGB-D observation contract text (RoboColiseum publishes its own). Key order is kept
(the comparison is byte-for-byte), each distinct tool definition is stored once under ``definitions`` and referenced
as ``<name>@<sha256 prefix>``, and checkout/home paths are replaced by <ROOT>/<HOME>.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

IDENTITY = dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1)
TOOLS = ("geometry_query", "depth_query")
# label -> (configs/<file>, Config.load overrides); "" is Config() and None the gateway default configs/auriga.json.
CONFIGS = {
    "robodojo": {"bare": ("", None), "default": (None, None), "rgbd-numeric-v1": ("rgbd-numeric-v1.json", None),
                 "robocasa-official": ("robocasa-official.json", None)},
    "robocoliseum": {"robocoliseum-submission-s2": ("robocoliseum-submission-s2.json", None),
                     "robocoliseum-submission-s2+geometry_contract": (
                         "robocoliseum-submission-s2.json", {"robocoliseum": {"geometry_contract": True}})},
}
# Capabilities the backend reports (frame, robot and TCP the depth/geometry owners read).
CAPABILITIES = {"robodojo": dict(robot_model_id="arx-x5", frame_id="env_origin", tcp_config_id="arx-x5-link6-v1"),
                "robocoliseum": dict(robot_model_id="G2_omnipicker", frame_id="base_link",
                                     tcp_config_id="G2_omnipicker/native-eef")}


def root():
    import auriga
    return Path(auriga.__file__).resolve().parents[1]


def load(name, overrides):
    import auriga.core.config as config_module
    from auriga.core.config import Config
    if name == "":
        return Config()
    with tempfile.TemporaryDirectory() as directory, \
            patch.object(config_module, "LOCAL_CONFIG_PATH", Path(directory) / "no-local-config.json"):
        path = root() / "configs" / name if name else None
        return Config.load(path, environ={}, overrides=overrides)


def public():
    from auriga.runtime.tools.definitions import public_definitions
    return {item["name"]: item for item in public_definitions() if item["name"] in TOOLS}


def render_config(config, variant):
    from auriga.apps.gateway.workbench import Workbench
    from auriga.perception.depth.depth_runtime import DepthRuntime
    from auriga.runtime.tools import handlers
    catalogue = Workbench.actor_tools(SimpleNamespace(config=config))
    capabilities = dict(CAPABILITIES[variant])
    runtime = SimpleNamespace(config=config, scene=None, identity=dict(IDENTITY), image_settings={},
                              capabilities=capabilities, disabled_tools=config.features.disabled_tools)
    geometry_help = handlers.geometry_query(runtime, dict(request=dict(kind="help")), {}).data
    # Depth help is rendered under the RGB-D profile so that every configuration exercises the text it would publish.
    harness = SimpleNamespace(identity=dict(IDENTITY), store=None, scene=None, config=config,
                              capabilities=capabilities, observation_profile="rgbd_proprio_calibrated_v1",
                              latest=None, depth_skills=config.features.depth_skills)
    depth = DepthRuntime(harness)
    return dict(catalogue_names=[item["name"] for item in catalogue],
                catalogue={item["name"]: item for item in catalogue if item["name"] in TOOLS},
                geometry_help=geometry_help, depth_help=depth.query(dict(kind="help")),
                depth_skill_help=depth.query(dict(kind="skill_help")))


def render(variant):
    """The normalised, compacted contract of the tree on PYTHONPATH."""
    from auriga.perception.depth import depth_runtime
    result = dict(configs={label: render_config(load(name, overrides), variant)
                           for label, (name, overrides) in CONFIGS[variant].items()})
    if variant == "robodojo":
        result.update(public_definitions=public(), depth_instructions=depth_runtime.INSTRUCTIONS)
    return compact(normalise(result))


def normalise(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    text = text.replace(str(root()), "<ROOT>").replace(str(Path.home()), "<HOME>")
    return json.loads(text)


def _key(item):
    return item["name"] + "@" + hashlib.sha256(json.dumps(item, ensure_ascii=False).encode()).hexdigest()[:12]


def compact(rendered):
    definitions = {}

    def reference(table):
        out = {}
        for name, item in table.items():
            out[name] = _key(item)
            definitions[out[name]] = item
        return out

    result = dict(rendered, configs={label: dict(value, catalogue=reference(value["catalogue"]))
                                     for label, value in rendered["configs"].items()})
    if "public_definitions" in rendered:
        result["public_definitions"] = reference(rendered["public_definitions"])
    result["definitions"] = definitions
    return result


def expand(compacted):
    """The rendered contract with every definition reference replaced by its definition."""
    definitions = compacted["definitions"]
    result = {key: value for key, value in compacted.items() if key != "definitions"}
    if "public_definitions" in compacted:
        result["public_definitions"] = {name: definitions[key] for name, key in compacted["public_definitions"].items()}
    result["configs"] = {label: dict(value, catalogue={name: definitions[key] for name, key in value["catalogue"].items()})
                         for label, value in compacted["configs"].items()}
    return result


def dumps(value):
    return json.dumps(value, indent=1, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).write_text(dumps(render(args.variant)))
    print("wrote", args.out, file=sys.stderr)


if __name__ == "__main__":
    main()
