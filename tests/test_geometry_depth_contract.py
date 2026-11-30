"""The model-visible geometry/depth contract of each environment.

RoboDojo and RoboCasa configurations publish the main+RoboCasa (a74e905) geometry_query/depth_query catalogue
entries, default public_definitions(), geometry help, depth help/skill_help and RGB-D observation contract byte for
byte; the RoboColiseum Season II submission configuration (also with robocoliseum.geometry_contract on) publishes
the s2-iter2 (ff2208d) ones. The per-robot-frame texts (env_origin or base_link frames, flange_relative,
unsupported ARX-only queries) are selected only by the backend-class fact per_robot_frames
(robot/backends/factory.py), which the RoboColiseum backend declares.

Goldens: tests/fixtures/geometry_depth_contract/, captured read-only from those revisions with
tests/geometry_depth_contract_render.py (its docstring gives the command).
"""
from dataclasses import fields
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from geometry_depth_contract_render import IDENTITY, expand, render

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "geometry_depth_contract"


def geometry_runtime(environment, contact_geometry="off"):
    """A geometry_query runtime of ``environment`` with the default Config otherwise."""
    from auriga.core.config import Config
    base = Config()
    config = SimpleNamespace(**{item.name: getattr(base, item.name) for item in fields(base)})
    config.backend = SimpleNamespace(environment=environment)
    config.robocoliseum = SimpleNamespace(contact_geometry=contact_geometry, geometry_contract=False,
                                          gripper_center_offset_m=0.14845)
    return SimpleNamespace(config=config, scene=None, identity=dict(IDENTITY), image_settings={},
                           capabilities=None, disabled_tools=frozenset())


class GoldenContractTests(unittest.TestCase):
    maxDiff = None

    def check(self, variant, fixture):
        expected = expand(json.loads((FIXTURES / fixture).read_text()))
        actual = expand(render(variant))
        self.assertEqual(list(actual), list(expected))
        sections = [((key,), value) for key, value in expected.items() if key != "configs"]
        self.assertEqual(list(actual["configs"]), list(expected["configs"]))
        sections += [(("configs", label, key), value) for label, config in expected["configs"].items()
                     for key, value in config.items()]
        for path, value in sections:
            shown = actual
            for part in path:
                shown = shown[part]
            with self.subTest(path="/".join(path)):
                self.assertEqual(shown, value)
                self.assertEqual(json.dumps(shown), json.dumps(value))  # key order is model-visible too

    def test_robodojo_and_robocasa_publish_the_main_robocasa_contract(self):
        self.check("robodojo", "robodojo_a74e905.json")

    def test_robocoliseum_submission_publishes_the_s2_iter2_contract(self):
        self.check("robocoliseum", "robocoliseum_ff2208d.json")


class PerRobotFrameVariantTests(unittest.TestCase):
    def test_depth_frame_id_schema_follows_the_variant(self):
        from auriga.perception.depth.depth_runtime import request_schema
        for per_robot_frames, frame in ((False, dict(type="string", enum=["env_origin"], default="env_origin")),
                                        (True, dict(type="string", enum=["env_origin", "base_link"]))):
            schema = request_schema(per_robot_frames=per_robot_frames)
            published = [branch["properties"]["frame_id"] for branch in schema["oneOf"]
                         if "frame_id" in branch["properties"]]
            self.assertEqual(len(published), 5)
            for item in published:
                with self.subTest(per_robot_frames=per_robot_frames):
                    self.assertEqual({key: item[key] for key in frame}, frame)
                    self.assertEqual("default" in item, not per_robot_frames)

    def test_robodojo_depth_help_does_not_depend_on_reported_capabilities(self):
        from auriga.core.config import Config
        from auriga.perception.depth.depth_runtime import DepthRuntime
        from auriga.perception.depth.depth_skills import CATALOG
        replies = []
        for capabilities in (None, {}, dict(robot_model_id="arx-x5", frame_id="env_origin",
                                            tcp_config_id="arx-x5-link6-v1")):
            depth = DepthRuntime(SimpleNamespace(identity=dict(IDENTITY), store=None, scene=None, config=Config(),
                capabilities=capabilities, observation_profile="rgbd_proprio_calibrated_v1", latest=None,
                depth_skills=False))
            replies.append((depth.query(dict(kind="help")), depth.query(dict(kind="skill_help"))))
        self.assertEqual(replies[0], replies[1])
        self.assertEqual(replies[0], replies[2])
        help_reply, skills = replies[0]
        self.assertEqual(help_reply["frame_id"], "env_origin")
        self.assertNotIn("unsupported_queries", help_reply)
        self.assertEqual(skills, dict(depth_derived=True, enabled=False, **CATALOG))

    def test_geometry_help_frame_follows_the_variant(self):
        """The owner (robot/model/geometry.py) describes per-robot frames; handlers.geometry_query publishes the
        env_origin help unless the backend declares per_robot_frames."""
        from auriga.robot.backends import factory
        from auriga.robot.model.geometry import GeometryTools
        from auriga.runtime.tools.handlers import geometry_query

        def reply(environment):
            return geometry_query(geometry_runtime(environment), dict(request=dict(kind="help")), {}).data

        owner = GeometryTools(None).execute(dict(IDENTITY, kind="help"))
        per_robot = reply("robocoliseum")
        self.assertEqual(json.dumps(per_robot), json.dumps(owner))
        self.assertIsNone(per_robot["frame_id"])
        self.assertIn("flange_relative", per_robot["relative_coordinates"])
        self.assertEqual(list(per_robot), ["status", "world_kind", "frame_id", "unit", "common", "requests",
                                           "relative_coordinates", "limitation"])
        unchanged = {key: value for key, value in owner["requests"].items() if key != "triangulate"}
        for environment in ("robodojo", "robocasa", "other-simulator"):
            with self.subTest(environment=environment):
                env_origin = reply(environment)
                self.assertEqual(env_origin["frame_id"], "env_origin")
                self.assertNotIn("relative_coordinates", env_origin)
                self.assertNotIn("base_link", json.dumps(env_origin))
                self.assertIn("value.points_m in env_origin,", env_origin["requests"]["triangulate"])
                self.assertEqual(list(env_origin), ["status", "world_kind", "frame_id", "unit", "common", "requests",
                                                    "limitation"])
                self.assertEqual(list(env_origin["requests"]), list(owner["requests"]))
                self.assertEqual({key: value for key, value in env_origin["requests"].items() if key != "triangulate"},
                                 unchanged)
        # The backend-class fact selects the variant, not the environment name.
        with patch.object(factory, "per_robot_frames", return_value=True):
            self.assertEqual(json.dumps(reply("robodojo")), json.dumps(owner))


class RegisteredContactGeometryGateTests(unittest.TestCase):
    """robocoliseum.contact_geometry='registered' adds G2 gripper_relative only in a RoboColiseum run."""

    def runtime(self, environment):
        return geometry_runtime(environment, contact_geometry="registered")

    def test_robodojo_never_attaches_g2_gripper_geometry(self):
        from auriga.robot.backends.robocoliseum import contact_geometry
        from auriga.runtime.tools.handlers import geometry_query
        with patch.object(contact_geometry, "attach_gripper_relative",
                          side_effect=AssertionError("G2 contact geometry in a RoboDojo run")):
            data = geometry_query(self.runtime("robodojo"), dict(request=dict(kind="help")), {}).data
        self.assertEqual(data["frame_id"], "env_origin")

    def test_robocoliseum_attaches_g2_gripper_geometry(self):
        from auriga.robot.backends.robocoliseum import contact_geometry
        from auriga.runtime.tools.handlers import geometry_query
        with patch.object(contact_geometry, "attach_gripper_relative",
                          side_effect=lambda runtime, request, result: result) as attach:
            data = geometry_query(self.runtime("robocoliseum"), dict(request=dict(kind="help")), {}).data
        attach.assert_called_once()
        self.assertIsNone(data["frame_id"])


if __name__ == "__main__":
    unittest.main()
