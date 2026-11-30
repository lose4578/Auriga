"""v4 integration: w34_profile='v4a' (v4a-trim) together with the v4b base-contract switches.

Both sets are default off and were gated separately; this checks that they compose: the v4a
robot_action options and the v4b TCP descriptions coexist, the v4b switches change only the
tools they own, and the catalogue states one TCP value.
Run with PYTHONPATH=tests (imports sibling fixtures by bare name).
"""
import json
import re
import unittest

from test_robocoliseum_base_contract import Case
from test_robocoliseum_w34_profile import V4A

V4B = dict(tcp_contract=True, urdf_on_request=True, geometry_contract=True)
# Tools whose text tcp_contract/urdf_on_request own; geometry_contract also rewrites the G2
# geometry, depth and camera tool texts (cam_head -> head), so it is checked on its own below.
TCP_TOOLS = {"robot_action", "robot_information"}


class V4IntegrationTests(Case):
    def test_v4a_and_v4b_compose_in_robot_action(self):
        tools = self.catalogue(self.harness(**V4A, **V4B))
        properties = tools["robot_action"]["inputSchema"]["properties"]
        stage = properties["stages"]["items"]["properties"]
        # v4a: slim ik options (bound offered, per-call alternative lists gone).
        self.assertIn("ik_seed_max_joint_change_rad", properties)
        self.assertIn("max_alternatives", properties)
        self.assertFalse({"alternative_tilt_deg", "alternative_yaw_deg"} & set(properties))
        # Switches kept off in v4 add nothing.
        self.assertNotIn("eef_reference", properties)
        self.assertNotIn("path", properties)
        self.assertNotIn("until_still", stage)
        # v4b: one TCP in the stage descriptions and the whole catalogue.
        self.assertIn("[0, 0, 0.14845]", stage["tool_offset_local_m"]["description"])
        catalogue = json.dumps(list(tools.values()))
        self.assertNotIn("0.14308", catalogue)
        self.assertEqual(set(re.findall(r"0\.14\d+", catalogue)), {"0.14845"})
        self.assertIn("urdf", tools["robot_information"]["inputSchema"]["properties"]["section"]["enum"])

    def test_v4b_on_top_of_v4a_changes_only_its_own_tools(self):
        v4a = self.catalogue(self.harness(**V4A))
        tcp = self.catalogue(self.harness(**V4A, tcp_contract=True, urdf_on_request=True))
        both = self.catalogue(self.harness(**V4A, **V4B))
        self.assertEqual(set(v4a), set(both))
        changed = {name for name in v4a if json.dumps(v4a[name]) != json.dumps(tcp[name])}
        self.assertEqual(changed, TCP_TOOLS)
        # geometry_contract never touches robot_action and leaves robot_contact_overlay unchanged.
        self.assertEqual(json.dumps(tcp["robot_action"]), json.dumps(both["robot_action"]))
        if "robot_contact_overlay" in v4a:
            self.assertEqual(json.dumps(v4a["robot_contact_overlay"]), json.dumps(both["robot_contact_overlay"]))
        self.assertNotIn("env_origin", json.dumps(both["geometry_query"]))
        # Outside the two TCP descriptions, robot_action is the v4a schema unchanged.
        strip = lambda tool: {key: value for key, value in tool["inputSchema"]["properties"].items() if key != "stages"}
        self.assertEqual(json.dumps(strip(v4a["robot_action"])), json.dumps(strip(both["robot_action"])))

    def test_robot_information_default_under_both(self):
        harness = self.harness(vendor=True, **V4A, **V4B)
        default = harness.robot_information("default")
        self.assertNotIn("urdf", default)
        self.assertIn("tcp", default)
        self.assertIn("urdf_note", harness.robot_information("urdf"))


if __name__ == "__main__":
    unittest.main()
