# RoboColiseum kinematic reference

`g2_goal.yaml` is copied without modification from
`DAGroup-PKU/PyRUA-Lean`, commit
`a8ed9fab9084c971d684136faf6d21e1afabd5b0`, at
`src/pyrualean/hosts/robocoliseum_ik/g2_goal.yaml`.
The upstream Apache-2.0 license is included as `LICENSE-PyRUA-Lean.txt`.

The configuration uses GenieSim's vendor `ik_solver` and G2 robot chain,
with velocity, acceleration and jerk regularization disabled for goal-pose
planning. It does not change native simulator controllers or task scoring.
The deployed configuration explicitly selects this file; the adapter's default
remains the vendor `g2_solver.yaml`. Both modes report their objective and the
caller's effective tolerances, verify FK residuals, and reject out-of-range
solutions before physical execution.

The vendor wheel and robot URDF are external native dependencies, pinned to the
selected GenieSim revision. They are not silently downloaded during import.
This configuration does not establish collision avoidance or measured physical
accuracy, which require independent native evidence.

Tool-centre geometry is deliberately not inferred from this IK-only URDF:
the pinned PyRUA code uses 0.143 m, its full URDF centre link is 0.14308 m, and
Agent2Act records 0.14845 m from a particular USD asset. The running benchmark
simulator measures 0.14845 m (Fabric `gripper_*_center_link` in `arm_*_end_link`,
see `docs/development/robocoliseum.md`). Auriga's grasp-point
conversion requires an explicit local flange-to-contact offset. A mounted scoop
must use its own verified transform.

## Native control bindings

`native-control-G2_omnipicker.json` and
`native-control-G2_omnipicker_scoop.json` contain robot joint names, native axes,
parent/child links and physical limits extracted independently from the frozen
GenieSimAssets `robot_fix.usda` and `robot_scoop.usda` compositions. They are
mechanical measurements of those definitions, not copies of the IK solver's
whole-body limits. The five waist joints and head yaw range differ between the
IK reference and the mounted robot. Never transform observed joint values by
guessing signs or clip them to the IK reference's bounds.

Regenerate a binding using `scripts/robocoliseum_native_control_binding.py`
under the native interpreter with its USD libraries available. Supply
`--genie-root`, `--assets-root`, `--robot-config`, `--output` and a separate
private `--provenance` output. This only opens the robot USD: it does not start
Kit, physics, a model or a task. The provenance output contains source digests
and the independent USD/URDF comparison; it is not actor input. Each deployment
must bind the exact native robot configuration and matching asset snapshot.

The policy reads these limits for admission and reports them through
`robot_information`. The arm solver still uses its own vendor URDF and the
observed frame transform; the native robot reference URDF supplies the public
joint tree. A control binding is neither collision validation nor calibration
of a gripper or scoop contact point.

`native-control-G2_crsB_90d.json` is the binding for the Season II finemanip
robot (Genie Sim 3.6 `G2_crsB_90d.json`, G2 crsB arms with the CTEK 90-degree
jaw; `robocoliseum.embodiment_profile='g2_crsb_90d'`). It was generated with the
unchanged script above (USD 0.26.11, the Genie Sim environment's interpreter)
with `--genie-root <Genie Sim 3.6 checkout>` (083793f) `--assets-root
<3.6 assets> --robot-config G2_crsB_90d.json`; the
private provenance stayed outside the repo. File sha256
`30e44a1584605328493569d7e5dd3a135a6a08cd4b9feb69bc158908e3febefd`. Sources:

- `assets-v36/robot/G2_crsB_90d/robot_fix.usda` `345703afc26221c8882c4417da756b4568262813e2a6a5f7f97c3eae8024ac7a`
- `configuration/robot_base.usd` `93d4513f3fd4c7c326f843730a8b3c29c36261ca1dae42c07cb17f950beebb46`
- `configuration/robot_robot.usd` `629915c22b83e3ba1ab1531a97e6f105e4405d6b01def8176fd34084cfae16c6`
- `configuration/robot_physics.usd` `46a16384a2e5ef6ba7b2ad0d3e2cd64cac2c78dbb30b7096c0b7910b32d263e4`
- `configuration/robot_sensor.usd` `d32e25c7daf3f7fdd008086f37e7f95dd2198a1bf94068c72defd7fdf81053f3`
- `app/robot_cfg/G2_crsB_90d.json` `7082eb6720e776164c6e39554b191fe7912542f8e817d60a2cbc0e8f207c9262`
- `app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf` `168d201bac93227fc5de1947c2247bb5aaedd5cd8d70c77db24f157b6fb61287`

USD and URDF limits agree. The arm limits are narrower than the OmniPicker
G2's (j7 ±1.5359, j4 [-2.4959, 1.0123]) and the arm links differ, so this
profile also replaces the IK-SDK `G2_NO_GRIPPER.urdf` (5.7 cm FK error on this
arm) with the crsB URDF for IK; `g2_goal.yaml` is unchanged (same link names).
The wbc variant (`G2_crsB_90d_wbc.json`, `robot_full_body_collision.usda`) needs
its own binding.
