"""Extract robot-only control limits from a frozen native USD without starting Kit.

Run under the native interpreter with its USD libraries on PYTHONPATH. The public
binding contains mechanical facts only; source paths and hashes are written to a
separate private provenance file and never form actor input.

Joint groups come from ``GROUPS`` by robot config basename (G2 layout for any
config not listed), in the order the CoRobot payload sends them; Season II robot
branches only add bindings, never edit this script. Prismatic joints (the G1
waist lift) are written with ``type: 'prismatic'`` and ``lower_m``/``upper_m``;
revolute entries keep the original fields. ``--limits urdf_and_usd`` intersects
the USD limits with the URDF limits (the G1 USD reports +-180 degrees on joints
whose URDF range is narrower); the default ``usd`` reproduces the committed G2
bindings byte for byte.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from pxr import Usd, UsdGeom, UsdPhysics

_G2 = dict(arms=[f'idx{base+i}_arm_{side}_joint{i}' for base,side in ((20,'l'),(60,'r')) for i in range(1,8)],
           waist=[f'idx0{i}_body_joint{i}' for i in range(1,6)],
           head=[f'idx{10+i}_head_joint{i}' for i in range(1,4)])
# Robot config basename -> joint groups (arms left then right, waist and head in payload order).
GROUPS = {
    'G2_omnipicker.json': _G2, 'G2_omnipicker_scoop.json': _G2, 'G2_crsB_90d.json': _G2,
    'G2_crsB_90d_wbc.json': _G2, 'G2_crsB_wuji.json': _G2, 'G2_crsB_omnipicker.json': _G2,
    'G1_omnipicker.json': dict(arms=[f'idx{base+i}_arm_{side}_joint{i}' for base,side in ((20,'l'),(60,'r')) for i in range(1,8)],
                               waist=['idx02_body_joint2','idx01_body_joint1'],
                               head=['idx11_head_joint1','idx12_head_joint2']),
    'arx.json': dict(arms=[f'arm_{side}_joint{i}' for side in ('l','r') for i in range(1,7)], waist=[], head=[]),
    'agilex.json': dict(arms=[f'arm_{side}_joint{i}' for side in ('fl','fr') for i in range(1,7)], waist=[], head=[]),
}
LIMIT_MODES = ('usd', 'urdf_and_usd')


def groups_for(robot_config):
    return {name: list(joints) for name, joints in GROUPS.get(robot_config, _G2).items()}


def extract(genie_root, assets_root, robot_config, limits='usd'):
    if limits not in LIMIT_MODES:
        raise ValueError('unknown_limit_mode: '+str(limits))
    config_root = Path(genie_root) / 'source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg'
    if Path(robot_config).name != robot_config:
        raise ValueError('robot_config_must_be_a_basename')
    config_file = config_root / robot_config
    config = json.loads(config_file.read_text())
    usd = Path(assets_root) / config['robot']['robot_usd']
    urdf = config_root / config['robot']['urdf_name'].lstrip('/')
    declared = {node.get('name'): node for node in ET.parse(urdf).getroot().findall('joint')}
    by_child = {node.find('child').get('link'):node for node in declared.values()}
    groups = groups_for(robot_config)
    needed = {name for names in groups.values() for name in names}
    stage = Usd.Stage.Open(str(usd))
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    found = {}
    comparison = []
    for prim in stage.Traverse():
        name = prim.GetName()
        if name not in needed:
            continue
        prismatic = prim.IsA(UsdPhysics.PrismaticJoint)
        if name in found or not (prim.IsA(UsdPhysics.RevoluteJoint) or prismatic):
            raise ValueError('native_control_joint_not_unique_revolute: '+name)
        joint = UsdPhysics.PrismaticJoint(prim) if prismatic else UsdPhysics.RevoluteJoint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(parents)!=1 or len(children)!=1:
            raise ValueError('native_control_joint_requires_two_bodies: '+name)
        if prismatic:  # stage units -> metres
            lo,hi = (joint.GetLowerLimitAttr().Get()*meters_per_unit,joint.GetUpperLimitAttr().Get()*meters_per_unit)
        else:
            lo,hi = (math.radians(joint.GetLowerLimitAttr().Get()),math.radians(joint.GetUpperLimitAttr().Get()))
        usd_limits = [lo,hi]
        node = declared[name]
        if limits == 'urdf_and_usd':
            limit = node.find('limit')
            lo,hi = max(lo,float(limit.get('lower'))),min(hi,float(limit.get('upper')))
        if not math.isfinite(lo+hi) or lo>hi:
            raise ValueError('invalid_native_control_limits: '+name)
        if prismatic:
            found[name] = dict(name=name,type='prismatic',lower_m=lo,upper_m=hi,axis=joint.GetAxisAttr().Get(),
                              parent=parents[0].name,child=children[0].name)
        else:
            found[name] = dict(name=name,lower_rad=lo,upper_rad=hi,axis=joint.GetAxisAttr().Get(),
                              parent=parents[0].name,child=children[0].name)
        parent = node.find('parent').get('link')
        fixed_ancestors = []
        while parent != parents[0].name and parent in by_child and by_child[parent].get('type')=='fixed':
            ancestor = by_child[parent]
            fixed_ancestors.append(dict(name=ancestor.get('name'),origin=ancestor.find('origin').attrib))
            parent = ancestor.find('parent').get('link')
        if parent!=parents[0].name or node.find('child').get('link')!=children[0].name:
            raise ValueError('native_urdf_joint_topology_disagrees: '+name)
        limit = node.find('limit')
        comparison.append(dict(name=name,**{('usd_limits_m' if prismatic else 'usd_limits_rad'): usd_limits},
            **({'limit_mode': limits, 'binding_limits': [lo,hi]} if limits != 'usd' else {}),
            urdf_limits_rad=[float(limit.get('lower')),float(limit.get('upper'))],
            usd_local_pos0=list(joint.GetLocalPos0Attr().Get()),usd_local_pos1=list(joint.GetLocalPos1Attr().Get()),
            usd_local_rot0=str(joint.GetLocalRot0Attr().Get()),usd_local_rot1=str(joint.GetLocalRot1Attr().Get()),
            urdf_axis=node.find('axis').attrib,urdf_origin=node.find('origin').attrib,
            collapsed_fixed_urdf_ancestors=fixed_ancestors))
    if found.keys()!=needed:
        raise ValueError('native_control_joints_missing: '+','.join(sorted(needed-found.keys())))
    public = dict(version=1,robot_config=robot_config,robot_usd=config['robot']['robot_usd'],
                  joint_groups=groups,joints=[found[name] for names in groups.values() for name in names])
    sources = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
               {config_file,urdf,*(Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath)}}
    provenance = dict(created_at=datetime.now(timezone.utc).isoformat(),usd_version=Usd.GetVersion(),
        robot_config=robot_config,sources=sources,comparison=comparison,
        **({'limit_mode': limits} if limits != 'usd' else {}),
        public_binding_sha256=hashlib.sha256(json.dumps(public,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        native_motion_tested=False,kit_started=False,
        interpretation='Limits are read directly from the mounted robot USD, in its native command coordinates. '
                       'The separate vendor arm IK URDF is not a whole-body control specification. '
                       'URDF topology is checked; numerical URDF limits are not substituted for USD values.')
    return public,provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genie-root',required=True)
    parser.add_argument('--assets-root',required=True)
    parser.add_argument('--robot-config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--provenance',required=True)
    parser.add_argument('--limits',choices=LIMIT_MODES,default='usd')
    args=parser.parse_args()
    binding,provenance=extract(args.genie_root,args.assets_root,args.robot_config,args.limits)
    for path,value in ((args.output,binding),(args.provenance,provenance)):
        Path(path).write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    main()
