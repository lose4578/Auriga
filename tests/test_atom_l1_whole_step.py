"""wall_oss.atom_l1_whole_step (default true) and wall_oss.atom_l1_whole_step_narrow_own (default false) at gate
atom_l1_v1: planner-facing texts only. Whole-step is in force at gate atom_l1_v1 with adapter atom and
atom_level_updates gripper, two motions per call with hold items and atom_l1_use not 'every' (automatic: suited), so
the gripper defaults run it; it has no effect anywhere else. In force, the texts, the field help and the examples are
byte-identical to those of the code the evaluated runs used (d175f88 with atom_l1_open_sequence,
atom_l1_whole_step and atom_l1_whole_step_noreason on and atom_l1_use suited; with narrow_own as well, 4c6fabf with
atom_l1_whole_step_narrow_own on). Off (or not in force), every text, schema and example is byte-identical to
4826015, in gripper mode and in every other mode.

CPU only: config validation, the settings tuple, the rendered tool definitions and startup guidance (the same path as
builtins.py), and one delegation loop with a fake policy bridge.
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate as gate
from auriga.cortex.context import delegation_gate
from auriga.runtime.tools.definitions import public_definitions
from auriga.runtime.tools.registry import validator_for
from test_atom_l1_gripper import (GRASP, HOLD, OLD_CUT, PLACEHOLDER, SUB, LoopCheck, closing, digest_of, ends,
                                  rendered)
from test_policy_delegation import DelegationFixture, FakeMonitor

PRESET = Path(__file__).resolve().parents[1] / "configs" / "atom-l1-single-motion.json"
EVALUATED_PRESET = Path(__file__).resolve().parents[1] / "configs" / "atom-whole-step-evaluated.json"
MON = dict(monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key", server_url="ws://h:1")
GRIPPER = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice", atom_level_updates="gripper")
ATOM_L1 = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice")
LEVELS = dict(adapter="atom", gate="atom_levels_v1", instruction_levels="model_choice")
# The wall_oss settings of the evaluated runs (without the interpreter path and the three whole-step switches of the
# evaluated code, atom_l1_open_sequence, atom_l1_whole_step and atom_l1_whole_step_noreason, all true there, and
# without atom_l1_use, suited there).
EVALUATED = dict(GRIPPER, atom_memory="episode", atom_global_task="send", atom_per_call_omit=True,
                 atom_recent_mode="auto", atom_l1_min_motions=2, atom_l1_hold_steps=24, atom_l1_post_close_steps=0,
                 atom_l1_max_close_settle_rows=2, atom_l1_max_open_settle_rows=2, atom_l1_settle_within_chunk=True,
                 atom_l1_physical_close_check=False, atom_l1_monitor_every_chunks=1, replan_steps=24,
                 call_budget_fraction=0.8, call_budget_max_steps=144, default_policy_steps=200, max_policy_steps=400,
                 monitor_every_chunks=3, monitor_model="gpt-6.2-sol", monitor_takeover_consecutive=1,
                 monitor_timeout_s=120.0, timeout_s=120.0)
# Of these, the values that differ from the defaults in gripper mode; everything else is the default.
RUN = dict(GRIPPER, atom_memory="episode", call_budget_max_steps=144, monitor_every_chunks=3,
           monitor_model="gpt-6.2-sol", timeout_s=120.0)


def config(**values):
    return Config.from_dict(dict(features=dict(wall_oss=True), wall_oss={**MON, **values}))


def variant(key):
    """The evaluated run's settings for a digest key: 'pure' (gripper mode, every other value the default) or
    (atom_global_task, atom_l1_post_close_steps, atom_per_call_omit, atom_memory, atom_l1_hold_steps)."""
    if key == "pure":
        return dict(GRIPPER)
    task, post_close, omit, memory, hold = key
    return dict(RUN, atom_global_task=task, atom_l1_post_close_steps=post_close, atom_per_call_omit=omit,
                atom_memory=memory, atom_l1_hold_steps=hold)


def preset():
    return json.loads(PRESET.read_text())["wall_oss"]


# Other modes (none, pickplace_v9, atom_levels_v1, atom_l3l2_v1, atom_l1_v1 fixed, the single-motion preset, two
# motions without hold items): whole-step is not in force, with the option at its default or false.
OTHER_MODES = {
    "none": {}, "pickplace_v9": dict(gate="pickplace_v9"),
    "levels-delegation": dict(LEVELS), "levels-episode": dict(LEVELS, atom_memory="episode"),
    "levels-supervisor": dict(LEVELS, atom_memory="episode", atom_level_updates="supervisor"),
    "l3l2": dict(adapter="atom", gate="atom_l3l2_v1", instruction_levels="l3_l2", atom_memory="episode"),
    "l1-fixed-delegation": dict(ATOM_L1), "l1-fixed-episode": dict(ATOM_L1, atom_memory="episode"),
    "l1-fixed-suited": dict(ATOM_L1, atom_memory="episode", atom_l1_use="suited"),
    "l1-fixed-every": dict(ATOM_L1, atom_memory="episode", atom_l1_use="every"),
    "l1-fixed-suited-omit": dict(ATOM_L1, atom_memory="episode", atom_l1_use="suited", atom_global_task="omit",
                                 atom_per_call_omit=False),
    "l1-fixed-evaluated-other": {key: value for key, value in EVALUATED.items()
                                 if not key.startswith("atom_l1_") and key not in ("atom_level_updates", "replan_steps")},
    "preset": "preset", "preset-suited": dict(atom_l1_use="suited"),
    "preset-suited-episode": dict(atom_l1_use="suited", atom_memory="episode", atom_global_task="omit"),
    "gripper-min2-nohold": dict(GRIPPER, atom_l1_hold_steps=0),
    "gripper-min2-nohold-suited": dict(GRIPPER, atom_l1_hold_steps=0, atom_l1_use="suited"),
}


def other_mode(name):
    values = OTHER_MODES[name]
    return preset() if values == "preset" else dict(preset(), **values) if name.startswith("preset") else dict(values)


# sha256 (test_atom_l1_gripper.digest_of: the robot_policy_delegate definition + startup guidance) rendered by
# ``rendered(config(...))`` on the unmodified trees, keyed as ``variant``:
# * D175F88_DIGESTS: d175f88 with the variant plus atom_l1_use suited, atom_l1_open_sequence, atom_l1_whole_step and
#   atom_l1_whole_step_noreason true ('pure': plus the 4826015 gripper defaults set explicitly, min motions 2, hold
#   steps 24, post-close 0, replan steps 24, a check every chunk, settle rows 2 / 2, settle within the chunk, no
#   measured-jaw check); d175f88 and 4c6fabf render the same bytes for these;
# * D4C6FABF_DIGESTS: 4c6fabf with the same plus atom_l1_whole_step_narrow_own true;
# * D4826015_DIGESTS: 4826015 with the variant and atom_l1_use unset ('every') or 'suited';
# * D4826015_OTHER_MODE_DIGESTS: 4826015 with ``other_mode(name)``.
D175F88_DIGESTS = {
    ('omit', 0, False, 'delegation', 24): '8ce66429dee679014247d9d368a5906a7bbedaf21f3345474f7d87edefb6e69d',
    ('omit', 0, False, 'episode', 24): '7830330bd43b65e34571812381de356cc3f111e74825cbe0a1b59c2859c60101',
    ('omit', 0, True, 'delegation', 24): '62ae6e8efc0905b7c96534d2f98d707f349a0cde675f592fca45c53aed1e571a',
    ('omit', 0, True, 'episode', 24): '1d6dbd4b143198bad28513f0a7283f669d2cca0d34ae468e6e6c09fe220570ee',
    ('omit', 24, False, 'delegation', 24): '47747b8596d5855c9c42301b5b2e7b2a38f8957e0b80edf2a3ee0235732d7b86',
    ('omit', 24, False, 'episode', 24): '3f565aa6f65354bc5e7415bb3cfa84907e40ba26d5e9ab75105d5d5b96f9c9e4',
    ('omit', 24, True, 'delegation', 24): 'c4d3efa640a373145e527690a2240687344a1bdaa89abad1406b7070afbfc17a',
    ('omit', 24, True, 'episode', 24): 'c90b2a7f60983d44ff4878bf6cabed652cdc6ad03e02837aab06d27afd552736',
    ('send', 0, False, 'delegation', 24): '1f159958b0b8b9df2cbf625b996a847afb3b660077fc69ab117f5c88b2cde7af',
    ('send', 0, False, 'episode', 24): '386b4f04f55886fff4ad55f923fbe70f21f42d67b345369bc7054ec329490a69',
    ('send', 0, True, 'delegation', 24): 'fa59946b101e04ca580151234ee6c6bcbe8e1ebdd0cfb359911f172c764dfc5e',
    ('send', 0, True, 'episode', 24): '387bc8b92033224b0fa367b64671eded1444c4b4fe447fc2613b45779dad29e8',
    ('send', 24, False, 'delegation', 24): '33274276dc923ccbeb63b47b245b8154145e703a59f863bad3ab412d95eb2c44',
    ('send', 24, False, 'episode', 24): 'a3cfa69603ae3dd1dc8dd734fde1295b13037029055aa0cdfc4020855b20a266',
    ('send', 24, True, 'delegation', 24): '4c6b95d2bb15e627b4d08ec38e1bfbf4adf05eec26bab366a62a5c661366e3d1',
    ('send', 24, True, 'episode', 24): 'd9bc05b2d70e7a7ecd1e77c4ac63339e89147233ba0d3ae567a86e77a7224c11',
    ('send', 0, True, 'episode', 12): 'b716b9e90d8fa1b4ebfe58e1889d41587cbb761c15812ff292835425994c4763',
    ('omit', 24, False, 'delegation', 12): 'b22abeb2ec80a5e1fbfb35afc8b72e53d7620e149f2d723efcc42d05ed522d61',
    'pure': 'ab96a388740b096f09d431eebbb01d374778d245e3671ed1f048421292409154',
}
D4C6FABF_DIGESTS = {
    ('omit', 0, False, 'delegation', 24): 'f76b36cf508aebfa84577768b916ff6603e1a2a5e67674f0f3c035fc1200fcd7',
    ('omit', 0, False, 'episode', 24): '9a5091acf082aaf0a24044b370bbb036af32f4e8da9e59b81deccc81a7a78d6d',
    ('omit', 0, True, 'delegation', 24): '8a0d0c9f1449623b019e168d2290db1d2aad3ac30678256d53e645c652b29b35',
    ('omit', 0, True, 'episode', 24): 'addb4da0a1369f55eb88adfd44eb0de8c8616319cf86e887b3d018768aeed636',
    ('omit', 24, False, 'delegation', 24): '9b7ad30195af9388b343947d0be03f0f5e602fa83b090d77d2db84a1af099d5f',
    ('omit', 24, False, 'episode', 24): '0a91e4fbed976f2901488856500746fb01ceaab3a203d00060803dad65860610',
    ('omit', 24, True, 'delegation', 24): '3111b6d12bcf4a9318562b5cb4730d8bbcc7f599423da8df37d2a5527b1860a9',
    ('omit', 24, True, 'episode', 24): '2950f41db6b04bb8611bd157a3ccda3f7cb9b85b5a3068b51c0e780601bc26b3',
    ('send', 0, False, 'delegation', 24): 'a39832782dd15d54b5dc193b58cdd9d35801549260ecaf7ed34f28fcb3784f15',
    ('send', 0, False, 'episode', 24): '1b169eaa4e77328228524e61f46977b2be3e4fa518526a1e05cb72122f19dac8',
    ('send', 0, True, 'delegation', 24): '87f3df4226e65bcccbf4ce26b81b655b6a466ee7de963c66b228ff91ae120ef7',
    ('send', 0, True, 'episode', 24): 'e2536114e12563f3ec6d66905938fe58418e0d34c642e565e329b7aadc712e2a',
    ('send', 24, False, 'delegation', 24): '34ab1aa3d4a671ea29c66a305d3268f6ee6adf76019707d265574566d38cf706',
    ('send', 24, False, 'episode', 24): '6cee27289774e748038d879bef04228ef1080a7c2fd58006a29b999831ba9799',
    ('send', 24, True, 'delegation', 24): 'fb848f196503e76f11082fe350927ce368ba4794e1a7c53464c0920a9bfe8756',
    ('send', 24, True, 'episode', 24): '136945acd1290952d52ff1925dbe0a3fe14c45ff3921415a9ddcc11283931bd2',
    ('send', 0, True, 'episode', 12): '9805c4dc109ccdbc73b113d7c0de59efb8a2af69a43c5209d94726a386720416',
    ('omit', 24, False, 'delegation', 12): '46a2b90cfee4f7e325c51c7619b028851f97a2d42613009c44ef8d6c0210fa8e',
    'pure': 'bcf3e104f197afaab6e09c5217c602accf10a57a1e480ba92caf7d99cfab98fd',
}
D4826015_DIGESTS = {
    ('every', ('omit', 0, False, 'delegation', 24)): '8ba4c05e4756f07478d8705d5f3f6a408e8fa92dfb6230178a60d0c4311b42da',
    ('every', ('omit', 0, False, 'episode', 24)): '71acd859e5d96bfe65a82e85355eaadba1462f3dd46976136420e7c17a0bc733',
    ('every', ('omit', 0, True, 'delegation', 24)): 'a31cd1f3c1bb987c3b64b0e5356f62292236ec817921fba5208a14e4bda4721b',
    ('every', ('omit', 0, True, 'episode', 24)): '732443e8ae69dec81876533cfb69e543c769f384defa8e6ec3d13cc71d554c20',
    ('every', ('omit', 24, False, 'delegation', 24)): 'ca96b1613667c3e270479905e72d9b8518c7c4bcb110cde6c94afae33144b3df',
    ('every', ('omit', 24, False, 'episode', 24)): 'e234e8a7de8268d818d76a814db1ff97e3ffcc8ecb8cc3a567e97967bd0215f8',
    ('every', ('omit', 24, True, 'delegation', 24)): 'ea62bc91a1306e34ac5a5d517c053b9bedf819c60eb1d06ecf3afa415656935e',
    ('every', ('omit', 24, True, 'episode', 24)): 'b319cf1815cd00694a9efd8662856230429bf653f388a77797600242731f805d',
    ('every', ('send', 0, False, 'delegation', 24)): 'a3ad6efdb3dbf83eb1953990a8edf925a676de5e4f73f6aa98ac01915a19dc23',
    ('every', ('send', 0, False, 'episode', 24)): 'e453bae66a22fe19f98e21a1a5a9c74ead5942972e7219091ae33d9970b3e549',
    ('every', ('send', 0, True, 'delegation', 24)): 'c5ef035285c44dccf2842cca4aadda8943ae0eb177a74f87f4f173549824632f',
    ('every', ('send', 0, True, 'episode', 24)): 'e9931d90567bdab8b265a83ca938d1e0762b0a2789785614bdb33cf00c2fd889',
    ('every', ('send', 24, False, 'delegation', 24)): '73d728279f9e8036cf440f3d206276c88dac44d19607c6998fcaa4caf4da7cc7',
    ('every', ('send', 24, False, 'episode', 24)): '248369ac1a68c4cea4b9abe9a6cf87eeaedeef0ccac7cee4211a28b7cf3f9ce5',
    ('every', ('send', 24, True, 'delegation', 24)): '634dc77c48f5b864dfcb637bf0550cdfd51eeffbd7b7609e3697ea5664d71e33',
    ('every', ('send', 24, True, 'episode', 24)): '330e8ff88685a65371aa84232fd9143e43f18cdaa02eb0f9c154a74b0e5afb4a',
    ('every', ('send', 0, True, 'episode', 12)): '05344afc65d483d033b79d11750d728c77a6d2c911b6700c1513b4771503b63f',
    ('every', ('omit', 24, False, 'delegation', 12)): '650d17887c4e2193879e6b4e721d195cb9014c39d2f29690917d4a1060c2ceb8',
    ('every', 'pure'): '1fec4ee4e40fab00e5b9740b2db6b986b52a4eef4d1ea8da1f6ded0705005f47',
    ('suited', ('omit', 0, False, 'delegation', 24)): '0e1c3b145cec3c24d87de15916e5a66b8cf541c8e19a89985d058fe29e870e21',
    ('suited', ('omit', 0, False, 'episode', 24)): 'fae6e7b3bdbae8ddc324c659a0932dcf5477492402a70cb958631fe22d5f02a6',
    ('suited', ('omit', 0, True, 'delegation', 24)): '9ce13002eaf7a8f328e357332a45d1402c31a6dee6ee03e40537537ed2916718',
    ('suited', ('omit', 0, True, 'episode', 24)): '12f4f7ab7ca2dcb930d25344d2fb3111cfd40f1614a1c9bee92244eebed43dda',
    ('suited', ('omit', 24, False, 'delegation', 24)): 'daf51a73fff31bbc1665248ee8d47f4b32241bfbeb39cd2a6e75ef53936fb60a',
    ('suited', ('omit', 24, False, 'episode', 24)): 'e16681977b2891729806d5eea8a8a4eb8ebfbe270c8db18ec910d3e87decbb8e',
    ('suited', ('omit', 24, True, 'delegation', 24)): '4d2d724d34b5bb46a11ebdd3669dcd0357ab752e0ee1ff72817e775fed250912',
    ('suited', ('omit', 24, True, 'episode', 24)): 'c66c932a9dd065d967a005483c8a7dc0e4852bc5844930dd026b99bc92800976',
    ('suited', ('send', 0, False, 'delegation', 24)): 'ecdf19953ac1bb316ce4f47910d3eb6c33f64eb030931e7ac017cf1590f12756',
    ('suited', ('send', 0, False, 'episode', 24)): '819c16422cfeb188d95ccd3306f87e8cfff5778302d48d14502fd77c8dbf4ad1',
    ('suited', ('send', 0, True, 'delegation', 24)): '45f9c9a681b38e3eda5b10d7ff790f84c14f06e1236cc839fc7260ff54dfc8ac',
    ('suited', ('send', 0, True, 'episode', 24)): '20155cb90f44dcaba37574bfa2005093f4e6ff2b0722e1b6ad4e96f2176dd318',
    ('suited', ('send', 24, False, 'delegation', 24)): 'eacb597a4caf3d863b8ec88706235d48d8e327a0f62658c3fbe47705bb874f11',
    ('suited', ('send', 24, False, 'episode', 24)): 'ce016e6a4ed577002ee7e265e7e7f9e02c94bb468b287db2dc36834619abf930',
    ('suited', ('send', 24, True, 'delegation', 24)): '973297f7930093c9a927bffed5940af9edd4f7abb847069dea527be699a43047',
    ('suited', ('send', 24, True, 'episode', 24)): 'a7e514d848d95e541e6bfa631e3dd513d167c689f460f50bd9ce71deb1ddde47',
    ('suited', ('send', 0, True, 'episode', 12)): '8edef413382ae8a0ab4971fe0b3a2de75e8d2ff84829b617a6b3827e391e9485',
    ('suited', ('omit', 24, False, 'delegation', 12)): '2adb02e1a43482b512e57034215b6879dd422acab0445b0931a2250267f3d1d1',
    ('suited', 'pure'): 'de83fb4a6fbd414e0acb2949f3c4390b29cef10962dce3ec744739e8336a10f6',
}
D4826015_OTHER_MODE_DIGESTS = {
    'gripper-min2-nohold': '0852c77555664b3941dda328dcc6d680aac594a1114b52a1b785d0a08d6f4e8d',
    'gripper-min2-nohold-suited': 'dc830b89ff871f7291952c5e9df85bcb56dfa8dbd600fe57eaaa82288b460197',
    'l1-fixed-delegation': '0532d9f079d093f549e21c4e34dc575e9d4da4806ad5ba91c9daf346ce4c301a',
    'l1-fixed-episode': 'cde81235e12eb53075b6a39b008ed20517bb088adf00598d70f19a5af6d58a27',
    'l1-fixed-evaluated-other': 'beff9132c2be50a3f6a74c7e3ae20ac6c285ff04e087b936c805c742498eb914',
    'l1-fixed-every': 'cde81235e12eb53075b6a39b008ed20517bb088adf00598d70f19a5af6d58a27',
    'l1-fixed-suited': '2bcbc6057d70b2004397598a41504de039f15909494ab4d161aabf695a84246b',
    'l1-fixed-suited-omit': 'b03de659884521da61466e4d3315aaa2bc6bd981c5d576da3c07e3cbab070ec7',
    'l3l2': '3ca6ce37a9cb64ca27d7983bf7b885569c154d9776218a746c5244b959aee2f0',
    'levels-delegation': '176f56bcb8cec10ae19b67936fbe0f04f0d04d629d468b19ac568df26329577b',
    'levels-episode': '81d5fd0258671a8ae8923793d60427f618f1ce20c79d20b90e8894c6972e328f',
    'levels-supervisor': 'c7015e8bd19dc3212ffab68f6e25c7ec35f1b9c0a6eba435b2b269d1b12fd128',
    'none': '2b59958c39c08536011e14d3ac10caef1d80186476248bd776f71591d11d2b20',
    'pickplace_v9': 'c3249db483c2f9eb781f982dc2645f80a03ec9248b48d34f386dbb81772cfaf9',
    'preset': 'd15e001759e9f8a08bc0ac52395eafb177fc8d819d11a5889964427d594b1b84',
    'preset-suited': '4c6268b7d82bc125799514d1ced6b03222dd1ec67482cdcb67bc05f3d904c7b2',
    'preset-suited-episode': 'aae14dbc00b54714bec48585823c4737a5d4cfdf94f3858bec6fd587bda087e1',
}

# Verbatim sentences (NOW = without whole-step at atom_l1_use suited, NEW = with it); the digests above cover the rest.
W_ROLE_TOOL = ("You plan and work with your own tools, and you hand arm motions to the policy where it is suited, the "
               "suited motions of one step per call.",
               "You plan and work with your own tools, and you hand arm motions to the policy where it is suited: a "
               "step that handles an object is handed over whole, as an ordered list of motions, one step per call.")
W_SUITED_TOOL = ("The policy is a visuomotor controller trained to carry out manipulation steps from camera images and a "
                 "short text. It does no reasoning: it does not compute, read, count or compare, and it does not check "
                 "its own result. Hand it, whole, a manipulation step that needs no reasoning while it runs: arm "
                 "motions that bring an object you name to an end state you name, whatever kinds of motion it needs. "
                 "Decide everything that needs reasoning yourself before the call (which object, where to, in what "
                 "order). A step whose target must be computed or given as exact numbers, or whose course depends on "
                 "reading, counting or comparing while it runs, you do yourself. The supervisor checks the motions as "
                 "they run and returns the call to you when progress is not as expected. When a call is returned "
                 "before the step is complete, finish that step yourself, and for the rest of the episode do steps "
                 "like it yourself.")
W_SUITED_DEV = ("Hand over whole a manipulation step that needs no reasoning while it runs: arm motions that bring an "
                "object you name to an end state you name, whatever kinds of motion it needs. The policy is a "
                "visuomotor controller trained to carry out manipulation steps; it does no reasoning (it does not "
                "compute, read, count or compare) and does not check its own result, so decide which object, where to "
                "and in what order yourself before the call. Do a step yourself when its target must be computed or "
                "given as exact numbers or its course depends on reading, counting or comparing while it runs. When a "
                "call returns before the step is complete (monitor_takeover, a safety stop, or a result you find "
                "wrong), finish that step yourself, and for the rest of the episode do steps like it yourself.")
W_LIST = "Give all the motions of the step as one list, in the order they are carried out."
W_HOLD = "When the step consists of a single motion, the second item is a hold item:"
W_SEQUENCE = ("Give all the motions of the step in one call, in order: the first motion and up to three next_motions. "
              "The policy runs them one after another under the same sub_task, and only the motion text changes at "
              "each switch, until the last motion has ended, the supervisor ends the call or the step limit is "
              "reached. A motion that ends on close or open switches when that gripper change has happened; a motion "
              "whose arms are all none switches when the supervisor's check finds it done.")
W_NEXT_HOLD = "When the step consists of a single motion, give a hold item:"
# Wording of the texts without whole-step that is gone with it.
REPLACED = ("a grasp of an object that lies or stands free", "loose end tolerance", "re-issue", "retry",
            "Give the motions that follow as one list when",
            "because you continue with your own tools or the next motion depends on what you observe afterwards")
O_TOOL = ("A step whose target must be computed or given as exact numbers, or whose course depends on reading, counting "
          "or comparing while it runs, you do yourself.",
          "A step whose course depends on reading, counting or comparing while it runs, you do yourself.")
O_DEV = ("Do a step yourself when its target must be computed or given as exact numbers or its course depends on "
         "reading, counting or comparing while it runs.",
         "Do a step yourself when its course depends on reading, counting or comparing while it runs.")


def tools_except_delegate(cfg):
    settings = cfg.wall_oss
    monitor = (delegation_gate.monitor_steps(settings), settings.monitor_takeover_consecutive,
               settings.call_budget_fraction)
    return [entry for entry in public_definitions(
        wall_oss_gate=settings.gate, wall_oss_call_budget=delegation_gate.published_budget(settings),
        wall_oss_monitor=monitor, wall_oss_atom=delegation_gate.atom_settings(settings))
        if entry["name"] != "robot_policy_delegate"]


class WholeStepConfigCheck(unittest.TestCase):
    def test_defaults_and_resolution(self):
        settings = Config().wall_oss
        self.assertEqual((settings.atom_l1_whole_step, settings.atom_l1_whole_step_narrow_own, settings.atom_l1_use),
                         (True, False, None))
        for values, (whole, use) in (
                (GRIPPER, (True, "suited")), (dict(GRIPPER, atom_l1_use="suited"), (True, "suited")),
                (dict(GRIPPER, atom_l1_use="every"), (False, "every")),
                (dict(GRIPPER, atom_l1_whole_step=False), (False, "every")),
                (dict(GRIPPER, atom_l1_whole_step=False, atom_l1_use="suited"), (False, "suited")),
                (dict(GRIPPER, atom_l1_hold_steps=0), (False, "every")), (dict(GRIPPER, atom_l1_hold_steps=12), (True, "suited")),
                (preset(), (False, "every")), (dict(preset(), atom_l1_use="suited"), (False, "suited")),
                ({}, (False, "every")), (LEVELS, (False, "every")), (ATOM_L1, (False, "every")),
                (dict(ATOM_L1, atom_l1_use="suited"), (False, "suited"))):
            settings = Config.from_dict(dict(wall_oss=values)).wall_oss
            with self.subTest(values=values):
                self.assertEqual((delegation_gate.atom_l1_whole_step(settings),
                                  delegation_gate.atom_l1_use(settings)), (whole, use))
                atom = delegation_gate.atom_settings(settings)
                self.assertEqual(len(atom), 10 if whole else 9)
                self.assertEqual(atom[4], use)
                self.assertIs(delegation_gate.whole_step(atom), whole)
                self.assertIs(delegation_gate.whole_step_narrow_own(atom), False)
        settings = Config.from_dict(dict(wall_oss=dict(GRIPPER, atom_l1_whole_step_narrow_own=True))).wall_oss
        self.assertEqual(delegation_gate.atom_settings(settings)[4:], ("suited", 0, True, 2, 24, True, True))
        self.assertIs(delegation_gate.atom_l1_whole_step_narrow_own(settings), True)
        self.assertIs(delegation_gate.whole_step_narrow_own(delegation_gate.atom_settings(settings)), True)

    def test_stub_settings(self):
        # A missing attribute counts as off (atom_l1_use then 'every'), as for the other automatic values.
        self.assertIs(delegation_gate.atom_l1_whole_step(SimpleNamespace(**GRIPPER)), False)
        self.assertEqual(delegation_gate.atom_l1_use(SimpleNamespace()), "every")
        stub = SimpleNamespace(atom_l1_whole_step=True, atom_l1_min_motions=2, atom_l1_hold_steps=24, **GRIPPER)
        self.assertEqual((delegation_gate.atom_l1_whole_step(stub), delegation_gate.atom_l1_use(stub)), (True, "suited"))

    def test_evaluated_settings_are_the_defaults_apart_from_run(self):
        # replan_steps and atom_l1_monitor_every_chunks were set to the values the automatic defaults give.
        automatic = Config.from_dict(dict(wall_oss=RUN)).wall_oss
        self.assertEqual((delegation_gate.replan_steps(automatic),
                          delegation_gate.atom_l1_monitor_every_chunks(automatic)), (24, 1))
        self.assertEqual(Config.from_dict(dict(wall_oss=EVALUATED)),
                         Config.from_dict(dict(wall_oss=dict(RUN, replan_steps=24, atom_l1_monitor_every_chunks=1))))
        defaults = Config.from_dict(dict(wall_oss=GRIPPER)).wall_oss
        self.assertEqual({key: value for key, value in RUN.items() if getattr(defaults, key) != value},
                         {key: value for key, value in RUN.items() if key not in GRIPPER})

    def test_evaluated_preset(self):
        """configs/atom-whole-step-evaluated.json: the gripper mode keys plus the values of the evaluated runs that
        are not defaults; it resolves to the evaluated settings and renders the evaluated texts."""
        values = json.loads(EVALUATED_PRESET.read_text())["wall_oss"]
        self.assertEqual(values, RUN)
        self.assertEqual(Config.from_dict(dict(wall_oss=values)),
                         Config.from_dict(dict(wall_oss=dict(EVALUATED, replan_steps=None,
                                                             atom_l1_monitor_every_chunks=None))))
        settings = config(**values).wall_oss
        self.assertEqual((delegation_gate.replan_steps(settings), delegation_gate.atom_l1_monitor_every_chunks(settings),
                          delegation_gate.atom_l1_use(settings), delegation_gate.atom_l1_whole_step(settings)),
                         (24, 1, "suited", True))
        self.assertEqual(digest_of(config(**values)), D175F88_DIGESTS[("send", 0, True, "episode", 24)])

    def test_snapshot_keeps_the_automatic_value(self):
        document = Config.from_dict(dict(wall_oss=GRIPPER)).to_dict()
        self.assertEqual((document["wall_oss"]["atom_l1_use"], document["wall_oss"]["atom_l1_whole_step"],
                          document["wall_oss"]["atom_l1_whole_step_narrow_own"]), (None, True, False))
        again = Config.from_dict(document).wall_oss
        self.assertEqual((delegation_gate.atom_l1_whole_step(again), delegation_gate.atom_l1_use(again)),
                         (True, "suited"))
        # A snapshot written before the option (atom_l1_use exported as 'every', no whole-step key) keeps its texts.
        old = Config.from_dict(dict(wall_oss=dict(GRIPPER, atom_l1_use="every"))).to_dict()
        del old["wall_oss"]["atom_l1_whole_step"], old["wall_oss"]["atom_l1_whole_step_narrow_own"]
        self.assertIs(delegation_gate.atom_l1_whole_step(Config.from_dict(old).wall_oss), False)

    def test_validation(self):
        pattern = "^wall_oss_atom_l1_whole_step_narrow_own_requires_atom_l1_whole_step$"
        for bad in (dict(GRIPPER, atom_l1_whole_step=False), dict(GRIPPER, atom_l1_use="every"),
                    dict(GRIPPER, atom_l1_hold_steps=0), preset(), {}, LEVELS, ATOM_L1,
                    dict(ATOM_L1, atom_l1_use="suited")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ConfigError, pattern):
                Config.from_dict(dict(wall_oss=dict(bad, atom_l1_whole_step_narrow_own=True)))
        # The switch itself never causes a config error: outside its mode it has no effect.
        for values in ({}, LEVELS, ATOM_L1, preset(), dict(GRIPPER, atom_l1_use="every")):
            for whole in (True, False):
                Config.from_dict(dict(wall_oss=dict(values, atom_l1_whole_step=whole)))
        with self.assertRaisesRegex(ConfigError, "wall_oss_atom_l1_use_suited_requires_adapter_atom_and_gate_atom_l1_v1"):
            Config.from_dict(dict(wall_oss=dict(LEVELS, atom_l1_use="suited")))
        Config.from_dict(dict(wall_oss=dict(LEVELS, atom_l1_use="every")))
        for name, value in (("atom_l1_whole_step", "yes"), ("atom_l1_whole_step", 1),
                            ("atom_l1_whole_step_narrow_own", 1), ("atom_l1_use", "all")):
            with self.subTest(name=name, value=value), self.assertRaises(ConfigError):
                Config.from_dict(dict(wall_oss=dict(GRIPPER, **{name: value})))

    def test_gate_argument_checks(self):
        base = dict(updates="gripper", min_motions=2, hold=24, use="suited")
        for function in (gate.tool_description_l1, gate.developer_text_l1):
            for bad in (dict(base, use="every"), dict(base, hold=0), dict(base, min_motions=1, hold=0),
                        dict(base, updates="fixed", min_motions=1, hold=0)):
                with self.subTest(function=function, bad=bad), self.assertRaisesRegex(
                        ValueError, "atom_l1_whole_step_requires_gripper_min_motions_2_with_hold_and_atom_l1_use_suited"):
                    function(whole_step=True, **bad)
            with self.subTest(function=function), self.assertRaisesRegex(
                    ValueError, "atom_l1_whole_step_narrow_own_requires_atom_l1_whole_step"):
                function(whole_step_narrow_own=True, **base)
            for name in ("whole_step", "whole_step_narrow_own"):
                with self.subTest(function=function, name=name), self.assertRaisesRegex(ValueError, "unsupported_"):
                    function(**{**base, "whole_step": True, name: 1})
            self.assertEqual(function(**base), function(**base, whole_step=False, whole_step_narrow_own=False))


class WholeStepIdentityCheck(unittest.TestCase):
    def test_defaults_render_the_evaluated_texts(self):
        self.assertEqual(len(D175F88_DIGESTS), 19)
        for key, expected in D175F88_DIGESTS.items():
            values = variant(key)
            for extra in ({}, dict(atom_l1_whole_step=True), dict(atom_l1_use="suited"),
                          dict(atom_l1_whole_step=True, atom_l1_use="suited", atom_l1_whole_step_narrow_own=False)):
                with self.subTest(key=key, extra=extra):
                    self.assertEqual(digest_of(config(**values, **extra)), expected)
        self.assertEqual(digest_of(config(**EVALUATED)), D175F88_DIGESTS[("send", 0, True, "episode", 24)])

    def test_narrow_own_renders_the_evaluated_texts(self):
        self.assertEqual(len(D4C6FABF_DIGESTS), 19)
        for key, expected in D4C6FABF_DIGESTS.items():
            with self.subTest(key=key):
                self.assertEqual(digest_of(config(**variant(key), atom_l1_whole_step_narrow_own=True)), expected)

    def test_off_renders_the_texts_of_4826015(self):
        self.assertEqual(len(D4826015_DIGESTS), 38)
        for (use, key), expected in D4826015_DIGESTS.items():
            options = ((dict(atom_l1_whole_step=False), dict(atom_l1_use="every"),
                        dict(atom_l1_use="every", atom_l1_whole_step=False)) if use == "every"
                       else (dict(atom_l1_use="suited", atom_l1_whole_step=False),))
            for extra in options:
                with self.subTest(use=use, key=key, extra=extra):
                    self.assertEqual(digest_of(config(**variant(key), **extra)), expected)

    def test_other_modes_render_the_texts_of_4826015(self):
        self.assertEqual(set(D4826015_OTHER_MODE_DIGESTS), set(OTHER_MODES))
        for name, expected in D4826015_OTHER_MODE_DIGESTS.items():
            for extra in ({}, dict(atom_l1_whole_step=False), dict(atom_l1_whole_step=True)):
                cfg = config(**other_mode(name), **extra)
                with self.subTest(name=name, extra=extra):
                    self.assertIs(delegation_gate.atom_l1_whole_step(cfg.wall_oss), False)
                    self.assertEqual(digest_of(cfg), expected)

    def test_other_tools_are_unchanged(self):
        for key in D175F88_DIGESTS:
            values = variant(key)
            off = tools_except_delegate(config(**values, atom_l1_whole_step=False))
            for extra in ({}, dict(atom_l1_whole_step_narrow_own=True)):
                with self.subTest(key=key, extra=extra):
                    self.assertEqual(tools_except_delegate(config(**values, **extra)), off)


class WholeStepTextCheck(unittest.TestCase):
    def test_sentences(self):
        for key in D175F88_DIGESTS:
            values = variant(key)
            (item, developer), (base, base_developer) = (rendered(config(**values)),
                                                         rendered(config(**values, atom_l1_use="suited",
                                                                         atom_l1_whole_step=False)))
            text, schema = item["description"], json.dumps(item["inputSchema"], ensure_ascii=False)
            blob = text + developer + schema
            with self.subTest(key=key):
                self.assertIsNone(PLACEHOLDER.search(blob), PLACEHOLDER.search(blob))
                self.assertEqual(text.count(W_ROLE_TOOL[1]), 1)
                self.assertEqual(base["description"].count(W_ROLE_TOOL[0]), 1)
                self.assertEqual(text.count(W_SUITED_TOOL), 1)
                self.assertEqual(developer.count(W_SUITED_DEV), 1)
                for value in (text, developer):
                    for sentence in (W_LIST, W_HOLD, W_SEQUENCE):
                        self.assertEqual(value.count(sentence), 1, sentence)
                    for fragment in REPLACED:
                        self.assertNotIn(fragment, value)
                self.assertIn(W_NEXT_HOLD, item["inputSchema"]["properties"]["next_motions"]["description"])
                self.assertNotIn("Grasp the <object>", item["inputSchema"]["properties"]["left_arm_motion"]["description"])
                self.assertEqual(item["inputSchema"]["examples"], [dict(e) for e in gate.EXAMPLES_L1_GRIPPER_WHOLE])
                validator = validator_for(item["inputSchema"])
                for example in item["inputSchema"]["examples"]:
                    self.assertEqual(list(validator.iter_errors(example)), [])
                for name in ("RoboDojo", "atom_l1_", "whole_step", "max_policy_steps"):
                    self.assertNotIn(name, blob)
                # The schema apart from the field help and the examples is the one without whole-step.
                strip = lambda schema: json.loads(json.dumps(schema, sort_keys=True), object_hook=lambda node: {
                    k: v for k, v in node.items() if k not in ("description", "examples")})
                self.assertEqual(strip(item["inputSchema"]), strip(base["inputSchema"]))

    def test_narrow_own_changes_one_sentence_each(self):
        for key in D175F88_DIGESTS:
            values = variant(key)
            (item, developer), (base, base_developer) = (rendered(config(**values, atom_l1_whole_step_narrow_own=True)),
                                                         rendered(config(**values)))
            with self.subTest(key=key):
                self.assertEqual(item["description"], base["description"].replace(*O_TOOL))
                self.assertEqual(developer, base_developer.replace(*O_DEV))
                self.assertEqual(base["description"].count(O_TOOL[0]), 1)
                self.assertEqual(base_developer.count(O_DEV[0]), 1)
                self.assertEqual({k: v for k, v in item.items() if k != "description"},
                                 {k: v for k, v in base.items() if k != "description"})

    def test_verbatim_constants(self):
        self.assertEqual(gate.WHOLE_STEP_TOOL[0], W_ROLE_TOOL)
        self.assertEqual(gate.WHOLE_STEP_TOOL[1][1], W_SUITED_TOOL)
        self.assertEqual(gate.WHOLE_STEP_DEVELOPER[1][1], W_SUITED_DEV)
        self.assertEqual(gate.WHOLE_STEP_SEQUENCE, W_SEQUENCE)
        self.assertEqual(gate.WHOLE_STEP_NARROW_OWN_TOOL, (O_TOOL,))
        self.assertEqual(gate.WHOLE_STEP_NARROW_OWN_DEVELOPER, (O_DEV,))


class WholeStepLoopCheck(DelegationFixture):
    """The execution loop is the same with whole-step in force; the call's gate log and episode summary record it."""
    call_policy, events = LoopCheck.call_policy, LoopCheck.events

    def grasp_then_hold(self, **wall_oss):
        # LoopCheck's base pins atom_l1_whole_step false; min motions 2 with hold items and atom_l1_use automatic.
        harness, policy, robot, response = self.call_policy(
            [(closing(10), [1.0] * 32)], FakeMonitor(["takeover"]),
            wall_oss=dict(OLD_CUT, atom_l1_min_motions=2, atom_l1_hold_steps=24, **wall_oss),
            sub_task=SUB, left_arm_motion=GRASP, **ends("close"), next_motions=[HOLD])
        self.assertTrue(response.success, response.data)
        receipt = response.data["receipt"]
        finished = self.events(harness, "policy_delegation.finished")[-1]
        summary = harness.store.read_state("runtime", "policy_delegation")
        run = ([len(action["actions"]) for action in robot.received], policy.levels,
               {key: receipt[key] for key in ("status", "stop_reason", "stop_detail", "policy_steps_used",
                                              "atom_updates", "holds", "motion_ends")})
        return run, finished["gate_log"], summary["calls"][-1]

    def test_records_and_unchanged_execution(self):
        off, off_log, off_entry = self.grasp_then_hold()
        self.assertNotIn("whole_step", off_log)
        self.assertNotIn("whole_step", off_entry)
        on, on_log, on_entry = self.grasp_then_hold(atom_l1_whole_step=True)
        self.assertEqual(on, off)
        self.assertEqual((on_log["whole_step"], on_entry["whole_step"]), (True, True))
        self.assertNotIn("whole_step_narrow_own", on_log)
        narrow, narrow_log, narrow_entry = self.grasp_then_hold(atom_l1_whole_step=True,
                                                                atom_l1_whole_step_narrow_own=True)
        self.assertEqual(narrow, off)
        self.assertEqual((narrow_log["whole_step_narrow_own"], narrow_entry["whole_step_narrow_own"]), (True, True))


if __name__ == "__main__":
    unittest.main()
