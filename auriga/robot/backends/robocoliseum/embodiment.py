"""G2 embodiment profiles (``robocoliseum.embodiment_profile``, default ``g2_omnipicker``).

``g2_omnipicker`` is the existing behaviour: Genie's ``ee_type`` must be
``zhiyuan_gripper_omnipicker`` and gripper values pass through unchanged.

``g2_crsb_90d`` is the RoboColiseum 2.0 Season II finemanip robot (Genie 3.6
``G2_crsB_90d.json``: G2 crsB arms with the CTEK 90-degree jaw). Genie sends
``ee_type='zhiyuan_gripper_ctek90d'`` (``benchmark/policy/corobotpolicy.py:104-105``)
and reads and writes the measured/driven outer jaw joint
``idx32/idx72_gripper_*_outer_joint1`` unchanged (``label_state_passthrough`` and
``process_gripper_action_passthrough``, ``infer_post_process.py:75-76, 98-99``).
That joint runs from 0 (open) to -0.91 rad (closed): URDF
``G2_crsB_90D.urdf:1116, 1360`` limits [-0.91, 0], ``benchmark/hooks/pregrasp.py:25``
"[-0.909 (closed), 0.0 (open)]", ``app/controllers/cloth_pin.py:40``. Auriga's G2
gripper convention is the OmniPicker's (-0.785 open, 0 closed), so the jaw
direction is reversed. This profile keeps the Auriga convention everywhere inside
the policy (tool schemas, receipts, gripper_still, command_normalized) and maps
linearly at the two wire sites only: each incoming ``gripper_states`` value and
each outgoing ``left_effector``/``right_effector`` row
(:class:`.protocol.Bridge`). Auriga -0.785 is wire ``open_rad`` (0) and Auriga 0
is wire ``closed_rad`` (-0.91), which is full grip force (the jaw force comes from
the drive's position error; Genie clips nothing in software).

Season II profiles beyond these two (G1, ARX, Agilex, Wuji) are EmbodimentSpecs in
``embodiments/``; :func:`active_spec` returns None for the two profiles above, which
keep every consumer on its unchanged code. ``ee_type``, ``gripper_wire`` and
``model_note`` delegate to the spec for the other profiles.

This module is not part of ``actor_source.SOURCE_FILES``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .contract import GRIPPER_MIN_RAD

DEFAULT_PROFILE = "g2_omnipicker"
PROFILES = ("g2_omnipicker", "g2_crsb_90d")
EE_TYPES = {"g2_omnipicker": "zhiyuan_gripper_omnipicker", "g2_crsb_90d": "zhiyuan_gripper_ctek90d"}
# Genie 3.6 robot configs this profile may drive (the wbc variant has its own robot USD and binding).
NATIVE_ROBOT_CONFIGS = {"g2_crsb_90d": ("G2_crsB_90d.json", "G2_crsB_90d_wbc.json")}


@dataclass(frozen=True)
class GripperWire:
    """Linear map between Auriga gripper radians and a native jaw joint."""
    open_rad: float
    closed_rad: float
    width: ClassVar[int] = 1  # native values per side (EffectorSpec.wire_width)

    def __post_init__(self):
        if not self.closed_rad != self.open_rad:
            raise ValueError("g2_gripper_wire_open_equals_closed")

    def to_internal(self, wire):
        """Native jaw radians -> Auriga radians, clamped to [-0.785, 0]."""
        fraction_closed = (float(wire) - self.open_rad) / (self.closed_rad - self.open_rad)
        return min(0., max(GRIPPER_MIN_RAD, GRIPPER_MIN_RAD * (1. - fraction_closed)))

    def to_wire(self, internal):
        """Auriga radians -> native jaw radians (no clipping; the native joint limit clamps)."""
        fraction_closed = 1. - float(internal) / GRIPPER_MIN_RAD
        return self.open_rad + (self.closed_rad - self.open_rad) * fraction_closed

    def states(self, values):
        """Native [left, right] gripper_states -> Auriga radians (EffectorSpec wire interface)."""
        return [self.to_internal(x) for x in values]

    def reply(self, reply):
        """A reply dict with its effector rows in native units; other keys unchanged."""
        mapped = dict(reply)
        for name in ("left_effector", "right_effector"):
            if name in mapped:
                mapped[name] = [[self.to_wire(row[0])] for row in mapped[name]]
        return mapped

    def describe(self):
        return dict(mapping="linear", native_open_rad=self.open_rad, native_closed_rad=self.closed_rad,
                    auriga_open_rad=GRIPPER_MIN_RAD, auriga_closed_rad=0.)


def profile(rc):
    return getattr(rc, "embodiment_profile", DEFAULT_PROFILE) or DEFAULT_PROFILE


def active_spec(rc):
    """None for the two G2 profiles above (unchanged code paths); the EmbodimentSpec otherwise."""
    if profile(rc) in PROFILES:
        return None
    from .embodiments import active_spec as registry_active_spec
    return registry_active_spec(rc)


def ee_type(rc):
    spec = active_spec(rc)
    if spec is not None:
        return spec.ee_type
    return EE_TYPES[profile(rc)]


def gripper_wire(rc):
    """None for the OmniPicker (values pass through); a GripperWire otherwise."""
    spec = active_spec(rc)
    if spec is not None:
        return spec.effector.wire
    if profile(rc) == "g2_crsb_90d":
        return GripperWire(float(getattr(rc, "gripper_wire_open_rad", 0.)),
                           float(getattr(rc, "gripper_wire_closed_rad", -.91)))
    return None


def model_note(rc):
    """robot_information text for a non-default profile (None for the OmniPicker)."""
    spec = active_spec(rc)
    if spec is not None:
        return spec.note(rc)
    if profile(rc) != "g2_crsb_90d":
        return None
    wire = gripper_wire(rc)
    offset = float(getattr(rc, "gripper_center_offset_m", .14845))
    return (f"This G2 carries the CTEK 90-degree parallel jaw (Genie robot G2_crsB_90d). Gripper commands and "
            f"measured gripper q stay in the G2 convention used by every tool here (-0.785 open, 0 closed); the "
            f"adapter maps them linearly to the jaw joint (native {wire.open_rad:g} open, {wire.closed_rad:g} "
            f"closed). Commanding 0 gives the full grip force; a jaw stopped on an object reads between the two. "
            f"Gripper centre = flange + [0, 0, {offset:g}] m in flange axes. The arm links differ "
            f"from the OmniPicker G2; IK uses this robot's own URDF.")
