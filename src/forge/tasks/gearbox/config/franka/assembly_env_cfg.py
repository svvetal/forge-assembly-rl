# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The whole gearbox: eight parts beside an empty base plate.

This task is not trained. ``scripts/assemble.py`` runs the trained policies in it.
"""

import math

import isaaclab.sim as sim_utils

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas import RigidBodyBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

from forge.tasks.common.colors import painted
from forge.tasks.gear_meshing.config.franka.env_cfg import GearRewardsCfg
from forge.tasks.gearbox.mdp import (
    AssemblyActionCfg,
    PartCfg,
    held_contact_force,
    reset_assembly,
)
from forge.tasks.nut_threading.config.franka.env_cfg import (
    SUCCESS_DEPTH as NUT_SUCCESS_DEPTH,
)
from forge.tasks.nut_threading.config.franka.env_cfg import (
    THREAD_COLLISION_CFG,
    NutActionsCfg,
    NutThreadingSceneCfg,
)
from forge.tasks.peg_insertion.config.franka.env_cfg import ObservationsCfg

from .center_gear_env_cfg import CenterGearActionsCfg
from .center_gear_env_cfg import GEAR_MASS as CENTER_GEAR_MASS
from .parts import (
    BASE_USD,
    BOLT_TIP,
    BOLT_TIPS,
    CENTER_GEAR_USD,
    FINE_COLLISION_CFG,
    PIN_TOP,
    PIN_TOPS,
    RING_USD,
    SMALL_GEAR_USD,
    GearboxEnvCfg,
    GearboxSceneCfg,
    bolt,
    fixed_part,
    free_part,
    random_friction,
)
from .ring_env_cfg import RING_MASS, RingActionsCfg
from .ring_env_cfg import SUCCESS_DEPTH as RING_SUCCESS_DEPTH
from .small_gear_env_cfg import GEAR_MASS as SMALL_GEAR_MASS
from .small_gear_env_cfg import SmallGearActionsCfg

GEAR_SUCCESS_DEPTH = GearRewardsCfg().success.params["depth"]

# The fingers reach down to the bottom of the nuts, so these lie on small stands.
STAND_HEIGHT = 0.010
RING_SUPPLY = (0.55, -0.24)
SMALL_GEAR_SUPPLY = ((0.41, 0.15), (0.50, 0.15), (0.59, 0.15))
CENTER_GEAR_SUPPLY = (0.41, 0.24)
NUT_SUPPLY = ((0.50, 0.24), (0.57, 0.24), (0.64, 0.24))

# One color for each part, to tell them apart in videos (sRGB).
COLORS = {
    "base": "#2B3140",
    "bolt": "#353D50",
    "ring": "#1FA89A",
    "small_gear_1": "#F6B93B",
    "small_gear_2": "#F2784B",
    "small_gear_3": "#E0567F",
    "center_gear": "#3B7DDD",
    "nut_1": "#8E63CE",
    "nut_2": "#6BBF4B",
    "nut_3": "#D64541",
}


def _paint(name: str):
    """Spawn function for one part. USD files store linear colors."""

    value = COLORS[name].lstrip("#")
    return painted(tuple((int(value[i : i + 2], 16) / 255) ** 2.2 for i in (0, 2, 4)))


PARTS = (
    PartCfg(
        name="ring",
        task="Forge-Gearbox-Ring-Franka",
        controller=RingActionsCfg().forge,
        success_depth=RING_SUCCESS_DEPTH,
        supply=(*RING_SUPPLY, 0.0),
        goal=(0.0, 0.0, BOLT_TIP),
        yaw=math.radians(90.0),
        held_yaw=-math.pi / 2,
        # Only 4 mm per side: the inner finger goes between the grip block and the teeth.
        fingers_open=0.008,
        start_height=0.015,
    ),
    *(
        PartCfg(
            name=f"small_gear_{i + 1}",
            task="Forge-Gearbox-Small-Gear-Franka",
            controller=SmallGearActionsCfg().forge,
            success_depth=GEAR_SUCCESS_DEPTH,
            supply=(*SMALL_GEAR_SUPPLY[i], 0.0),
            goal=PIN_TOPS[i],
            yaw=0.0,
            fingers_open=0.016,
            start_height=0.0235,
        )
        for i in range(3)
    ),
    PartCfg(
        name="center_gear",
        task="Forge-Gearbox-Center-Gear-Franka",
        controller=CenterGearActionsCfg().forge,
        success_depth=GEAR_SUCCESS_DEPTH,
        supply=(*CENTER_GEAR_SUPPLY, 0.0),
        goal=(0.0, 0.0, PIN_TOP),
        yaw=0.0,
        fingers_open=0.022,
        start_height=0.0235,
    ),
    *(
        PartCfg(
            name=f"nut_{i + 1}",
            task="Forge-Nut-Threading-Franka",
            controller=NutActionsCfg().forge,
            success_depth=NUT_SUCCESS_DEPTH,
            supply=(*NUT_SUPPLY[i], STAND_HEIGHT),
            goal=BOLT_TIPS[i],
            # Middle of the start range of the nut task.
            yaw=math.radians(105.0),
            held_yaw=math.pi / 2,
            fingers_open=0.020,
            start_height=0.015,
            time_limit=30.0,
        )
        for i in range(3)
    ),
)


def _loose(name: str, color: str, usd_path: str, mass: float, collision=None) -> RigidObjectCfg:
    """A part that starts beside the base plate."""

    part = free_part(name, usd_path, mass, color=_paint(color))
    if collision is not None:
        part.spawn.collision_props = collision
    return part


def _nut(index: int) -> RigidObjectCfg:
    nut = NutThreadingSceneCfg().held_asset
    return _loose(
        f"Nut{index}", f"nut_{index}", nut.spawn.usd_path, nut.spawn.mass_props.mass, THREAD_COLLISION_CFG
    )


def _bolt(index: int) -> RigidObjectCfg:
    part = bolt(index)
    part.spawn.func = _paint("bolt")
    return part


def _stand(name: str, shape) -> RigidObjectCfg:
    shape.rigid_props = RigidBodyBaseCfg(kinematic_enabled=True)
    shape.collision_props = sim_utils.CollisionPropertiesCfg()
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=shape)


def _nut_stand(index: int) -> RigidObjectCfg:
    # Narrower than the nut, so that the fingers pass it.
    return _stand(f"NutStand{index}", sim_utils.CuboidCfg(size=(0.018, 0.018, STAND_HEIGHT)))


def _contact(body: str, *others: str) -> ContactSensorCfg:
    """The contact sensor of the task that trained this part."""

    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{body}",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{other}" for other in others],
        history_length=8,
    )


_BASE = "FixedAsset/gearbox_base"
_RING = "Ring/gearbox_ring"
_SMALL = tuple(f"SmallGear{i}/factory_gear_small" for i in (1, 2, 3))
_BOLTS = tuple(f"Bolt{i}/factory_bolt_loose" for i in (1, 2, 3))


@configclass
class AssemblySceneCfg(GearboxSceneCfg):
    """Base plate with bolts, eight loose parts and one contact sensor for each part."""

    held_asset: RigidObjectCfg | None = None
    peg_contact: ContactSensorCfg | None = None

    fixed_asset = fixed_part("FixedAsset", BASE_USD, color=_paint("base"))
    bolt_1 = _bolt(1)
    bolt_2 = _bolt(2)
    bolt_3 = _bolt(3)

    ring = _loose("Ring", "ring", RING_USD, RING_MASS, FINE_COLLISION_CFG)
    small_gear_1 = _loose("SmallGear1", "small_gear_1", SMALL_GEAR_USD, SMALL_GEAR_MASS)
    small_gear_2 = _loose("SmallGear2", "small_gear_2", SMALL_GEAR_USD, SMALL_GEAR_MASS)
    small_gear_3 = _loose("SmallGear3", "small_gear_3", SMALL_GEAR_USD, SMALL_GEAR_MASS)
    center_gear = _loose("CenterGear", "center_gear", CENTER_GEAR_USD, CENTER_GEAR_MASS)
    nut_1 = _nut(1)
    nut_2 = _nut(2)
    nut_3 = _nut(3)

    nut_stand_1 = _nut_stand(1)
    nut_stand_2 = _nut_stand(2)
    nut_stand_3 = _nut_stand(3)

    ring_contact = _contact(_RING, _BASE, *_BOLTS)
    small_gear_1_contact = _contact(_SMALL[0], _BASE, _RING)
    small_gear_2_contact = _contact(_SMALL[1], _BASE, _RING)
    small_gear_3_contact = _contact(_SMALL[2], _BASE, _RING)
    center_gear_contact = _contact("CenterGear/gearbox_center_gear", _BASE, *_SMALL)
    nut_1_contact = _contact("Nut1/factory_nut_loose", _BOLTS[0])
    nut_2_contact = _contact("Nut2/factory_nut_loose", _BOLTS[1])
    nut_3_contact = _contact("Nut3/factory_nut_loose", _BOLTS[2])


@configclass
class AssemblyActionsCfg:
    """One controller for all parts."""

    forge = AssemblyActionCfg(parts=PARTS)


@configclass
class AssemblyObservationsCfg(ObservationsCfg):
    """The same 20 values as in training. Only the force comes from another sensor."""

    def __post_init__(self):
        self.policy.contact_force = ObsTerm(
            func=held_contact_force, noise=GaussianNoiseCfg(std=1.0)
        )
        self.critic.contact_force = ObsTerm(func=held_contact_force)


def _nut_friction(name: str) -> EventTerm:
    term = random_friction(name)
    term.params["static_friction_range"] = (0.1, 0.38)
    term.params["dynamic_friction_range"] = (0.1, 0.38)
    return term


@configclass
class AssemblyEventCfg:
    """Put everything in its place, then sample the friction of each part."""

    parts = EventTerm(
        func=reset_assembly,
        mode="reset",
        params={
            "base_shift": 0.02,
            "supply_shift": 0.001,
            # The tip of the bolt is 35 mm above the origin of its file.
            "bolts": {
                f"bolt_{i + 1}": (p[0], p[1], p[2] - 0.035) for i, p in enumerate(BOLT_TIPS)
            },
            "bolt_yaw": math.radians(-10.0),
            "stands": {
                f"nut_stand_{i + 1}": (*p, 0.5 * STAND_HEIGHT) for i, p in enumerate(NUT_SUPPLY)
            },
        },
    )

    ring_friction = random_friction("ring")
    small_gear_1_friction = random_friction("small_gear_1")
    small_gear_2_friction = random_friction("small_gear_2")
    small_gear_3_friction = random_friction("small_gear_3")
    center_gear_friction = random_friction("center_gear")
    nut_1_friction = _nut_friction("nut_1")
    nut_2_friction = _nut_friction("nut_2")
    nut_3_friction = _nut_friction("nut_3")


@configclass
class AssemblyRewardsCfg:
    """No rewards: nothing is trained here."""


@configclass
class AssemblyEnvCfg(GearboxEnvCfg):
    """Assembly of the whole gearbox."""

    scene: AssemblySceneCfg = AssemblySceneCfg(num_envs=4, env_spacing=2.0)
    actions: AssemblyActionsCfg = AssemblyActionsCfg()
    observations: AssemblyObservationsCfg = AssemblyObservationsCfg()
    events: AssemblyEventCfg = AssemblyEventCfg()
    rewards: AssemblyRewardsCfg = AssemblyRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()

        # One episode is one assembly. The script stops long before this.
        self.episode_length_s = 3600.0

        # Eight loose parts touch more things at once than one.
        self.sim.physics.solver_cfg.njmax = 4000
