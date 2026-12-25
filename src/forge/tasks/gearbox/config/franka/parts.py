# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The gearbox parts and where they go, in the frame of the base plate.

The plate surface and the bottom of the ring and all gears are at z = 5 mm. The pins
end at z = 25 mm and the bolts at z = 30 mm.
"""

import math
import pathlib

import isaaclab.sim as sim_utils

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.schemas import ArticulationRootBaseCfg, RigidBodyBaseCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCollisionPipelineCfg
from isaaclab_tasks.contrib.forge.forge_tasks_cfg import ForgeGearMesh, ForgeNutThread

from forge.tasks.common.colors import spawn_fixed, spawn_held, spawn_placed
from forge.tasks.peg_insertion import mdp
from forge.tasks.peg_insertion.config.franka.env_cfg import (
    ASSEMBLY_COLLISION_CFG,
    PegInsertionEnvCfg,
    PegInsertionSceneCfg,
)

PARTS = pathlib.Path(__file__).parents[2] / "parts"
RING_USD = str(PARTS / "gearbox_ring.usd")
BASE_USD = str(PARTS / "gearbox_base.usd")
CENTER_GEAR_USD = str(PARTS / "gearbox_center_gear.usd")
SMALL_GEAR_USD = ForgeGearMesh().small_gear_usd
BOLT_USD = ForgeNutThread().fixed_asset_cfg.usd_path

SURFACE = 0.005
PIN_TOP = 0.025
BOLT_TIP = 0.030

# Large parts need a finer grid for their small details.
FINE_COLLISION_CFG = ASSEMBLY_COLLISION_CFG.replace(sdf_max_resolution=512)

# A contact uses the larger friction of its two parts. A low value here lets the
# randomized friction of the gears decide.
LOW_FRICTION = RigidBodyMaterialBaseCfg(static_friction=0.1, dynamic_friction=0.1)


def _polar(radius: float, degrees: float, z: float) -> tuple[float, float, float]:
    a = math.radians(degrees)
    return (radius * math.cos(a), radius * math.sin(a), z)


# Three pins for the small gears and three bolts between them.
PIN_TOPS = tuple(_polar(0.0305, a, PIN_TOP) for a in (0.0, 120.0, 240.0))
BOLT_TIPS = tuple(_polar(0.060, a, BOLT_TIP) for a in (60.0, 180.0, 300.0))

# NVIDIA's small gear is not at the origin of its file.
SMALL_GEAR_AXIS = (0.05075, 0.0, 0.0)

# Angles at which the 20 teeth of a small gear are between the teeth of the ring.
SMALL_GEAR_ANGLES = tuple(9.0 + 18.0 * i for i in range(20))


def fixed_part(name: str, usd_path: str, color=spawn_fixed, **kwargs) -> RigidObjectCfg:
    """A part that a reset can move and contact forces cannot."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            func=color,
            rigid_props=RigidBodyBaseCfg(kinematic_enabled=True),
            collision_props=FINE_COLLISION_CFG,
            physics_material=LOW_FRICTION,
            **kwargs,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.0, 0.005)),
    )


def bolt(index: int) -> RigidObjectCfg:
    """One of the three M16 bolts of the base."""

    # Release the joint in the USD file that fixes the bolt to the world.
    return fixed_part(
        f"Bolt{index}",
        BOLT_USD,
        articulation_props=ArticulationRootBaseCfg(fix_root_link=False),
    )


def free_part(name: str, usd_path: str, mass: float, color=spawn_placed) -> RigidObjectCfg:
    """A part that moves when something touches it."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            func=color,
            collision_props=ASSEMBLY_COLLISION_CFG,
            mass_props=sim_utils.MassCfg(mass=mass),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.0, 0.05)),
    )


def held_part(usd_path: str, mass: float) -> RigidObjectCfg:
    """The part in the gripper."""

    return free_part("HeldAsset", usd_path, mass, color=spawn_held)


def random_friction(name: str) -> EventTerm:
    """New friction for one part every episode, in the paper's range for gears."""

    return EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name),
            "static_friction_range": (0.38, 0.75),
            "dynamic_friction_range": (0.38, 0.75),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )


@configclass
class GearboxSceneCfg(PegInsertionSceneCfg):
    """Robot and base plate. Each skill adds its own parts."""

    fixed_asset = fixed_part("FixedAsset", BASE_USD)


@configclass
class GearboxEnvCfg(PegInsertionEnvCfg):
    """Peg timing, controller and observations with 20 s episodes."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.episode_length_s = 20.0

        # As for the gears: find contacts 120 times per second, solve them 960 times.
        self.sim.physics.solver_cfg.njmax = 1200
        self.sim.physics.collision_decimation = 8
        self.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(
            max_triangle_pairs=4_000_000
        )
