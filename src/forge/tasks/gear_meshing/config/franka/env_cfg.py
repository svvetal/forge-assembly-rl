# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gear meshing: the peg-insertion environment with other parts and distances."""

import math

import isaaclab.sim as sim_utils

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas import ArticulationRootBaseCfg, RigidBodyBaseCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCollisionPipelineCfg
from isaaclab_tasks.contrib.forge.forge_tasks_cfg import ForgeGearMesh

from forge.tasks.common.actions import ForgeActionCfg
from forge.tasks.common.colors import spawn_fixed, spawn_held, spawn_placed
from forge.tasks.peg_insertion import mdp
from forge.tasks.peg_insertion.config.franka.env_cfg import (
    ASSEMBLY_COLLISION_CFG,
    EventCfg,
    PegInsertionEnvCfg,
    PegInsertionSceneCfg,
    RewardsCfg,
)

_task = ForgeGearMesh()

# The plate is 150 mm long, so it needs a finer grid for its 9.5 mm pegs.
PLATE_COLLISION_CFG = ASSEMBLY_COLLISION_CFG.replace(sdf_max_resolution=512)

# A contact uses the larger friction of its two parts. A low value for the plate lets
# the randomized friction of the gears decide.
LOW_FRICTION = RigidBodyMaterialBaseCfg(static_friction=0.1, dynamic_friction=0.1)

# All four USD files share the frame of the plate. In it, the plate surface and the
# bottom of the gears are at z = 5 mm and the peg tops are at z = 25 mm.
MIDDLE_PEG_TOP = (0.02025, 0.0, 0.025)
GEAR_BORE_BOTTOM = (0.02025, 0.0, 0.005)
SEATED_DEPTH = 0.020


def _loose_gear(name: str, usd_path: str) -> RigidObjectCfg:
    """A gear that rests on its peg and can turn when the held gear touches it."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            func=spawn_placed,
            collision_props=ASSEMBLY_COLLISION_CFG,
            mass_props=sim_utils.MassCfg(mass=0.019),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, 0.0, 0.003)),
    )


def _random_friction(name: str) -> EventTerm:
    """New friction for one gear every episode, in the paper's range."""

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
class GearMeshingSceneCfg(PegInsertionSceneCfg):
    """A plate with three pegs, two gears already on it, and the held gear."""

    # Plate. Kinematic: a reset can move it, contact forces cannot.
    fixed_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/FixedAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.fixed_asset_cfg.usd_path,
            func=spawn_fixed,
            rigid_props=RigidBodyBaseCfg(kinematic_enabled=True),
            # Release the joint in the USD file that fixes the plate to the world.
            articulation_props=ArticulationRootBaseCfg(fix_root_link=False),
            collision_props=PLATE_COLLISION_CFG,
            physics_material=LOW_FRICTION,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, 0.0, 0.003)),
    )

    small_gear = _loose_gear("SmallGear", _task.small_gear_usd)
    large_gear = _loose_gear("LargeGear", _task.large_gear_usd)

    # Medium gear with 40 teeth, gripped at its 30 mm hub.
    held_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.held_asset_cfg.usd_path,
            func=spawn_held,
            collision_props=ASSEMBLY_COLLISION_CFG,
            mass_props=sim_utils.MassCfg(mass=_task.held_asset_cfg.mass),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, 0.0, 0.050)),
    )

    # Force on the held gear from the plate and both neighbors. The inherited
    # functions look for this sensor under the name "peg_contact".
    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/factory_gear_medium",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/FixedAsset/factory_gear_base_loose",
            "{ENV_REGEX_NS}/SmallGear/factory_gear_small",
            "{ENV_REGEX_NS}/LargeGear/factory_gear_large",
        ],
        history_length=8,
    )


@configclass
class GearActionsCfg:
    """The peg controller, told where the tip of the gear is."""

    forge = ForgeActionCfg(
        # The fingers cover the top 13.5 mm of the hub, the middle of 12 to 15 mm.
        tip_offset=0.01975,
        held_tip=GEAR_BORE_BOTTOM,
        held_mass=_task.held_asset_cfg.mass,
        # At yaw 0 the fingers close along Y, clear of the neighbors on the X axis.
        yaw_center=0.0,
    )


@configclass
class GearEventCfg(EventCfg):
    """Same order and functions as the peg task: plate, arm with gear, friction."""

    socket = EventTerm(
        func=mdp.reset_socket,
        mode="reset",
        params={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.1),
            "entrance": MIDDLE_PEG_TOP,
            "loose_parts": ("small_gear", "large_gear"),
        },
    )

    reset = EventTerm(
        func=mdp.reset_grasped_peg,
        mode="reset",
        params={
            "lateral": 0.02,
            # Hand 2.5 to 4.5 cm above the peg top, measured at the gear bottom.
            "height": (0.0135, 0.0335),
            "yaw": math.pi / 4,
            "in_hand": (0.003, 0.0, 0.0015),
            # Fingers just touching the 30 mm hub.
            "finger_position": 0.01502,
        },
    )

    friction = _random_friction("held_asset")

    # With slippery neighbors, the held gear drags the large gear along when it turns,
    # and their teeth never line up.
    small_gear_friction = _random_friction("small_gear")
    large_gear_friction = _random_friction("large_gear")


@configclass
class GearRewardsCfg(RewardsCfg):
    """The peg rewards with the paper's distances and force weight for the gear."""

    keypoint_baseline = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 5.0, "b": 4.0, "depth": SEATED_DEPTH},
    )
    keypoint_coarse = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 50.0, "b": 2.0, "depth": SEATED_DEPTH},
    )
    keypoint_fine = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 100.0, "b": 0.0, "depth": SEATED_DEPTH},
    )

    # Milestones: 2 mm and 19 mm down the 20 mm peg.
    placed = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.002})
    success = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.019})

    excess_force = RewTerm(func=mdp.excess_force, weight=-0.05)
    success_prediction = RewTerm(
        func=mdp.success_prediction_error,
        weight=-1.0,
        params={"depth": 0.019, "start_ratio": 0.25},
    )


@configclass
class GearMeshingEnvCfg(PegInsertionEnvCfg):
    """Gear meshing: same timing, controller and observations, 20 s episodes."""

    scene: GearMeshingSceneCfg = GearMeshingSceneCfg(num_envs=16, env_spacing=2.0)
    actions: GearActionsCfg = GearActionsCfg()
    events: GearEventCfg = GearEventCfg()
    rewards: GearRewardsCfg = GearRewardsCfg()

    def __post_init__(self) -> None:
        """Keep the peg settings and change only the episode length and contacts."""

        super().__post_init__()

        self.episode_length_s = 20.0

        # Gears touch at many more points than a peg. Finding the contacts of their
        # teeth is slow, so do it 120 times per second instead of 960. The solver
        # still runs 960 times per second.
        self.sim.physics.solver_cfg.njmax = 1200
        self.sim.physics.collision_decimation = 8

        # Buffer for all robots together. 256 robots use up to about 2 million.
        self.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(
            max_triangle_pairs=4_000_000
        )
