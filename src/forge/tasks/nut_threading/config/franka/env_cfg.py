# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""M16 nut threading: the peg-insertion environment plus a turn of the wrist."""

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
from isaaclab_tasks.contrib.forge.forge_tasks_cfg import ForgeNutThread

from forge.tasks.common.actions import ForgeActionCfg
from forge.tasks.common.colors import spawn_fixed, spawn_held
from forge.tasks.peg_insertion import mdp
from forge.tasks.peg_insertion.config.franka.env_cfg import (
    ASSEMBLY_COLLISION_CFG,
    EventCfg,
    PegInsertionEnvCfg,
    PegInsertionSceneCfg,
    RewardsCfg,
)

_task = ForgeNutThread()

# The thread has a pitch of 2 mm, so both parts need a fine grid.
THREAD_COLLISION_CFG = ASSEMBLY_COLLISION_CFG.replace(sdf_max_resolution=512)

# In the USD files, the bolt tip is at z = 35 mm. The nut goes from z = 10 to 23 mm and
# its axis is 0.2 mm off the origin.
BOLT_TIP = (0.0, 0.0, 0.035)
NUT_BOTTOM = (-0.0002, 0.0, 0.010)

# Without turning, the nut stops about 2 mm below the bolt tip. From there it goes down
# 2 mm per turn: 2.5 mm needs about a quarter turn, as in the paper.
SUCCESS_DEPTH = 0.0025
GOAL_DEPTH = 0.0030


@configclass
class NutThreadingSceneCfg(PegInsertionSceneCfg):
    """A standing M16 bolt and the nut in the gripper."""

    # Bolt. Kinematic: a reset can move it, contact forces cannot.
    fixed_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/FixedAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.fixed_asset_cfg.usd_path,
            func=spawn_fixed,
            rigid_props=RigidBodyBaseCfg(kinematic_enabled=True),
            # Release the joint in the USD file that fixes the bolt to the world.
            articulation_props=ArticulationRootBaseCfg(fix_root_link=False),
            collision_props=THREAD_COLLISION_CFG,
            # Low on purpose: the randomized friction of the nut decides.
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=0.01, dynamic_friction=0.01
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, 0.0, 0.003)),
    )

    # Nut, gripped at two flat sides that are 24 mm apart.
    held_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.held_asset_cfg.usd_path,
            func=spawn_held,
            collision_props=THREAD_COLLISION_CFG,
            mass_props=sim_utils.MassCfg(mass=_task.held_asset_cfg.mass),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, 0.0, 0.060)),
    )

    # Force of the bolt on the nut. The inherited functions look for this sensor
    # under the name "peg_contact".
    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/factory_nut_loose",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/FixedAsset/factory_bolt_loose"],
        history_length=8,
    )


@configclass
class NutActionsCfg:
    """The peg controller with a wider yaw range."""

    forge = ForgeActionCfg(
        # The lower edge of the fingers is level with the bottom of the nut.
        tip_offset=0.00825,
        held_tip=NUT_BOTTOM,
        held_mass=_task.held_asset_cfg.mass,
        # Yaw targets from 120 down to -90 degrees. The wrist can go from 211 to -121.
        yaw_center=math.radians(15.0),
        yaw_bound=math.radians(105.0),
    )


@configclass
class NutEventCfg(EventCfg):
    """Same order and functions as the peg task: bolt, arm with nut, friction."""

    socket = EventTerm(
        func=mdp.reset_socket,
        mode="reset",
        params={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            # The bolt is 10 mm taller than the socket.
            "z": (0.01, 0.11),
            "entrance": BOLT_TIP,
            # Puts the start of the thread where the wrist can use it: the nut drops
            # into the thread near yaw 80 and is 2.5 mm down near yaw 10 degrees.
            "yaw": math.radians(-10.0),
        },
    )

    reset = EventTerm(
        func=mdp.reset_grasped_peg,
        mode="reset",
        params={
            "lateral": 0.02,
            "height": (0.005, 0.025),
            # Yaw 90 to 120 degrees, measured from the center of the yaw range.
            "yaw": (math.radians(75.0), math.radians(105.0)),
            "in_hand": (0.003, 0.0, 0.003),
            "finger_position": 0.01202,
            # Turns two flat sides of the nut toward the fingers.
            "held_yaw": math.pi / 2,
        },
    )

    friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("held_asset"),
            "static_friction_range": (0.1, 0.38),
            "dynamic_friction_range": (0.1, 0.38),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )


@configclass
class NutRewardsCfg(RewardsCfg):
    """The peg rewards with finer distances: the last phase moves only 0.5 mm."""

    # The first two are the paper's coarse and fine terms. The third is from NVIDIA's
    # Isaac Lab version of this task and separates the last tenths of a millimeter.
    keypoint_baseline = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 100.0, "b": 2.0, "depth": GOAL_DEPTH, "length": 0.05},
    )
    keypoint_coarse = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 500.0, "b": 0.0, "depth": GOAL_DEPTH, "length": 0.05},
    )
    keypoint_fine = RewTerm(
        func=mdp.keypoint_reward,
        weight=1.0,
        params={"a": 1500.0, "b": 0.0, "depth": GOAL_DEPTH, "length": 0.05},
    )

    # Milestones: nut over the bolt tip, and a quarter turn onto the thread.
    placed = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.0015})
    success = RewTerm(
        func=mdp.insertion_bonus, weight=1.0, params={"depth": SUCCESS_DEPTH}
    )

    # Cost for turning before the nut is in the thread, per radian beyond 75 degrees.
    # Threaded nuts are more than 2.2 mm down, nuts that missed it 2.1 mm or less.
    early_turn = RewTerm(
        func=mdp.early_turn,
        weight=-0.5,
        params={"depth": 0.00215, "start_yaw": math.radians(75.0)},
    )

    excess_force = RewTerm(func=mdp.excess_force, weight=-0.05)
    success_prediction = RewTerm(
        func=mdp.success_prediction_error,
        weight=-1.0,
        params={"depth": SUCCESS_DEPTH, "start_ratio": 0.25},
    )


@configclass
class NutThreadingEnvCfg(PegInsertionEnvCfg):
    """Nut threading: same timing, controller and observations, 30 s episodes."""

    scene: NutThreadingSceneCfg = NutThreadingSceneCfg(num_envs=16, env_spacing=2.0)
    actions: NutActionsCfg = NutActionsCfg()
    events: NutEventCfg = NutEventCfg()
    rewards: NutRewardsCfg = NutRewardsCfg()

    def __post_init__(self) -> None:
        """Keep the peg settings and change only the episode length and contacts."""

        super().__post_init__()

        self.episode_length_s = 30.0

        # As for the gears: find contacts 120 times per second, solve them 960 times.
        self.sim.physics.solver_cfg.njmax = 1200
        self.sim.physics.collision_decimation = 8

        # Buffer for all robots together.
        self.sim.physics.collision_cfg = NewtonCollisionPipelineCfg(
            max_triangle_pairs=4_000_000
        )
