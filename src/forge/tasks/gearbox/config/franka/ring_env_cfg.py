# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gearbox step 1: put the outer ring over the three bolts of the base."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from forge.tasks.common.actions import ForgeActionCfg
from forge.tasks.gearbox.mdp import reset_gearbox
from forge.tasks.peg_insertion import mdp
from forge.tasks.peg_insertion.config.franka.env_cfg import EventCfg, RewardsCfg

from .parts import (
    BOLT_TIP,
    BOLT_TIPS,
    RING_USD,
    SURFACE,
    GearboxEnvCfg,
    GearboxSceneCfg,
    bolt,
    held_part,
    random_friction,
)

RING_MASS = 0.050

# Resting on the base, the ring is 25 mm below the bolt tips. Success is 2 mm above.
SEATED_DEPTH = BOLT_TIP - SURFACE
SUCCESS_DEPTH = SEATED_DEPTH - 0.002


@configclass
class RingSceneCfg(GearboxSceneCfg):
    """The base with its three bolts, and the ring in the gripper."""

    bolt_1 = bolt(1)
    bolt_2 = bolt(2)
    bolt_3 = bolt(3)

    held_asset = held_part(RING_USD, RING_MASS)

    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/gearbox_ring",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/FixedAsset/gearbox_base",
            "{ENV_REGEX_NS}/Bolt1/factory_bolt_loose",
            "{ENV_REGEX_NS}/Bolt2/factory_bolt_loose",
            "{ENV_REGEX_NS}/Bolt3/factory_bolt_loose",
        ],
        history_length=8,
    )


@configclass
class RingActionsCfg:
    """The gripper holds the ring at its edge. The tip is the center of the ring."""

    forge = ForgeActionCfg(
        # The lower edge of the fingers is 1 mm above the bottom of the ring.
        tip_offset=0.00925,
        # From the grip block to the center of the ring.
        tip_side=-0.0715,
        held_tip=(0.0, 0.0, SURFACE),
        held_mass=RING_MASS,
        # At yaw 90 degrees the fingers close toward the center of the ring.
        yaw_center=math.radians(90.0),
        yaw_bound=math.radians(10.0),
    )


@configclass
class RingEventCfg(EventCfg):
    """Base and bolts first, then the arm with the ring, then friction."""

    socket = EventTerm(
        func=reset_gearbox,
        mode="reset",
        params={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.1),
            "goals": ((0.0, 0.0, BOLT_TIP),),
            # The tip of the bolt is 35 mm above the origin of its file.
            "parts": {
                f"bolt_{i + 1}": {"pos": (p[0], p[1], p[2] - 0.035), "yaw": (0.0,)}
                for i, p in enumerate(BOLT_TIPS)
            },
        },
    )

    reset = EventTerm(
        func=mdp.reset_grasped_peg,
        mode="reset",
        params={
            "lateral": 0.02,
            "height": (0.005, 0.025),
            # The paper assumes an orientation error below 5 degrees.
            "yaw": math.radians(5.0),
            "in_hand": (0.002, 0.0, 0.0),
            # Fingers just touching the 8 mm grip block.
            "finger_position": 0.00402,
            "held_yaw": -math.pi / 2,
        },
    )

    friction = random_friction("held_asset")


@configclass
class RingRewardsCfg(RewardsCfg):
    """The gear rewards with the distances of the ring."""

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

    # Milestones: 2 mm over the bolt tips, and less than 2 mm above the base.
    placed = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.002})
    success = RewTerm(
        func=mdp.insertion_bonus, weight=1.0, params={"depth": SUCCESS_DEPTH}
    )

    excess_force = RewTerm(func=mdp.excess_force, weight=-0.05)
    success_prediction = RewTerm(
        func=mdp.success_prediction_error,
        weight=-1.0,
        params={"depth": SUCCESS_DEPTH, "start_ratio": 0.25},
    )


@configclass
class RingEnvCfg(GearboxEnvCfg):
    """Ring insertion."""

    scene: RingSceneCfg = RingSceneCfg(num_envs=16, env_spacing=2.0)
    actions: RingActionsCfg = RingActionsCfg()
    events: RingEventCfg = RingEventCfg()
    rewards: RingRewardsCfg = RingRewardsCfg()
