# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gearbox steps 2 to 4: put a small gear on its pin, with its teeth in the ring."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from forge.tasks.common.actions import ForgeActionCfg
from forge.tasks.common.colors import spawn_placed
from forge.tasks.gear_meshing.config.franka.env_cfg import GearRewardsCfg
from forge.tasks.gearbox.mdp import reset_gearbox
from forge.tasks.peg_insertion import mdp
from forge.tasks.peg_insertion.config.franka.env_cfg import EventCfg

from .parts import (
    PIN_TOPS,
    RING_USD,
    SMALL_GEAR_AXIS,
    SMALL_GEAR_USD,
    SURFACE,
    GearboxEnvCfg,
    GearboxSceneCfg,
    fixed_part,
    held_part,
    random_friction,
)

GEAR_MASS = 0.019


@configclass
class SmallGearSceneCfg(GearboxSceneCfg):
    """The base with the ring in place, and a small gear in the gripper."""

    ring = fixed_part("Ring", RING_USD, color=spawn_placed)

    held_asset = held_part(SMALL_GEAR_USD, GEAR_MASS)

    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/factory_gear_small",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/FixedAsset/gearbox_base",
            "{ENV_REGEX_NS}/Ring/gearbox_ring",
        ],
        history_length=8,
    )


@configclass
class SmallGearActionsCfg:
    """The gear controller, told where the tip of the small gear is."""

    forge = ForgeActionCfg(
        # Same grip height on the hub as in the gear task.
        tip_offset=0.01975,
        held_tip=(SMALL_GEAR_AXIS[0], 0.0, SURFACE),
        held_mass=GEAR_MASS,
        yaw_center=0.0,
    )


@configclass
class SmallGearEventCfg(EventCfg):
    """Base and ring first, then the arm above one of the three pins, then friction."""

    socket = EventTerm(
        func=reset_gearbox,
        mode="reset",
        params={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.1),
            "goals": PIN_TOPS,
            # The ring has 0.3 mm of play on the bolts.
            "parts": {
                "ring": {"pos": (0.0, 0.0, 0.0), "yaw": (0.0,), "shift": 0.0002, "turn": 0.2}
            },
        },
    )

    reset = EventTerm(
        func=mdp.reset_grasped_peg,
        mode="reset",
        params={
            "lateral": 0.02,
            "height": (0.0135, 0.0335),
            "yaw": math.pi / 4,
            "in_hand": (0.002, 0.0, 0.0015),
            # Fingers just touching the 17.5 mm hub.
            "finger_position": 0.00877,
        },
    )

    friction = random_friction("held_asset")


@configclass
class SmallGearEnvCfg(GearboxEnvCfg):
    """Small gear insertion with the rewards of the gear task."""

    scene: SmallGearSceneCfg = SmallGearSceneCfg(num_envs=16, env_spacing=2.0)
    actions: SmallGearActionsCfg = SmallGearActionsCfg()
    events: SmallGearEventCfg = SmallGearEventCfg()
    rewards: GearRewardsCfg = GearRewardsCfg()
