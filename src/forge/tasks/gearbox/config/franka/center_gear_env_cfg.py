# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gearbox step 5: put the central gear between the three small gears."""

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
    CENTER_GEAR_USD,
    PIN_TOP,
    PIN_TOPS,
    RING_USD,
    SMALL_GEAR_ANGLES,
    SMALL_GEAR_AXIS,
    SMALL_GEAR_USD,
    SURFACE,
    GearboxEnvCfg,
    GearboxSceneCfg,
    fixed_part,
    free_part,
    held_part,
    random_friction,
)

GEAR_MASS = 0.025


@configclass
class CenterGearSceneCfg(GearboxSceneCfg):
    """Base, ring and three small gears that can turn, and the gear in the gripper."""

    ring = fixed_part("Ring", RING_USD, color=spawn_placed)
    small_gear_1 = free_part("SmallGear1", SMALL_GEAR_USD, 0.019)
    small_gear_2 = free_part("SmallGear2", SMALL_GEAR_USD, 0.019)
    small_gear_3 = free_part("SmallGear3", SMALL_GEAR_USD, 0.019)

    held_asset = held_part(CENTER_GEAR_USD, GEAR_MASS)

    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/gearbox_center_gear",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/FixedAsset/gearbox_base",
            "{ENV_REGEX_NS}/SmallGear1/factory_gear_small",
            "{ENV_REGEX_NS}/SmallGear2/factory_gear_small",
            "{ENV_REGEX_NS}/SmallGear3/factory_gear_small",
        ],
        history_length=8,
    )


@configclass
class CenterGearActionsCfg:
    """The gear controller with a higher grip, above the hubs of the small gears."""

    forge = ForgeActionCfg(
        tip_offset=0.03575,
        held_tip=(0.0, 0.0, SURFACE),
        held_mass=GEAR_MASS,
        yaw_center=0.0,
    )


@configclass
class CenterGearEventCfg(EventCfg):
    """Everything on the base first, then the arm with the gear, then friction."""

    socket = EventTerm(
        func=reset_gearbox,
        mode="reset",
        params={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.1),
            "goals": ((0.0, 0.0, PIN_TOP),),
            "parts": {
                "ring": {"pos": (0.0, 0.0, 0.0), "yaw": (0.0,), "shift": 0.0002, "turn": 0.2},
                **{
                    f"small_gear_{i + 1}": {
                        "pos": (p[0], p[1], 0.0),
                        "axis": SMALL_GEAR_AXIS,
                        "yaw": SMALL_GEAR_ANGLES,
                        "turn": 1.0,
                    }
                    for i, p in enumerate(PIN_TOPS)
                },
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
            "in_hand": (0.003, 0.0, 0.0015),
            # Fingers just touching the 30 mm hub.
            "finger_position": 0.01502,
        },
    )

    friction = random_friction("held_asset")
    small_gear_1_friction = random_friction("small_gear_1")
    small_gear_2_friction = random_friction("small_gear_2")
    small_gear_3_friction = random_friction("small_gear_3")


@configclass
class CenterGearEnvCfg(GearboxEnvCfg):
    """Central gear insertion with the rewards of the gear task."""

    scene: CenterGearSceneCfg = CenterGearSceneCfg(num_envs=16, env_spacing=2.0)
    actions: CenterGearActionsCfg = CenterGearActionsCfg()
    events: CenterGearEventCfg = CenterGearEventCfg()
    rewards: GearRewardsCfg = GearRewardsCfg()
