# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Same network and PPO settings as the peg task. Each skill has its own log folder."""

from isaaclab.utils import configclass

from forge.tasks.peg_insertion.config.franka.agents.rsl_rl_ppo_cfg import PPORunnerCfg


@configclass
class RingPPORunnerCfg(PPORunnerCfg):
    experiment_name = "forge_gearbox_ring"


@configclass
class SmallGearPPORunnerCfg(PPORunnerCfg):
    experiment_name = "forge_gearbox_small_gear"


@configclass
class CenterGearPPORunnerCfg(PPORunnerCfg):
    experiment_name = "forge_gearbox_center_gear"
