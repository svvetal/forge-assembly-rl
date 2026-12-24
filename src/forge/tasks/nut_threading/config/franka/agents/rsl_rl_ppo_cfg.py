# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from forge.tasks.peg_insertion.config.franka.agents.rsl_rl_ppo_cfg import PPORunnerCfg


@configclass
class NutPPORunnerCfg(PPORunnerCfg):
    """Same network and PPO settings as the peg task, with its own log folder."""

    experiment_name = "forge_nut_threading"
