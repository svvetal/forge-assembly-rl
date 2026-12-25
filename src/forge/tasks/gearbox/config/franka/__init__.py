# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

for _name, _module, _env, _agent in (
    ("Forge-Gearbox-Ring-Franka", "ring_env_cfg", "RingEnvCfg", "RingPPORunnerCfg"),
    ("Forge-Gearbox-Small-Gear-Franka", "small_gear_env_cfg", "SmallGearEnvCfg", "SmallGearPPORunnerCfg"),
    ("Forge-Gearbox-Center-Gear-Franka", "center_gear_env_cfg", "CenterGearEnvCfg", "CenterGearPPORunnerCfg"),
):
    gym.register(
        id=_name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_module}:{_env}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )

# Not trained: scripts/assemble.py runs the policies of the other tasks here.
gym.register(
    id="Forge-Gearbox-Assembly-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.assembly_env_cfg:AssemblyEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RingPPORunnerCfg",
    },
)
