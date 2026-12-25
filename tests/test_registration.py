# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import forge.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Forge-Peg-Insertion-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.peg_insertion.config.franka.env_cfg:PegInsertionEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Gear-Meshing-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.gear_meshing.config.franka.env_cfg:GearMeshingEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Nut-Threading-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.nut_threading.config.franka.env_cfg:NutThreadingEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Gearbox-Assembly-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.gearbox.config.franka.assembly_env_cfg:AssemblyEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Gearbox-Ring-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.gearbox.config.franka.ring_env_cfg:RingEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Gearbox-Small-Gear-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.gearbox.config.franka.small_gear_env_cfg:SmallGearEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Forge-Gearbox-Center-Gear-Franka": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "forge.tasks.gearbox.config.franka.center_gear_env_cfg:CenterGearEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
