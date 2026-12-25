# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, sample_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Center of the base plate relative to the robot, with the plate on the table.
NOMINAL_BASE_POS = (0.55, 0.0, 0.005)


def reset_gearbox(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    x: tuple[float, float],
    y: tuple[float, float],
    z: tuple[float, float],
    goals: tuple[tuple[float, float, float], ...],
    parts: dict[str, dict],
) -> None:
    """Move the base and everything already on it, and pick the goal of this episode.

    Must run before the held part is placed above the goal.

    Args:
        x, y, z: Offset ranges from the nominal base position [m].
        goals: Possible goals in the frame of the base [m]. Each episode uses one.
        parts: For each scene name: the position on the base ``pos`` [m], the axis of
            the part in its own USD file ``axis`` [m], and the possible angles
            ``yaw`` [deg]. Optional: random ``shift`` in X and Y [m] and ``turn`` [deg].
    """

    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)

    n = len(env_ids)
    action = env.action_manager.get_term("forge")

    low, high = torch.tensor((x, y, z), device=env.device).T
    base = env.scene.env_origins[env_ids] + low.new_tensor(NOMINAL_BASE_POS)
    base = base + sample_uniform(low, high, (n, 3), env.device)

    # Rewards, observations and actions all measure from this point.
    choice = torch.randint(len(goals), (n,), device=env.device)
    action.entrance_w[env_ids] = base + base.new_tensor(goals)[choice]

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 6] = 1.0
    pose[:, :3] = base
    env.scene["fixed_asset"].write_root_link_pose_to_sim_index(
        root_pose=pose, env_ids=env_ids
    )

    for name, place in parts.items():
        angles = base.new_tensor(place["yaw"])
        yaw = angles[torch.randint(len(angles), (n,), device=env.device)]
        turn = place.get("turn", 0.0)
        yaw = torch.deg2rad(yaw + sample_uniform(-turn, turn, (n,), env.device))

        pose = torch.zeros(n, 7, device=env.device)
        pose[:, 5] = torch.sin(0.5 * yaw)
        pose[:, 6] = torch.cos(0.5 * yaw)

        axis = base.new_tensor(place.get("axis", (0.0, 0.0, 0.0))).expand(n, 3)
        pose[:, :3] = base + base.new_tensor(place["pos"])
        pose[:, :3] -= quat_apply(pose[:, 3:], axis)
        shift = place.get("shift", 0.0)
        pose[:, :2] += sample_uniform(-shift, shift, (n, 2), env.device)

        part = env.scene[name]
        part.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        part.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids
        )
