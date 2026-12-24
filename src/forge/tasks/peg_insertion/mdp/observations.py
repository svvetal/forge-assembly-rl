# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tip_position(env: ManagerBasedRLEnv, estimated: bool) -> torch.Tensor:
    """Peg tip predicted from the gripper, relative to the socket entrance [m].

    Args:
        estimated: Use the noisy socket position (policy) or the true one (critic).
    """

    action = env.action_manager.get_term("forge")
    socket = action.estimate_w if estimated else action.entrance_w

    return action.tip_pose()[:, :3] - socket


def tip_yaw(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Sine and cosine of the gripper yaw."""

    action = env.action_manager.get_term("forge")
    yaw = action._yaw(action.tip_pose())

    return torch.stack((yaw.sin(), yaw.cos()), dim=1)


def tip_velocity(env: ManagerBasedRLEnv, linear_noise: float = 0.0) -> torch.Tensor:
    """Peg-tip linear [m/s] and angular [rad/s] velocity.

    Args:
        linear_noise: Standard deviation of the linear velocity noise [m/s].
    """

    velocity = env.action_manager.get_term("forge").tip_velocity()
    velocity[:, :3] += linear_noise * torch.randn_like(velocity[:, :3])

    return velocity


def contact_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Total force of the fixed parts on the held part, averaged over one policy step [N].

    A task can have several fixed parts. Their forces are added.
    """

    history = env.scene["peg_contact"].data.force_matrix_w_history.torch

    return history.mean(dim=1).reshape(env.num_envs, -1, 3).sum(dim=1)


def force_limit(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Largest allowed contact force in this episode [N]."""

    return env.action_manager.get_term("forge").force_limit.unsqueeze(1)


def peg_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """True peg tip relative to the true socket entrance [m]. Critic only."""

    action = env.action_manager.get_term("forge")

    return action.held_tip_position() - action.entrance_w


def arm_joint_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Seven arm joint angles [rad]. Critic only."""

    action = env.action_manager.get_term("forge")

    return env.scene["robot"].data.joint_pos.torch[:, action.arm_ids]
