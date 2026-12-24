# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply

from .observations import contact_force, peg_position

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def keypoint_distance(
    env: ManagerBasedRLEnv,
    depth: float = 0.025,
    length: float = 0.15,
    count: int = 4,
    radius: float = 0.0025,
) -> torch.Tensor:
    """Mean distance between points on the peg axis and their goals [m].

    Args:
        depth: Goal depth of the peg tip below the socket entrance [m].
        length: Length of the line of keypoints, centered on the peg tip [m].
        count: Number of keypoints.
        radius: Largest XY distance at which depth counts [m].
    """

    # Points along Z: -75, -25, 25 and 75 mm from the peg tip.
    offsets = torch.zeros(count, 3, device=env.device)
    offsets[:, 2] = length * torch.linspace(-0.5, 0.5, count, device=env.device)
    offsets = offsets.expand(env.num_envs, -1, -1)

    # Peg keypoints rotate with the peg. Goal keypoints stay vertical.
    quat = env.scene["held_asset"].data.root_link_pose_w.torch[:, 3:7]
    quat = quat.unsqueeze(1).expand(-1, count, -1)
    # Depth only counts over the hole. Beside the socket, the tip is treated as
    # if it were no lower than the entrance.
    tip = peg_position(env).clone()
    centered = tip[:, :2].norm(dim=1) < radius
    tip[:, 2] = torch.where(centered, tip[:, 2], tip[:, 2].clamp(min=0.0))

    held = tip.unsqueeze(1) + quat_apply(quat, offsets)
    goal = offsets - offsets.new_tensor((0.0, 0.0, depth))

    return (held - goal).norm(dim=-1).mean(dim=1)


def keypoint_reward(
    env: ManagerBasedRLEnv,
    a: float,
    b: float,
    depth: float = 0.025,
    length: float = 0.15,
) -> torch.Tensor:
    """Bounded reward 1 / (exp(-a d) + b + exp(a d)) of the keypoint distance d."""

    d = keypoint_distance(env, depth, length)

    return 1.0 / (torch.exp(-a * d) + b + torch.exp(a * d))


def is_inserted(
    env: ManagerBasedRLEnv, depth: float, radius: float = 0.0025
) -> torch.Tensor:
    """Whether the peg is centered and at least this deep in the socket.

    Args:
        depth: Required depth of the peg tip below the entrance [m].
        radius: Largest XY distance from the socket center [m].
    """

    peg = peg_position(env)

    return (peg[:, 2] < -depth) & (peg[:, :2].norm(dim=1) < radius)


def insertion_bonus(env: ManagerBasedRLEnv, depth: float) -> torch.Tensor:
    """One while the peg is inserted to this depth, otherwise zero."""

    return is_inserted(env, depth).float()


def excess_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Contact force above this episode's force limit [N]."""

    limit = env.action_manager.get_term("forge").force_limit

    return (contact_force(env).norm(dim=1) - limit).clamp(min=0.0)


def early_turn(env: ManagerBasedRLEnv, depth: float, start_yaw: float) -> torch.Tensor:
    """Wrist turn beyond the start of the thread while the nut is not on it [rad].

    A nut that caught the thread is always deeper than ``depth``. A nut that turned too
    early stays higher, so this cost lasts until the wrist turns back.

    Args:
        depth: Depth below the bolt tip that only a threaded nut reaches [m].
        start_yaw: Wrist yaw at which the turn may begin [rad].
    """

    term = env.action_manager.get_term("forge")
    turn = (start_yaw - term._yaw(term.tip_pose())).clamp(min=0.0)

    return turn * (~is_inserted(env, depth)).float()


def action_change(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Size of the change in the smoothed action since the last policy step."""

    return env.action_manager.get_term("forge").action_change.norm(dim=1)


class success_prediction_error(ManagerTermBase):
    """Distance between predicted and true success, from 0 to 1.

    The term stays zero until enough environments succeed at the same time.
    Before that, there is nothing useful to predict.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.active = False

    def __call__(
        self, env: ManagerBasedRLEnv, depth: float, start_ratio: float
    ) -> torch.Tensor:
        success = is_inserted(env, depth).float()
        self.active = self.active or bool(success.mean() >= start_ratio)

        # Rescale the fifth action from [-1, 1] to [0, 1].
        predicted = 0.5 * (
            env.action_manager.get_term("forge").processed_actions[:, 4] + 1.0
        )

        return (predicted - success).abs() * float(self.active)
