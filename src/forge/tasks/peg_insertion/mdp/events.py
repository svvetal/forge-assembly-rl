# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import compute_pose_error, quat_apply, quat_mul, sample_uniform

from forge.tasks.common.cartesian import tip_jacobian
from forge.tasks.common.scene import NOMINAL_TARGET_POS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Arm joints with the peg just above the socket. Starting point for IK.
NEAR_SOCKET = (0.01, 0.543, -0.009, -2.024, 0.011, 2.566, -0.008)


def reset_socket(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    x: tuple[float, float],
    y: tuple[float, float],
    z: tuple[float, float],
    entrance: tuple[float, float, float] = (0.0, 0.0, 0.025),
    loose_parts: tuple[str, ...] = (),
    yaw: float = 0.0,
) -> None:
    """Move the fixed part. Must run before the held part is placed above it.

    Args:
        x, y, z: Offset ranges from the nominal socket position [m].
        entrance: Position of the entrance in the frame of the fixed part [m].
        loose_parts: Scene names of parts resting on the fixed part. Their USD
            files share its frame, so they get the same pose.
        yaw: Fixed yaw of the part [rad].
    """

    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)

    action = env.action_manager.get_term("forge")
    n = len(env_ids)

    low, high = torch.tensor((x, y, z), device=env.device).T
    nominal = low.new_tensor(NOMINAL_TARGET_POS)
    offset = sample_uniform(low, high, (n, 3), env.device)
    entrance_w = env.scene.env_origins[env_ids] + nominal + offset

    # Rewards, observations and actions all measure from this point.
    action.entrance_w[env_ids] = entrance_w

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 5] = math.sin(0.5 * yaw)
    pose[:, 6] = math.cos(0.5 * yaw)
    pose[:, :3] = entrance_w - quat_apply(
        pose[:, 3:7], nominal.new_tensor(entrance).expand(n, 3)
    )
    env.scene["fixed_asset"].write_root_link_pose_to_sim_index(
        root_pose=pose, env_ids=env_ids
    )

    for name in loose_parts:
        part = env.scene[name]
        part.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        part.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids
        )


def reset_grasped_peg(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    lateral: float,
    height: tuple[float, float],
    yaw: float | tuple[float, float],
    in_hand: tuple[float, float, float] = (0.0, 0.0, 0.0),
    finger_position: float = 0.004013,
    held_yaw: float = 0.0,
    iterations: int = 15,
) -> None:
    """Place the gripper near the socket with the peg between its fingers.

    Args:
        lateral: Largest X and Y offset of the peg tip [m].
        height: Range of the peg tip above the socket entrance [m].
        yaw: Largest yaw offset, or its lowest and highest value [rad].
        in_hand: Largest peg shift in the gripper: along the pads, across them
            and along the peg [m].
        finger_position: Finger joints that just touch the part [m].
        held_yaw: Yaw of the part relative to the gripper [rad].
    """

    # The first reset passes a slice, later resets pass environment indices.
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)

    robot, peg = env.scene["robot"], env.scene["held_asset"]
    action = env.action_manager.get_term("forge")
    n = len(env_ids)

    # Random peg-tip target.
    yaw_low, yaw_high = yaw if isinstance(yaw, tuple) else (-yaw, yaw)
    low = torch.tensor((-lateral, -lateral, height[0], yaw_low), device=env.device)
    high = torch.tensor((lateral, lateral, height[1], yaw_high), device=env.device)
    offset = sample_uniform(low, high, (n, 4), env.device)

    target_pos = action.entrance_w[env_ids] + offset[:, :3]
    half = 0.5 * (action.cfg.yaw_center + offset[:, 3])
    zero = torch.zeros_like(half)
    target_quat = torch.stack((zero, zero, half.sin(), half.cos()), dim=1)

    # Joint state: arm near the socket, fingers just touching the peg.
    joints = robot.data.default_joint_pos.torch[env_ids].clone()
    joints[:, action.arm_ids] = joints.new_tensor(NEAR_SOCKET)
    joints[:, -2:] = finger_position

    robot.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(joints), env_ids=env_ids
    )
    robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)

    # Damped least-squares inverse kinematics.
    eye = 1e-4 * torch.eye(6, device=env.device)

    for _ in range(iterations):
        tip = action.tip_pose()
        J = tip_jacobian(robot, action.hand_id, action.arm_ids, tip)[env_ids]
        dp, dr = compute_pose_error(
            tip[env_ids, :3], tip[env_ids, 3:], target_pos, target_quat
        )
        error = torch.cat((dp, dr), dim=1).unsqueeze(-1)
        JT = J.transpose(1, 2)

        joints[:, action.arm_ids] += (
            JT @ torch.linalg.solve(J @ JT + eye, error)
        ).squeeze(-1)
        robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)

    # Shift the held part from where the gripper expects it, hidden from the policy.
    # The tip of the held part is not always the origin of its USD file.
    pose = action.tip_pose()[env_ids]
    limit = pose.new_tensor(in_hand)
    shift = sample_uniform(-limit, limit, (n, 3), env.device)
    pose[:, :3] += quat_apply(pose[:, 3:], shift)

    turn = pose.new_tensor((0.0, 0.0, math.sin(0.5 * held_yaw), math.cos(0.5 * held_yaw)))
    pose[:, 3:] = quat_mul(pose[:, 3:], turn.expand(n, 4))
    held_tip = pose.new_tensor(action.cfg.held_tip).expand(n, 3)
    pose[:, :3] -= quat_apply(pose[:, 3:], held_tip)
    peg.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    peg.write_root_com_velocity_to_sim_index(
        root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids
    )
