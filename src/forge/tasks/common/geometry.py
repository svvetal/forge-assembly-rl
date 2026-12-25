"""Shared coordinate-frame utilities for FORGE tasks."""

import torch

from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_apply,
    subtract_frame_transforms,
)


def world_to_env_position(
    position_w: torch.Tensor,
    env_origins: torch.Tensor,
) -> torch.Tensor:
    """Convert world positions to environment-local positions.

    Args:
        position_w: World positions with shape (N, 3).
        env_origins: Environment origins with shape (N, 3).

    Returns:
        Environment-local positions with shape (N, 3).
    """

    return position_w - env_origins


def world_to_base_pose(
    position_w: torch.Tensor,
    quaternion_w: torch.Tensor,
    base_position_w: torch.Tensor,
    base_quaternion_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express a world-frame pose relative to the robot base.

    All quaternions use XYZW convention.
    """

    position_b, quaternion_b = subtract_frame_transforms(
        base_position_w,
        base_quaternion_w,
        position_w,
        quaternion_w,
    )

    return position_b, quaternion_b


def get_finger_midpoint(
    left_finger_position: torch.Tensor,
    right_finger_position: torch.Tensor,
) -> torch.Tensor:
    """Calculate the midpoint of the two finger link origins."""

    return 0.5 * (left_finger_position + right_finger_position)


def grasp_geometry(
    hand: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    tip_offset: float = 0.040,
    tip_side: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calculate the grasp center, pad gap and nominal peg pose.

    Args:
        hand: Hand world pose, shape (N, 7).
        left: Left finger world pose, shape (N, 7).
        right: Right finger world pose, shape (N, 7).
        tip_offset: Distance from the pad center down to the tip of the held part [m].
        tip_side: Distance to the tip along the closing direction of the fingers [m].

    Returns:
        Grasp center in world coordinates, shape (N, 3).
        Inner finger-pad gap in metres, shape (N,).
        Nominal peg world pose, shape (N, 7).

    Quaternion convention is XYZW.
    """

    # Inner pad surface in each finger's local frame.
    face = left.new_tensor((0.0, -0.00002, 0.04525)).expand_as(left[:, :3])

    # Transform both opposing pad surfaces into world coordinates.
    a = left[:, :3] + quat_apply(
        left[:, 3:7],
        face,
    )

    b = right[:, :3] + quat_apply(
        right[:, 3:7],
        face,
    )

    # Physical grasp center.
    center = 0.5 * (a + b)

    # Distance between opposing pad surfaces.
    gap = torch.linalg.vector_norm(
        a - b,
        dim=-1,
    )

    # The tip of the held part lies along the hand's local positive Z-axis.
    offset = center.new_tensor((0.0, tip_side, tip_offset)).expand_as(center)

    # Reverse the peg's longitudinal axis relative to the hand.
    flip = center.new_tensor((1.0, 0.0, 0.0, 0.0)).expand_as(hand[:, 3:7])

    # Calculate the nominal peg pose.
    tip, quat = combine_frame_transforms(
        center,
        hand[:, 3:7],
        offset,
        flip,
    )

    return center, gap, torch.cat((tip, quat), dim=-1)
