"""World-frame impedance for the fixed-base Panda with a grasped peg."""

import math

import torch

from isaaclab.utils.math import compute_pose_error, quat_mul


def tip_jacobian(robot, hand_id, arm_ids, tip):
    """Calculate the 6x7 geometric Jacobian at the nominal peg tip."""

    data = robot.data

    # Fixed-base articulations exclude the root Jacobian row.
    J = data.body_link_jacobian_w.torch[:, hand_id - 1][:, :, arm_ids].clone()

    # World-frame displacement from hand origin to peg tip.
    r = tip[:, :3] - data.body_link_pose_w.torch[:, hand_id, :3]

    # Shift the linear Jacobian to the peg tip.
    J[:, :3] += torch.linalg.cross(
        J[:, 3:],
        r.unsqueeze(-1),
        dim=1,
    )

    return J


def reference(initial, t):
    """Generate a smooth XYZ and yaw trajectory."""

    # Hold for 0.25 seconds, then move for 2 seconds.
    u = min(1.0, max(0.0, (t - 0.25) / 2.0))

    # Quintic interpolation.
    s = u**3 * (10 - 15 * u + 6 * u**2)

    # Time derivative of the interpolation.
    ds = 30 * u**2 * (1 - u) ** 2 / 2.0

    # Desired yaw rotation.
    yaw = math.radians(5)

    # XYZ displacement and angular displacement.
    delta = initial.new_tensor((0.030, 0.010, -0.020, 0.0, 0.0, yaw))

    # World-frame yaw quaternion in XYZW convention.
    h = yaw * s / 2

    rot = initial.new_tensor((0.0, 0.0, math.sin(h), math.cos(h)))

    # Desired position.
    pos = initial[:, :3] + s * delta[:3]

    # Desired orientation.
    q0 = initial[:, 3:]

    quat = quat_mul(
        rot.expand_as(q0),
        q0,
    )

    return torch.cat((pos, quat), dim=1), ds * delta


def insertion_reference(initial, entrance, t):
    """Move above the socket, then lower the peg into it.

    Args:
        initial: Initial peg-tip world pose, shape (N, 7).
        entrance: Socket entrance world position, shape (N, 3).
        t: Time in seconds.
    """

    above = entrance + entrance.new_tensor((0.0, 0.0, 0.055))
    seated = entrance + entrance.new_tensor((0.0, 0.0, -0.0245))

    if t < 4.25:
        start, end, begin, duration = initial[:, :3], above, 0.25, 4.0
    else:
        start, end, begin, duration = above, seated, 4.25, 2.0

    # Same quintic interpolation as reference().
    u = min(1.0, max(0.0, (t - begin) / duration))
    s = u**3 * (10 - 15 * u + 6 * u**2)
    ds = 30 * u**2 * (1 - u) ** 2 / duration

    pos = start + s * (end - start)
    vel = ds * (end - start)

    # Hold the initial orientation.
    goal = torch.cat((pos, initial[:, 3:]), dim=1)

    return goal, torch.cat((vel, torch.zeros_like(vel)), dim=1)


def impedance(
    robot,
    hand_id,
    arm_ids,
    tip,
    goal,
    velocity,
    stiffness=1800.0,
    damping=155.0,
    dead_zone=0.0,
    held_mass=0.019,
):
    """Compute Cartesian impedance torques for the seven arm joints."""

    # Peg-tip Jacobian.
    J = tip_jacobian(
        robot,
        hand_id,
        arm_ids,
        tip,
    )

    # Current arm joint velocities.
    dq = robot.data.joint_vel.torch[:, arm_ids]

    # Cartesian velocity error.
    dv = velocity - (J @ dq.unsqueeze(-1)).squeeze(-1)

    # World-frame position and axis-angle orientation errors.
    dp, dr = compute_pose_error(
        tip[:, :3],
        tip[:, 3:],
        goal[:, :3],
        goal[:, 3:],
    )

    # Translational spring and damper.
    force = stiffness * dp + damping * dv[:, :3]

    # Dead zone: the first few newtons of each axis are lost, as with joint friction.
    force = force.sign() * (force.abs() - dead_zone).clamp(min=0.0)

    # Approximate compensation for the weight of the held part.
    force[:, 2] += held_mass * 9.81

    # Rotational spring and damper.
    moment = 85 * dr + 10 * dv[:, 3:]

    # Six-dimensional Cartesian wrench.
    wrench = torch.cat(
        (force, moment),
        dim=1,
    )

    # Map Cartesian wrench into joint torques.
    tau = (J.transpose(1, 2) @ wrench.unsqueeze(-1)).squeeze(-1)

    # Robot gravity compensation and joint damping.
    tau += robot.data.gravity_compensation_forces.torch[:, arm_ids] - 0.4 * dq

    # Respect the configured actuator effort limits.
    limits = robot.data.joint_effort_limits.torch[:, arm_ids]

    return tau.clamp(-limits, limits)
