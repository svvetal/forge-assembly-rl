# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action, observations and reset for the assembly of the whole gearbox."""

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import compute_pose_error, quat_apply, sample_uniform

from forge.tasks.common.actions import ForgeAction, ForgeActionCfg
from forge.tasks.common.cartesian import impedance, tip_jacobian
from forge.tasks.peg_insertion.mdp.events import NEAR_SOCKET

from .events import NOMINAL_BASE_POS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class PartCfg:
    """One part of the gearbox: where it lies, where it goes and which policy places it."""

    name: str = MISSING
    """Scene name of the part. Its contact sensor is called ``<name>_contact``."""

    task: str = MISSING
    """Task that trained the policy for this part."""

    controller: ForgeActionCfg = MISSING
    """Controller settings of that task."""

    success_depth: float = MISSING
    """Depth below the goal at which the part counts as placed [m]."""

    supply: tuple[float, float, float] = MISSING
    """Where the tip of the part lies at the start, relative to the robot [m]."""

    goal: tuple[float, float, float] = MISSING
    """Goal of the tip in the frame of the base plate [m]."""

    yaw: float = MISSING
    """Yaw of the gripper when it picks up the part and starts the policy [rad]."""

    held_yaw: float = 0.0
    """Yaw of the part relative to the gripper [rad]."""

    fingers_open: float = MISSING
    """Finger position before the grasp and after the release [m]."""

    start_height: float = MISSING
    """Height above the goal at which the policy takes over [m]."""

    time_limit: float = 20.0
    """Longest time for the policy [s]."""


class AssemblyAction(ForgeAction):
    """The FORGE action with two modes: a policy, or a scripted straight motion.

    The scripted mode picks up parts and carries them. Each robot can be in its own mode.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        n, device = self.num_envs, self.device
        self.part = None
        self.scripted = torch.ones(n, dtype=torch.bool, device=device)

        # Scripted motion: XYZ and yaw at its start and end.
        self._from = torch.zeros(n, 4, device=device)
        self._to = torch.zeros(n, 4, device=device)
        self._time = torch.zeros(n, 1, device=device)
        self._duration = torch.ones(n, 1, device=device)

        self._finger_goal = torch.full((n, 1), 0.04, device=device)
        self._finger = self._finger_goal.clone()
        self._posture = torch.tensor(NEAR_SOCKET, device=device)

    def reset(self, env_ids=None):
        """Also stay where the arm is until the next motion starts."""

        super().reset(env_ids)

        # Goal estimate with a random direction and a random error up to the largest one.
        ids = slice(None) if env_ids is None else env_ids
        error = torch.randn_like(self.entrance_w)
        error = error / error.norm(dim=1, keepdim=True)
        error *= self.cfg.largest_error * torch.rand_like(error[:, :1])
        self.estimate_w[ids] = (self.entrance_w + error)[ids]
        start = (self.tip_pose()[:, :3] - self.estimate_w) / self.cfg.position_bound
        self._smooth[ids, :3] = start.clamp(-1.0, 1.0)[ids]

        mask = torch.zeros_like(self.scripted)
        mask[ids] = True
        self.hold(mask)

    def select(self, index: int):
        """Use the controller settings of this part."""

        self.part = self.cfg.parts[index]
        for name in (
            "tip_offset",
            "tip_side",
            "held_tip",
            "yaw_center",
            "yaw_bound",
        ):
            setattr(self.cfg, name, getattr(self.part.controller, name))

        # The gripper is still empty.
        self.cfg.held_mass = 0.0

        base = self._env.scene["fixed_asset"].data.root_link_pose_w.torch[:, :3]
        self.entrance_w[:] = base + base.new_tensor(self.part.goal)

    def move(self, position, yaw: float | None, duration: float):
        """Start a scripted motion of the tip from where it is now.

        Args:
            position: Goal in the world, shape (N, 3).
            yaw: Goal yaw [rad]. None keeps the current one.
            duration: Time for the motion [s].
        """

        tip = self.tip_pose()
        self._from[:] = torch.cat((tip[:, :3], self._yaw(tip).unsqueeze(1)), dim=1)
        self._to[:] = self._from
        self._to[:, :3] = position
        if yaw is not None:
            self._to[:, 3] = yaw
        self._time[:] = 0.0
        self._duration[:] = duration
        self.scripted[:] = True

    def hold(self, mask: torch.Tensor):
        """Stop the policy of these robots and stay where they are."""

        tip = self.tip_pose()
        here = torch.cat((tip[:, :3], self._yaw(tip).unsqueeze(1)), dim=1)
        self._from[mask] = here[mask]
        self._to[mask] = here[mask]
        self.scripted |= mask

    def set_fingers(self, position: float):
        """New finger goal [m]. The fingers move there at 5 cm/s."""

        self._finger_goal[:] = position

    def start_policy(self):
        """Hand over to the policy as at the start of a training episode."""

        ids = torch.arange(self.num_envs, device=self.device)
        self._env.action_manager.reset(ids)
        self.scripted[:] = False

    def tip_error(self) -> torch.Tensor:
        """Distance to the end of the scripted motion [m]."""

        return (self.tip_pose()[:, :3] - self._to[:, :3]).norm(dim=1)

    def part_tip(self, part: PartCfg) -> torch.Tensor:
        """True tip of a part relative to its goal [m]."""

        pose = self._env.scene[part.name].data.root_link_pose_w.torch
        tip = pose.new_tensor(part.controller.held_tip).expand(self.num_envs, 3)
        base = self._env.scene["fixed_asset"].data.root_link_pose_w.torch[:, :3]

        return pose[:, :3] + quat_apply(pose[:, 3:7], tip) - base - base.new_tensor(part.goal)

    def is_placed(self, part: PartCfg, radius: float = 0.0025) -> torch.Tensor:
        """Whether a part is centered and deep enough."""

        tip = self.part_tip(part)

        return (tip[:, 2] < -part.success_depth) & (tip[:, :2].norm(dim=1) < radius)

    def held_tip_position(self) -> torch.Tensor:
        """True tip position of the current part in the world, shape (N, 3)."""

        part = self.part or self.cfg.parts[0]
        base = self._env.scene["fixed_asset"].data.root_link_pose_w.torch[:, :3]

        return self.part_tip(part) + base + base.new_tensor(part.goal)

    def apply_actions(self):
        """Joint torques of the policy or of the scripted motion. Runs at 120 Hz."""

        super().apply_actions()

        dt = self._env.physics_dt
        change = (self._finger_goal - self._finger).clamp(-0.05 * dt, 0.05 * dt)
        self._finger += change
        command = self._asset.actuators.target_command

        # Quintic interpolation: starts and ends at rest.
        self._time += dt
        u = (self._time / self._duration).clamp(0.0, 1.0)
        s = u**3 * (10 - 15 * u + 6 * u**2)
        ds = 30 * u**2 * (1 - u) ** 2 / self._duration
        delta = self._to - self._from
        point = self._from + s * delta
        velocity = torch.zeros(self.num_envs, 6, device=self.device)
        velocity[:, :3] = ds * delta[:, :3]
        velocity[:, 5:] = ds * delta[:, 3:]

        half = 0.5 * point[:, 3]
        zero = torch.zeros_like(half)
        quat = torch.stack((zero, zero, half.sin(), half.cos()), dim=1)
        tip = self.tip_pose()
        tau = impedance(
            self._asset,
            self.hand_id,
            self.arm_ids,
            tip,
            torch.cat((point[:, :3], quat), dim=1),
            velocity,
            held_mass=self.cfg.held_mass,
        )

        # Long motions: pull the elbow back without moving the hand.
        J = tip_jacobian(self._asset, self.hand_id, self.arm_ids, tip)
        eye = torch.eye(7, device=self.device)
        free = eye - J.transpose(1, 2) @ torch.linalg.solve(
            J @ J.transpose(1, 2) + 1e-4 * eye[:6, :6], J
        )
        q = self._asset.data.joint_pos.torch[:, self.arm_ids]
        dq = self._asset.data.joint_vel.torch[:, self.arm_ids]
        pull = 10.0 * (self._posture - q) - 3.0 * dq
        tau = tau + (free @ pull.unsqueeze(-1)).squeeze(-1)
        limit = self._asset.data.joint_effort_limits.torch[:, self.arm_ids]
        tau = tau.clamp(-limit, limit)

        ids = self.scripted.nonzero().squeeze(1).to(torch.int32)
        if len(ids) > 0:
            command.set_effort_index(value=tau[ids], joint_ids=self.arm_ids, env_ids=ids)
            command.set_position_index(
                value=self._finger[ids], joint_ids=self.finger_ids, env_ids=ids
            )


@configclass
class AssemblyActionCfg(ForgeActionCfg):
    """Controller settings change with the part. See :class:`PartCfg`."""

    class_type: type = AssemblyAction

    largest_error: float = 0.0025
    """Largest error of the goal position given to the policy [m]."""

    parts: tuple[PartCfg, ...] = ()
    """All parts in the order of the assembly."""


def held_contact_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Force on the current part from what it is mounted on, as in its own task [N]."""

    action = env.action_manager.get_term("forge")
    part = action.part or action.cfg.parts[0]
    history = env.scene[f"{part.name}_contact"].data.force_matrix_w_history.torch

    return history.mean(dim=1).reshape(env.num_envs, -1, 3).sum(dim=1)


def _place(env, name: str, position: torch.Tensor, yaw: float, env_ids):
    """Put a part here, at rest."""

    n = len(env_ids)
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, :3] = position
    pose[:, 5], pose[:, 6] = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
    env.scene[name].write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    return pose


def reset_assembly(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    base_shift: float,
    supply_shift: float,
    bolts: dict[str, tuple[float, float, float]],
    bolt_yaw: float,
    stands: dict[str, tuple[float, float, float]],
    hand: tuple[float, float, float] = (0.50, 0.0, 0.25),
    iterations: int = 40,
) -> None:
    """Empty base plate, all parts lying beside it, gripper open above the table.

    Args:
        base_shift: Largest shift of the base plate in X and Y [m].
        supply_shift: Largest shift of each lying part in X and Y [m].
        bolts: Position of each bolt on the base plate [m].
        bolt_yaw: Yaw of the bolts, the same as in the nut task [rad].
        stands: Position of the stands relative to the robot [m].
        hand: Start position of the gripper relative to the robot [m].
    """

    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)

    n = len(env_ids)
    action = env.action_manager.get_term("forge")
    origin = env.scene.env_origins[env_ids]

    def shift(limit):
        offset = torch.zeros(n, 3, device=env.device)
        offset[:, :2] = sample_uniform(-limit, limit, (n, 2), env.device)
        return offset

    base = origin + origin.new_tensor(NOMINAL_BASE_POS) + shift(base_shift)
    _place(env, "fixed_asset", base, 0.0, env_ids)
    for name, position in bolts.items():
        _place(env, name, base + base.new_tensor(position), bolt_yaw, env_ids)
    for name, position in stands.items():
        _place(env, name, origin + base.new_tensor(position), 0.0, env_ids)

    for part in action.cfg.parts:
        yaw = part.yaw + part.held_yaw
        tip = base.new_tensor(part.controller.held_tip).expand(n, 3)
        turn = base.new_tensor((0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)))
        position = origin + base.new_tensor(part.supply) + shift(supply_shift)
        _place(env, part.name, position - quat_apply(turn.expand(n, 4), tip), yaw, env_ids)
        env.scene[part.name].write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids
        )

    # Arm above the table with open fingers. Damped least-squares inverse kinematics.
    robot = env.scene["robot"]
    joints = robot.data.default_joint_pos.torch[env_ids].clone()
    joints[:, action.arm_ids] = joints.new_tensor(NEAR_SOCKET)
    joints[:, -2:] = 0.04
    robot.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(joints), env_ids=env_ids
    )
    robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)

    goal = origin + origin.new_tensor(hand)
    half = 0.125 * math.pi
    quat = origin.new_tensor((0.0, 0.0, math.sin(half), math.cos(half))).expand(n, 4)
    eye = 1e-3 * torch.eye(6, device=env.device)
    for _ in range(iterations):
        tip = action.tip_pose()
        J = tip_jacobian(robot, action.hand_id, action.arm_ids, tip)[env_ids]
        dp, dr = compute_pose_error(tip[env_ids, :3], tip[env_ids, 3:], goal, quat)
        error = torch.cat((dp, dr), dim=1).clamp(-0.1, 0.1).unsqueeze(-1)
        JT = J.transpose(1, 2)
        joints[:, action.arm_ids] += (JT @ torch.linalg.solve(J @ JT + eye, error)).squeeze(-1)
        robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)
