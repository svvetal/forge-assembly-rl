"""FORGE action: a socket-relative target tracked by impedance control."""

import math

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .cartesian import impedance, tip_jacobian
from .geometry import grasp_geometry
from .scene import NOMINAL_TARGET_POS


class ForgeAction(ActionTerm):
    """Five actions in [-1, 1]: x, y, z, yaw and predicted success."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        names = self._asset.joint_names
        bodies = self._asset.body_names

        self.arm_ids = [names.index(f"panda_joint{i}") for i in range(1, 8)]
        self.finger_ids = [names.index("panda_finger_joint1")]
        self.hand_id = bodies.index("panda_hand")
        self.left_id = bodies.index("panda_leftfinger")
        self.right_id = bodies.index("panda_rightfinger")

        self._raw = torch.zeros(self.num_envs, 5, device=self.device)
        self._smooth = torch.zeros_like(self._raw)

        self.action_change = torch.zeros_like(self._raw)

        # Largest allowed contact force in this episode [N].
        self.force_limit = torch.zeros(self.num_envs, device=self.device)

        # Controller of this episode. The policy never sees these values.
        self.stiffness = torch.zeros(self.num_envs, 1, device=self.device)
        self.max_step = torch.zeros(self.num_envs, 1, device=self.device)
        self.dead_zone = torch.zeros(self.num_envs, 3, device=self.device)

        # True socket entrance, and the noisy estimate given to the policy.
        nominal = torch.tensor(NOMINAL_TARGET_POS, device=self.device)
        self.entrance_w = env.scene.env_origins + nominal
        self.estimate_w = self.entrance_w.clone()

    @property
    def action_dim(self) -> int:
        return 5

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._smooth

    def tip_pose(self) -> torch.Tensor:
        """Peg-tip world pose predicted from the gripper, shape (N, 7)."""

        pose = self._asset.data.body_link_pose_w.torch

        return grasp_geometry(
            pose[:, self.hand_id],
            pose[:, self.left_id],
            pose[:, self.right_id],
            self.cfg.tip_offset,
            self.cfg.tip_side,
        )[2]

    def held_tip_position(self) -> torch.Tensor:
        """True tip position of the held part in the world, shape (N, 3)."""

        pose = self._env.scene["held_asset"].data.root_link_pose_w.torch
        tip = pose.new_tensor(self.cfg.held_tip).expand(self.num_envs, 3)

        return pose[:, :3] + quat_apply(pose[:, 3:7], tip)

    def tip_velocity(self) -> torch.Tensor:
        """Peg-tip linear and angular velocity, shape (N, 6)."""

        J = tip_jacobian(self._asset, self.hand_id, self.arm_ids, self.tip_pose())
        dq = self._asset.data.joint_vel.torch[:, self.arm_ids]

        return (J @ dq.unsqueeze(-1)).squeeze(-1)

    def reset(self, env_ids=None):
        """Sample a new socket estimate and start from the current pose."""

        if env_ids is None:
            env_ids = slice(None)

        noise = self.cfg.socket_noise * torch.randn_like(self.entrance_w)
        self.estimate_w[env_ids] = (self.entrance_w + noise)[env_ids]

        # The action that asks the robot to stay where it is.
        tip = self.tip_pose()
        start = torch.zeros_like(self._raw)
        start[:, :3] = (tip[:, :3] - self.estimate_w) / self.cfg.position_bound
        start[:, 3] = (self._yaw(tip) - self.cfg.yaw_center) / self.cfg.yaw_bound
        start[:, 4] = -1.0

        # New force limit and controller for the next episode.
        for value, (low, high) in (
            (self.force_limit, self.cfg.force_limit_range),
            (self.stiffness, self.cfg.stiffness_range),
            (self.max_step, self.cfg.max_step_range),
            (self.dead_zone, self.cfg.dead_zone_range),
        ):
            sample = low + (high - low) * torch.rand_like(value)
            value[env_ids] = sample[env_ids]

        self._raw[env_ids] = 0.0
        self.action_change[env_ids] = 0.0
        self._smooth[env_ids] = start[env_ids].clamp(-1.0, 1.0)

    def process_actions(self, actions: torch.Tensor):
        """Smooth the policy output. Runs at 15 Hz."""

        self._raw[:] = actions
        self.action_change[:] = self.cfg.smoothing * (
            actions.clamp(-1.0, 1.0) - self._smooth
        )
        self._smooth += self.action_change

    def apply_actions(self):
        """Convert the target into joint torques. Runs at 120 Hz."""

        tip = self.tip_pose()

        # Socket-relative position target, limited to max_step from the tip.
        wanted = self.estimate_w + self.cfg.position_bound * self._smooth[:, :3]
        step = (wanted - tip[:, :3]).clamp(-self.max_step, self.max_step)

        # Yaw target, limited in the same way.
        yaw = self._yaw(tip)
        wanted_yaw = self.cfg.yaw_center + self.cfg.yaw_bound * self._smooth[:, 3]
        limit = self.cfg.max_yaw_step
        half = 0.5 * (yaw + (wanted_yaw - yaw).clamp(-limit, limit))

        # Upright peg: only the Z and W quaternion parts are nonzero (XYZW).
        zero = torch.zeros_like(half)
        quat = torch.stack((zero, zero, half.sin(), half.cos()), dim=1)
        goal = torch.cat((tip[:, :3] + step, quat), dim=1)

        tau = impedance(
            self._asset,
            self.hand_id,
            self.arm_ids,
            tip,
            goal,
            torch.zeros(self.num_envs, 6, device=self.device),
            stiffness=self.stiffness,
            damping=2.0 * self.stiffness.sqrt(),
            dead_zone=self.dead_zone,
            held_mass=self.cfg.held_mass,
        )

        command = self._asset.actuators.target_command
        command.set_effort_index(value=tau, joint_ids=self.arm_ids)
        command.set_position_index(
            value=torch.full(
                (self.num_envs, 1), self.cfg.finger_target, device=self.device
            ),
            joint_ids=self.finger_ids,
        )

    @staticmethod
    def _yaw(pose: torch.Tensor) -> torch.Tensor:
        """Yaw of an upright pose, wrapped to [-pi, pi]."""

        yaw = 2.0 * torch.atan2(pose[:, 5], pose[:, 6])

        return torch.atan2(yaw.sin(), yaw.cos())


@configclass
class ForgeActionCfg(ActionTermCfg):
    """Settings from the paper unless noted."""

    class_type: type = ForgeAction
    asset_name: str = "robot"

    tip_offset: float = 0.040
    """Distance from the finger-pad center down to the tip of the held part [m]."""

    tip_side: float = 0.0
    """Distance to the tip along the closing direction of the fingers, for parts that
    are not gripped at their center [m]."""

    held_tip: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Tip of the held part in the frame of its USD file [m]."""

    held_mass: float = 0.019
    """Mass of the held part, for gravity compensation [kg]."""

    position_bound: float = 0.05
    """Targets stay within 5 cm of the estimated socket tip [m]."""

    max_step_range: tuple[float, float] = (0.016, 0.025)
    """Action scale lambda: largest target distance from the tip [m]."""

    yaw_center: float = math.pi / 4
    """Peg yaw when panda_joint7 is near zero [rad]."""

    yaw_bound: float = math.pi / 4
    """Yaw range around the center [rad]."""

    max_yaw_step: float = 0.097
    """Largest yaw target change, from Isaac Lab's Factory task [rad]."""

    stiffness_range: tuple[float, float] = (400.0, 800.0)
    """Translational stiffness kp [N/m]."""

    dead_zone_range: tuple[float, float] = (0.0, 5.0)
    """Commanded force lost on each axis [N]."""

    smoothing: float = 0.2
    """Weight of the newest action, from Isaac Lab's Factory task."""

    socket_noise: float = 0.0025
    """Standard deviation of the socket position estimate [m]."""

    force_limit_range: tuple[float, float] = (5.0, 10.0)
    """Range of the force limit, sampled once per episode [N]."""

    finger_target: float = 0.0
    """Closing command for the finger joint [m]."""
