# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import ArticulationRootBaseCfg, RigidBodyBaseCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

import isaaclab.sim as sim_utils

from isaaclab.assets import RigidObjectCfg
from isaaclab_tasks.contrib.forge.forge_tasks_cfg import ForgePegInsert

from forge.tasks.common.actions import ForgeActionCfg
from forge.tasks.common.colors import spawn_fixed, spawn_held
from forge.tasks.common.physics import create_assembly_physics_cfg
from forge.tasks.common.scene import ForgeBaseSceneCfg

from ... import mdp

_task = ForgePegInsert()

# Precomputed signed-distance grids for the peg and socket meshes.
ASSEMBLY_COLLISION_CFG = sim_utils.NewtonSDFCollisionPropertiesCfg(
    rest_offset=0.0,
    contact_gap=0.005,
    sdf_max_resolution=256,
    sdf_narrow_band_inner=-0.005,
    sdf_narrow_band_outer=0.005,
)


@configclass
class PegInsertionSceneCfg(ForgeBaseSceneCfg):
    """Peg insertion scene with shared FORGE assets."""

    # Socket. Kinematic: a reset can move it, contact forces cannot.
    fixed_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/FixedAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.fixed_asset_cfg.usd_path,
            func=spawn_fixed,
            # Narrows the 9.0 mm hole to 8.49 mm: 0.5 mm clearance, as in the paper.
            scale=(0.943, 0.943, 1.0),
            rigid_props=RigidBodyBaseCfg(kinematic_enabled=True),
            # Release the joint in the USD file that fixes the socket to the world.
            articulation_props=ArticulationRootBaseCfg(fix_root_link=False),
            collision_props=ASSEMBLY_COLLISION_CFG,
            # Low on purpose: a contact uses the larger friction of its two parts,
            # so the randomized peg friction decides.
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=0.1, dynamic_friction=0.1
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.60, 0.0, 0.003),
        ),
    )

    # Gravity-driven insertion peg.
    held_asset = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_task.held_asset_cfg.usd_path,
            func=spawn_held,
            collision_props=ASSEMBLY_COLLISION_CFG,
            mass_props=sim_utils.MassCfg(
                mass=_task.held_asset_cfg.mass,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.60, 0.0, 0.033),
        ),
    )

    # Socket force on the peg, stored for the last 8 physics steps.
    peg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/HeldAsset/forge_round_peg_8mm",
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/FixedAsset/forge_hole_8mm/forge_hole_8mm"
        ],
        history_length=8,
    )


@configclass
class ActionsCfg:
    """Socket-relative XYZ and yaw targets, plus predicted success."""

    forge = ForgeActionCfg()


@configclass
class ObservationsCfg:
    """Noisy sensor data for the policy, true state for the critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        """What a real robot could measure. 20 values."""

        tip_position = ObsTerm(
            func=mdp.tip_position,
            params={"estimated": True},
            noise=GaussianNoiseCfg(std=0.00025),
        )
        tip_yaw = ObsTerm(func=mdp.tip_yaw)
        # Two noisy positions, 1/15 s apart: sqrt(2) * 0.25 mm * 15 Hz.
        tip_velocity = ObsTerm(func=mdp.tip_velocity, params={"linear_noise": 0.0053})
        contact_force = ObsTerm(func=mdp.contact_force, noise=GaussianNoiseCfg(std=1.0))
        force_limit = ObsTerm(func=mdp.force_limit)
        previous_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True

    @configclass
    class CriticCfg(ObsGroup):
        """Noise-free simulation state, used only during training. 30 values."""

        tip_position = ObsTerm(func=mdp.tip_position, params={"estimated": False})
        tip_yaw = ObsTerm(func=mdp.tip_yaw)
        tip_velocity = ObsTerm(func=mdp.tip_velocity)
        contact_force = ObsTerm(func=mdp.contact_force)
        force_limit = ObsTerm(func=mdp.force_limit)
        previous_action = ObsTerm(func=mdp.last_action)
        peg_position = ObsTerm(func=mdp.peg_position)
        arm_joint_position = ObsTerm(func=mdp.arm_joint_position)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Start each episode with the peg held above the socket."""

    # Isaac Lab runs these in order: the socket moves first, then the arm.
    socket = EventTerm(
        func=mdp.reset_socket,
        mode="reset",
        params={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.1)},
    )

    reset = EventTerm(
        func=mdp.reset_grasped_peg,
        mode="reset",
        params={
            "lateral": 0.02,
            "height": (0.005, 0.025),
            "yaw": math.pi / 4,
            "in_hand": (0.003, 0.0, 0.003),
        },
    )

    # New peg friction every episode. Newton only uses the static range.
    friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("held_asset"),
            "static_friction_range": (0.5, 1.0),
            "dynamic_friction_range": (0.5, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )


@configclass
class RewardsCfg:
    """FORGE rewards for the 8 mm peg. Isaac Lab also multiplies each by 1/15 s."""

    # Dense guidance: far, middle and last-millimeter scales.
    keypoint_baseline = RewTerm(
        func=mdp.keypoint_reward, weight=1.0, params={"a": 5.0, "b": 4.0}
    )
    keypoint_coarse = RewTerm(
        func=mdp.keypoint_reward, weight=1.0, params={"a": 50.0, "b": 2.0}
    )
    keypoint_fine = RewTerm(
        func=mdp.keypoint_reward, weight=1.0, params={"a": 100.0, "b": 0.0}
    )

    # Milestones: 2.5 mm and 24 mm deep in the 25 mm socket.
    placed = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.0025})
    success = RewTerm(func=mdp.insertion_bonus, weight=1.0, params={"depth": 0.024})

    # Costs.
    excess_force = RewTerm(func=mdp.excess_force, weight=-0.2)
    action_change = RewTerm(func=mdp.action_change, weight=-0.1)
    success_prediction = RewTerm(
        func=mdp.success_prediction_error,
        weight=-1.0,
        params={"depth": 0.024, "start_ratio": 0.25},
    )


@configclass
class TerminationsCfg:
    """The paper always trains on full-length episodes."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class PegInsertionEnvCfg(ManagerBasedRLEnvCfg):
    """Peg insertion: 15 Hz policy, 120 Hz physics, 10 s episodes."""

    sim: SimulationCfg = SimulationCfg()
    scene: PegInsertionSceneCfg = PegInsertionSceneCfg(num_envs=16, env_spacing=2.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Set simulation timing, physics, and torque control."""

        self.sim.dt = 1.0 / 120.0
        self.decimation = 8
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10.0
        self.sim.physics = create_assembly_physics_cfg()

        # The arm follows our torques, not the built-in position drives.
        arm = self.scene.robot.actuators["panda_arm"]
        arm.stiffness = 0.0
        arm.damping = 0.0

        # Grip strong enough for 5 to 10 N contacts (Isaac Lab Factory gains).
        hand = self.scene.robot.actuators["panda_hand"]
        hand.stiffness = 7500.0
        hand.damping = 173.0
        hand.joint_effort_limit = 40.0
