"""Inspect the FORGE Franka Panda scene without reinforcement learning."""

import argparse
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Inspect the FORGE Franka Panda simulation."
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Number of parallel environments.",
)

parser.add_argument(
    "--inspect-steps",
    type=int,
    default=0,
    help="Number of physics steps. Zero runs until interrupted.",
)

parser.add_argument(
    "--contacts",
    choices=("mujoco", "newton"),
    default="newton",
)

parser.add_argument(
    "--peg-offset-mm",
    type=float,
    default=0.0,
)

parser.add_argument(
    "--grasp-check",
    action="store_true",
    help="Initialize the peg between the finger pads and test grasp stability.",
)

parser.add_argument(
    "--cartesian",
    action="store_true",
    help="Run Cartesian impedance control with the grasped peg.",
)

parser.add_argument(
    "--insert",
    action="store_true",
    help="Carry the grasped peg to the socket and insert it.",
)

add_launcher_args(parser)

args_cli = parser.parse_args()

if args_cli.insert:
    args_cli.cartesian = True

if args_cli.cartesian:
    args_cli.grasp_check = True

if args_cli.grasp_check and (args_cli.peg_offset_mm or args_cli.contacts != "newton"):
    parser.error("--grasp-check uses Newton contacts and zero drop offset")


# ---------------------------------------------------------------------
# Simulation imports
# ---------------------------------------------------------------------

import torch

import isaaclab.sim as sim_utils

from isaaclab.utils import instantiate
from isaaclab.sim import SimulationContext

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from forge.tasks.peg_insertion.config.franka.env_cfg import (
    PegInsertionSceneCfg,
)

from forge.tasks.common.geometry import (
    get_finger_midpoint,
    grasp_geometry,
    world_to_base_pose,
    world_to_env_position,
)

from forge.tasks.common.scene import NOMINAL_TARGET_POS

from isaaclab.utils.math import compute_pose_error

from forge.tasks.common.cartesian import (
    impedance,
    insertion_reference,
    reference,
)

# ---------------------------------------------------------------------
# Inspection scene
# ---------------------------------------------------------------------


# Simulation loop
# ---------------------------------------------------------------------


def run_simulator(sim, scene):
    """Run the Franka inspection simulation."""

    robot = scene["robot"]

    sim_dt = sim.get_physics_dt()

    print("\n========== FORGE SIMULATION ==========")

    print("Physics timestep:", sim_dt)
    print("Physics frequency:", 1.0 / sim_dt)
    print("Number of environments:", scene.num_envs)

    print("\n========== ROBOT JOINTS ==========")

    for index, name in enumerate(robot.joint_names):
        print(f"{index:2d}  {name}")

    print("\n========== ROBOT BODIES ==========")

    for index, name in enumerate(robot.body_names):
        print(f"{index:2d}  {name}")

    # Obtain initial joint states.
    joint_pos_default = robot.data.default_joint_pos.torch.clone()
    joint_vel_default = robot.data.default_joint_vel.torch.clone()

    print("\nJoint position shape:", joint_pos_default.shape)
    print("Joint velocity shape:", joint_vel_default.shape)

    print("\nInitial joint positions:")
    print(joint_pos_default[0].cpu().numpy())

    # Identify the seven arm joints by name.
    arm_joint_ids = [robot.joint_names.index(f"panda_joint{i}") for i in range(1, 8)]

    # Identify the hand and finger link bodies.
    required_bodies = [
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
    ]

    missing_bodies = [name for name in required_bodies if name not in robot.body_names]

    if missing_bodies:
        raise RuntimeError(
            f"Missing robot bodies: {missing_bodies}. "
            f"Available bodies: {robot.body_names}"
        )

    hand_id = robot.body_names.index("panda_hand")

    left_finger_id = robot.body_names.index("panda_leftfinger")

    right_finger_id = robot.body_names.index("panda_rightfinger")

    print("\n========== END-EFFECTOR BODIES ==========")

    print("Hand index:", hand_id)
    print("Left finger index:", left_finger_id)
    print("Right finger index:", right_finger_id)

    # Nominal assembly target in environment coordinates.
    target_pos_e = (
        joint_pos_default.new_tensor(NOMINAL_TARGET_POS)
        .unsqueeze(0)
        .expand(scene.num_envs, -1)
    )

    # Initialize the robot state.
    robot.write_joint_position_to_sim_index(position=joint_pos_default)

    robot.write_joint_velocity_to_sim_index(velocity=joint_vel_default)

    scene.reset()

    def measure():
        """Read the current physical grasp geometry."""

        bodies = robot.data.body_link_pose_w.torch

        return grasp_geometry(
            bodies[:, hand_id],
            bodies[:, left_finger_id],
            bodies[:, right_finger_id],
        )

    # Independent actuator command tensor.
    command = joint_pos_default.clone()

    if args_cli.grasp_check:

        # Refresh forward kinematics.
        sim.forward()

        # Calculate the initial peg pose.
        _, _, initial = measure()

        peg = scene["held_asset"]

        # Place the peg between the finger pads.
        peg.write_root_link_pose_to_sim_index(
            root_pose=initial,
        )

        # Initialize linear and angular velocity to zero.
        peg.write_root_com_velocity_to_sim_index(
            root_velocity=initial.new_zeros((scene.num_envs, 6)),
        )

        # Apply a gentle closing command.
        command[:, robot.joint_names.index("panda_finger_joint1")] = 0.0025

        entrance_w = target_pos_e + scene.env_origins

        def desired_motion(t):
            """Select the scripted trajectory."""

            if args_cli.insert:
                return insertion_reference(initial, entrance_w, t)

            return reference(initial, t)

        worst_slip = 0.0

    step = 0

    print("\n========== SIMULATION STARTED ==========")

    while sim.is_running():

        if args_cli.inspect_steps > 0:
            if step >= args_cli.inspect_steps:
                break

        # Hold the initial joint positions.
        # Hold the arm and apply the finger command.
        # The finger position drive stays active in all modes.
        robot.actuators.target_command.set_position_index(
            value=command,
        )

        if args_cli.cartesian:

            # Desired Cartesian pose and velocity.
            goal, velocity = desired_motion(step * sim_dt)

            # Nominal peg pose from current gripper geometry.
            _, _, tip = measure()

            # Compute seven arm joint torques.
            tau = impedance(
                robot,
                hand_id,
                arm_joint_ids,
                tip,
                goal,
                velocity,
            )

            if not torch.isfinite(tau).all():
                raise RuntimeError("Non-finite arm torque")

            # Apply torque commands only to the arm joints.
            robot.actuators.target_command.set_effort_index(
                value=tau,
                joint_ids=arm_joint_ids,
            )

        # Transfer commands to the simulator.
        scene.write_data_to_sim()

        # Advance physics.
        sim.step()

        # Refresh scene state buffers.
        scene.update(sim_dt)

        step += 1

        if args_cli.cartesian and (step == 1 or step % 60 == 0):

            # Desired pose at the updated simulation time.
            desired, _ = desired_motion(step * sim_dt)

            # Actual physical peg pose.
            actual = peg.data.root_link_pose_w.torch

            # Cartesian position and orientation errors.
            dp, dr = compute_pose_error(
                actual[:, :3],
                actual[:, 3:],
                desired[:, :3],
                desired[:, 3:],
            )

            print(
                f"Step {step}  physical peg tracking  "
                f"{1000 * dp.norm(dim=1).max():.3f} mm  "
                f"{torch.rad2deg(dr.norm(dim=1).max()):.3f} deg"
            )

        if args_cli.insert:

            # Slip: actual peg tip against the tip predicted from the fingers.
            tip_w = peg.data.root_link_pose_w.torch[:, :3]
            slip = 1000 * (tip_w - measure()[2][:, :3]).norm(dim=1)
            worst_slip = max(worst_slip, slip.max().item())

            if step % 60 == 0 or step == args_cli.inspect_steps:
                offset = 1000 * (tip_w - entrance_w)
                lateral = offset[:, :2].norm(dim=1)
                depth = -offset[:, 2]

                # Paper success: at least 24 mm deep and laterally centered.
                success = (depth >= 24.0) & (lateral < 1.0)

                print(
                    f"INSERT {step:4d}  "
                    f"min depth={depth.min():.2f} mm  "
                    f"max lateral={lateral.max():.3f} mm  "
                    f"worst slip={worst_slip:.3f} mm  "
                    f"success={int(success.sum())}/{scene.num_envs}"
                )

        if args_cli.grasp_check and (step in (1, 5, 10, 20, 60) or step % 120 == 0):

            # Nominal peg pose from the measured gripper geometry.
            _, gap, expected = measure()

            # Actual simulated peg pose.
            actual = scene["held_asset"].data.root_link_pose_w.torch

            # Express the actual pose in the expected peg frame.
            dp, dq = world_to_base_pose(
                actual[:, :3],
                actual[:, 3:7],
                expected[:, :3],
                expected[:, 3:7],
            )

            # Total translational error.
            error = torch.linalg.vector_norm(
                dp,
                dim=-1,
            )

            # Relative longitudinal-axis tilt.
            tilt = 2 * torch.asin(
                torch.linalg.vector_norm(
                    dq[:, :2],
                    dim=-1,
                ).clamp(max=1)
            )

            print(
                f"{step:4d}  "
                f"gap={1000*gap[0]:.4f} mm  "
                f"axial={1000*dp[0, 2]:.4f} mm  "
                f"max tip error={1000*error.max():.4f} mm  "
                f"max tilt={torch.rad2deg(tilt.max()):.3f} deg"
            )

        if not args_cli.grasp_check and step in (1, 4, 6, 8, 10, 12, 20, 60, 120):

            pose = scene["held_asset"].data.root_link_pose_w.torch[0]

            # Peg position in environment coordinates.
            p = pose[:3] - scene.env_origins[0]

            # Relative displacement in millimetres.
            delta = (p - target_pos_e[0]) * 1000

            # Radial alignment error.
            r = torch.linalg.vector_norm(delta[:2])

            # Peg tilt relative to the vertical axis.
            tilt = 2 * torch.asin(torch.linalg.vector_norm(pose[3:5]).clamp(max=1))

            print(
                f"{step:3d}  tip_z={1000*p[2]:.3f} mm  "
                f"depth={-delta[2]:.3f} mm  "
                f"r={r:.3f} mm  "
                f"tilt={torch.rad2deg(tilt):.2f} deg"
            )

        # Print diagnostics every 120 physics steps.
        if step == 1 or step % 120 == 0:

            current_pos = robot.data.joint_pos.torch
            current_vel = robot.data.joint_vel.torch

            if not torch.isfinite(current_pos).all():
                raise RuntimeError("Invalid joint positions detected.")

            if not torch.isfinite(current_vel).all():
                raise RuntimeError("Invalid joint velocities detected.")

            arm_error = (
                joint_pos_default[:, arm_joint_ids] - current_pos[:, arm_joint_ids]
            )

            max_error = torch.max(torch.abs(arm_error)).item()

            max_velocity = torch.max(torch.abs(current_vel[:, arm_joint_ids])).item()

            print(
                f"Step: {step:5d} | "
                f"Time: {step * sim_dt:7.2f} s | "
                f"Max arm error: {max_error:.6f} rad | "
                f"Max arm velocity: {max_velocity:.6f} rad/s"
            )

            # Read world-frame link poses.
            body_pose_w = robot.data.body_link_pose_w.torch

            root_pose_w = robot.data.root_link_pose_w.torch

            # Hand pose.
            hand_pos_w = body_pose_w[:, hand_id, :3]
            hand_quat_w = body_pose_w[:, hand_id, 3:7]

            # Finger link positions.
            left_pos_w = body_pose_w[:, left_finger_id, :3]
            right_pos_w = body_pose_w[:, right_finger_id, :3]

            # Finger link midpoint.
            midpoint_w = get_finger_midpoint(
                left_pos_w,
                right_pos_w,
            )

            # Convert world positions to environment coordinates.
            hand_pos_e = world_to_env_position(
                hand_pos_w,
                scene.env_origins,
            )

            midpoint_e = world_to_env_position(
                midpoint_w,
                scene.env_origins,
            )

            # Convert the hand pose to robot base coordinates.
            hand_pos_b, hand_quat_b = world_to_base_pose(
                hand_pos_w,
                hand_quat_w,
                root_pose_w[:, :3],
                root_pose_w[:, 3:7],
            )

            # Measure calibrated grasp geometry.
            center, gap, expected = measure()

            # Express grasp center in the hand frame.
            center_h, _ = world_to_base_pose(
                center,
                hand_quat_w,
                hand_pos_w,
                hand_quat_w,
            )

            print(
                "Pad midpoint in hand (mm)",
                (1000 * center_h[0]).cpu().numpy(),
            )

            print(f"Inner gap {1000 * gap[0]:.4f} mm")

            # Predicted peg tip to socket entrance.
            target_error = target_pos_e - (expected[:, :3] - scene.env_origins)

            # Euclidean distance to the nominal target.
            target_distance = torch.linalg.vector_norm(
                target_error,
                dim=-1,
            )

            print("\n----- Assembly geometry: Environment 0 -----")

            print(
                "Environment origin:",
                scene.env_origins[0].cpu().numpy(),
            )

            print(
                "Hand position (world):",
                hand_pos_w[0].cpu().numpy(),
            )

            print(
                "Hand position (environment):",
                hand_pos_e[0].cpu().numpy(),
            )

            print(
                "Hand position (base):",
                hand_pos_b[0].cpu().numpy(),
            )

            print(
                "Hand quaternion (base):",
                hand_quat_b[0].cpu().numpy(),
            )

            print(
                "Finger midpoint (environment):",
                midpoint_e[0].cpu().numpy(),
            )

            print(
                "Target position (environment):",
                target_pos_e[0].cpu().numpy(),
            )

            print(
                "Target error vector:",
                target_error[0].cpu().numpy(),
            )

            print(f"Distance to target: " f"{target_distance[0].item() * 1000:.2f} mm")

            # Compare local positions across parallel environments.
            if scene.num_envs > 1:

                local_difference = torch.linalg.vector_norm(
                    midpoint_e - midpoint_e[0:1],
                    dim=-1,
                )

                print(
                    "Maximum local midpoint difference: "
                    f"{local_difference.max().item() * 1000:.4f} mm"
                )

    print("\n========== SIMULATION FINISHED ==========")

    print("Total physics steps:", step)


# ---------------------------------------------------------------------
# Main simulation setup
# ---------------------------------------------------------------------


def main():
    """Initialize and launch the FORGE inspection scene."""

    # Newton MJWarp solver.
    solver_cfg = MJWarpSolverCfg(
        use_mujoco_contacts=args_cli.contacts == "mujoco",
        solver="newton",
        integrator="implicitfast",
    )

    if args_cli.grasp_check:
        solver_cfg.cone = "elliptic"
        solver_cfg.impratio = 10.0

    physics_cfg = NewtonCfg(
        solver_cfg=solver_cfg,
        num_substeps=8,
        collision_decimation=1,
    )

    # Contact response for the insertion experiment.
    physics_cfg.default_shape_cfg.ke = 160000.0
    physics_cfg.default_shape_cfg.kd = 800.0

    # Simulation configuration.
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=1.0 / 120.0,
        gravity=(0.0, 0.0, -9.81),
        physics=physics_cfg,
    )

    # Scene configuration.
    scene_cfg = PegInsertionSceneCfg(
        num_envs=args_cli.num_envs,
        env_spacing=4.0,
    )

    if args_cli.grasp_check:
        scene_cfg.robot.init_state.joint_pos["panda_finger_joint.*"] = 0.004013

    if args_cli.cartesian:

        # Disable the arm's built-in position and velocity drives.
        arm = scene_cfg.robot.actuators["panda_arm"]

        arm.stiffness = 0.0
        arm.damping = 0.0

    # Apply lateral peg displacement.
    x, y, z = scene_cfg.held_asset.init_state.pos

    scene_cfg.held_asset.init_state.pos = (
        x + args_cli.peg_offset_mm * 1e-3,
        y,
        z,
    )

    launch_cfg = SimpleNamespace(
        sim=sim_cfg,
        scene=scene_cfg,
    )

    # Launch the required simulation runtime.
    with launch_simulation(launch_cfg, args_cli):

        sim = SimulationContext(sim_cfg)

        # Set the inspection viewpoint.
        sim.set_camera_view(
            [1.5, -1.5, 1.2],
            [0.4, 0.0, 0.4],
        )

        # Create the scene.
        scene = instantiate(scene_cfg)

        # Initialize the physics simulation.
        sim.reset()

        print("\n[INFO] FORGE scene initialized successfully.")

        # Run the simulation.
        run_simulator(sim, scene)


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    main()
