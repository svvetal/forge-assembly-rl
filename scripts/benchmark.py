"""Evaluate a trained policy the way the FORGE paper reports it (Table I)."""

import argparse
import math
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Paper-style evaluation of a FORGE policy.")
parser.add_argument("--task", default="Forge-Peg-Insertion-Franka")
parser.add_argument("--checkpoint", default=None, help="Model file. Defaults to the newest one.")
parser.add_argument("--num_envs", type=int, default=255)
parser.add_argument("--force-limit", type=float, default=7.5, help="Force limit [N].")
parser.add_argument("--stiffness", type=float, default=565.0, help="Controller stiffness [N/m].")
parser.add_argument("--stop", type=float, default=0.9, help="Prediction that ends a trial.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--hold", type=float, default=0.0, help="Seconds the prediction must stay above --stop.")
parser.add_argument("--save", default=None, help="CSV file for the error and result of every trial.")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry

import forge.tasks  # noqa: F401
from forge.tasks.peg_insertion import mdp

# Position error of the socket estimate in the paper's three levels [mm].
LEVELS = {"low": (0.0, 1.0), "medium": (1.0, 2.5), "high": (2.5, 5.0)}


def make_cfg():
    """The training environment with one fixed controller, as on the real robot."""

    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed

    action = cfg.actions.forge
    action.force_limit_range = (args.force_limit, args.force_limit)
    action.stiffness_range = (args.stiffness, args.stiffness)
    action.max_step_range = (0.02, 0.02)
    action.dead_zone_range = (0.0, 0.0)

    # The paper places the part centrally in the gripper for these trials.
    cfg.events.reset.params["in_hand"] = (0.0, 0.0, 0.0)

    return cfg


def set_estimate_error(sim) -> torch.Tensor:
    """Give each robot a socket error from one of the three levels.

    Returns:
        Level index of each robot, shape (N,).
    """

    n = sim.num_envs
    level = torch.arange(n, device=sim.device) % len(LEVELS)
    bounds = 1e-3 * torch.tensor(list(LEVELS.values()), device=sim.device)[level]

    # Random direction in 3D, random length inside the level.
    direction = torch.nn.functional.normalize(torch.randn(n, 3, device=sim.device), dim=1)
    radius = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * torch.rand(n, device=sim.device)

    action = sim.action_manager.get_term("forge")
    action.estimate_w[:] = action.entrance_w + radius.unsqueeze(1) * direction

    # The first target must again mean "stay here" for the new estimate.
    start = (action.tip_pose()[:, :3] - action.estimate_w) / action.cfg.position_bound
    action.processed_actions[:, :3] = start.clamp(-1.0, 1.0)

    return level


def report(name, success, stopped, right_stop, duration, mean_force, peak_force):
    """Print one table row."""

    n = len(success)
    rate = success.float().mean().item()
    error = math.sqrt(rate * (1.0 - rate) / n)
    precision = right_stop.sum().item() / max(1, stopped.sum().item())
    recall = right_stop.sum().item() / max(1, success.sum().item())

    print(
        f"{name:8s} n={n:3d}  success={rate:.2f} ({error:.2f})  "
        f"duration={duration.mean():.2f} s  Fmean={mean_force.nanmean():.2f} N  "
        f"Fmax={peak_force.mean():.2f} N  precision={precision:.2f}  recall={recall:.2f}"
    )


def main():
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    checkpoint = args.checkpoint or get_checkpoint_path(
        os.path.abspath(f"logs/rsl_rl/{agent_cfg.experiment_name}"), ".*", r"model_.*\.pt"
    )
    print(f"Checkpoint: {checkpoint}")

    cfg = make_cfg()

    # Each task has its own depth and episode length.
    depth = cfg.rewards.success.params["depth"]
    max_steps = round(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))

    with launch_simulation(cfg, args):
        gym_env = gym.make(args.task, cfg=cfg)
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
        sim = gym_env.unwrapped

        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=sim.device)

        env.reset()
        level = set_estimate_error(sim)
        term = sim.action_manager.get_term("forge")
        error = 1000 * (term.estimate_w - term.entrance_w)
        obs = env.get_observations()

        n, device = sim.num_envs, sim.device
        action = sim.action_manager.get_term("forge")
        running = torch.ones(n, dtype=torch.bool, device=device)
        success = torch.zeros_like(running)
        steps = torch.zeros(n, device=device)
        sure = torch.zeros(n, device=device)
        contact_steps = torch.zeros(n, device=device)
        force_sum = torch.zeros(n, device=device)
        peak = torch.zeros(n, device=device)

        # One step less than an episode, so nothing resets.
        for _ in range(max_steps - 1):
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs))

            # A stopped trial keeps its result and no longer counts forces.
            force = mdp.contact_force(sim).norm(dim=1)
            touching = running & (force > 0.5)
            steps += running
            contact_steps += touching
            force_sum += force * touching
            peak = torch.where(running, torch.maximum(peak, force), peak)

            inserted = mdp.is_inserted(sim, depth)
            success = torch.where(running, inserted, success)

            prediction = 0.5 * (action.processed_actions[:, 4] + 1.0)
            sure = torch.where(prediction < args.stop, torch.zeros_like(sure), sure + sim.step_dt)
            running = running & ((prediction < args.stop) | (sure < args.hold))

        stopped = ~running
        right_stop = stopped & success
        values = (
            success,
            stopped,
            right_stop,
            steps * sim.step_dt,
            force_sum / contact_steps,
            peak,
        )

        print("\nForces: Fmean over steps with contact, Fmax is the peak of each trial.")
        for index, name in enumerate(LEVELS):
            report(name, *(value[level == index] for value in values))
        report("all", *values)

        if args.save:
            with open(args.save, "w") as file:
                file.write("level,error_x_mm,error_y_mm,error_z_mm,success\n")
                for i, e, ok in zip(level.tolist(), error.tolist(), success.tolist()):
                    file.write(f"{list(LEVELS)[i]},{e[0]:.3f},{e[1]:.3f},{e[2]:.3f},{int(ok)}\n")

        env.close()


if __name__ == "__main__":
    main()