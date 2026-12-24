"""Measure how often a trained policy succeeds, over one episode."""

import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a FORGE policy.")
parser.add_argument("--task", default="Forge-Peg-Insertion-Franka")
parser.add_argument(
    "--checkpoint", default=None, help="Model file. Defaults to the newest one."
)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--socket-noise-mm", type=float, default=2.5)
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


def main():
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    checkpoint = args.checkpoint or get_checkpoint_path(
        os.path.abspath(f"logs/rsl_rl/{agent_cfg.experiment_name}"),
        ".*",
        r"model_.*\.pt",
    )
    print(f"Checkpoint: {checkpoint}")

    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.actions.forge.socket_noise = args.socket_noise_mm * 1e-3

    # Each task has its own depths and episode length.
    placed = cfg.rewards.placed.params["depth"]
    success = cfg.rewards.success.params["depth"]
    steps = round(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))

    with launch_simulation(cfg, args):
        gym_env = gym.make(args.task, cfg=cfg)
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
        sim = gym_env.unwrapped

        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=sim.device)

        env.reset()
        obs = env.get_observations()
        peak = torch.zeros(sim.num_envs, device=sim.device)

        # One step less than an episode, so nothing resets.
        for step in range(1, steps):
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs))

            peak = torch.maximum(peak, mdp.contact_force(sim).norm(dim=1))

            if step % 15 == 0 or step == steps - 1:
                peg = 1000 * mdp.peg_position(sim)
                print(
                    f"{step:4d}  placed={int(mdp.is_inserted(sim, placed).sum())}  "
                    f"success={int(mdp.is_inserted(sim, success).sum())}/{sim.num_envs}  "
                    f"median offset={peg[:, :2].norm(dim=1).median():.1f} mm  "
                    f"median depth={-peg[:, 2].median():.1f} mm  "
                    f"mean peak force={peak.mean():.1f} N"
                )

        env.close()


if __name__ == "__main__":
    main()
