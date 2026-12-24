"""Step a FORGE environment with a simple agent, without training."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the FORGE environment.")
parser.add_argument("--task", default="Forge-Peg-Insertion-Franka")
parser.add_argument("--agent", choices=("hold", "random", "insert"), default="insert")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument(
    "--steps", type=int, default=149, help="Policy steps. A peg episode has 150."
)
parser.add_argument("--socket-noise-mm", type=float, default=2.5)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab_tasks.utils import load_cfg_from_registry

import forge.tasks  # noqa: F401
from forge.tasks.peg_insertion import mdp


def main():
    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    depth = cfg.rewards.success.params["depth"]
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.actions.forge.socket_noise = args.socket_noise_mm * 1e-3

    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg).unwrapped
        obs, _ = env.reset()
        term = env.action_manager.get_term("forge")

        for name, value in obs.items():
            print(f"{name} observation: {tuple(value.shape)}")

        start = 1000 * mdp.peg_position(env)
        print(
            "Start offset (mm), min:",
            start.min(0).values.tolist(),
            "max:",
            start.max(0).values.tolist(),
        )

        hold = term.processed_actions.clone()
        peak = torch.zeros(env.num_envs, device=env.device)

        total = torch.zeros(env.num_envs, device=env.device)

        for step in range(1, args.steps + 1):
            if args.agent == "random":
                action = 2 * torch.rand(env.num_envs, 5, device=env.device) - 1
            else:
                action = hold.clone()

            if args.agent == "insert":
                # Center over the estimated socket for 3 s, then push down.
                action[:, :2] = 0.0
                action[:, 2] = 0.1 if step < 45 else -0.6

                # Predict success from the true state. A policy must learn this.
                action[:, 4] = 2.0 * mdp.is_inserted(env, depth).float() - 1.0

            with torch.inference_mode():
                obs, reward, _, _, _ = env.step(action)

            total += reward

            if not all(torch.isfinite(v).all() for v in obs.values()):
                raise RuntimeError(f"Non-finite observation at step {step}")

            force = mdp.contact_force(env).norm(dim=1)
            peak = torch.maximum(peak, force)

            if step % 15 == 0 or step == args.steps:
                peg = 1000 * mdp.peg_position(env)
                slip = 1000 * (
                    mdp.peg_position(env) - mdp.tip_position(env, False)
                ).norm(dim=1)
                success = mdp.is_inserted(env, depth)
                print(
                    f"{step:4d}  success={int(success.sum())}/{env.num_envs}  "
                    f"force mean={force.mean():.2f} N  peak so far={peak.max():.2f} N  "
                    f"max slip={slip.max():.2f} mm"
                )
                # Weighted reward of each term, averaged over environments.
                terms = env.reward_manager._step_reward.mean(dim=0).tolist()
                names = env.reward_manager.active_terms
                print(
                    "      " + "  ".join(f"{n}={v:.3f}" for n, v in zip(names, terms))
                )

        print(
            f"Episode return: mean={total.mean():.2f}  min={total.min():.2f}  max={total.max():.2f}"
        )

        env.close()


if __name__ == "__main__":
    main()
