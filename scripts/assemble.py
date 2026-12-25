# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assemble the whole gearbox: scripted pick-up, then one trained policy for each part.

A policy ends when it predicts success with more than 90%, as in the paper, for 2 seconds.
"""

import argparse
import math
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--parts", nargs="+", default=None, help="Only these parts, such as: ring nut_1.")
parser.add_argument("--threshold", type=float, default=0.9, help="Predicted success that ends a policy.")
parser.add_argument("--hold", type=float, default=2.0, help="Seconds the prediction must stay above it.")
parser.add_argument("--error-mm", type=float, default=2.5, help="Largest error of the goal position.")
parser.add_argument("--extra-turns", type=int, default=2, help="How often to grip and turn each nut again.")
for _skill in ("ring", "small-gear", "center-gear", "nut"):
    parser.add_argument(f"--{_skill}", default=None, help="Model file. Defaults to the newest one.")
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

TASK = "Forge-Gearbox-Assembly-Franka"
MODELS = {
    "Forge-Gearbox-Ring-Franka": args.ring,
    "Forge-Gearbox-Small-Gear-Franka": args.small_gear,
    "Forge-Gearbox-Center-Gear-Franka": args.center_gear,
    "Forge-Nut-Threading-Franka": args.nut,
}

# The tip travels at this height above the table [m].
TRAVEL_HEIGHT = 0.12


def load_policies(env, tasks):
    """Load one policy for each task."""

    policies = {}
    for task in tasks:
        cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        cfg = handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version())
        path = MODELS[task] or get_checkpoint_path(
            os.path.abspath(f"logs/rsl_rl/{cfg.experiment_name}"), ".*", r"model_.*\.pt"
        )
        print(f"{task}: {path}")
        runner = create_rsl_rl_runner(env, cfg, log_dir=None)
        runner.load(path)
        policies[task] = runner.get_inference_policy(device=env.unwrapped.device)

    return policies


class Assembler:
    """Runs all robots through the same steps at the same time."""

    def __init__(self, env):
        self.env = env
        self.sim = env.unwrapped
        self.action = self.sim.action_manager.get_term("forge")
        self.idle = torch.zeros(self.sim.num_envs, 5, device=self.sim.device)
        self.dt = self.sim.step_dt
        self.time = 0.0

    def step(self, actions=None):
        with torch.inference_mode():
            obs = self.env.step(self.idle if actions is None else actions)[0]
        self.time += self.dt
        return obs

    def wait(self, seconds: float):
        for _ in range(round(seconds / self.dt)):
            self.step()

    def move(self, position, yaw, seconds: float):
        self.action.move(position, yaw, seconds)
        self.wait(seconds + 0.2)

    def pick(self, part):
        """Scripted: take the part and carry it above its estimated goal."""

        action, origin = self.action, self.sim.scene.env_origins
        supply = origin + origin.new_tensor(part.supply)
        above = supply.clone()
        above[:, 2] = TRAVEL_HEIGHT

        action.set_fingers(part.fingers_open)
        self.move(above, part.yaw, 3.0)
        self.move(supply, part.yaw, 2.0)
        error = action.tip_error()

        action.set_fingers(0.0)
        self.wait(0.8)
        action.cfg.held_mass = part.controller.held_mass
        self.move(above, part.yaw, 1.5)

        start = action.entrance_w.clone()
        start[:, 2] += part.start_height
        travel = start.clone()
        travel[:, 2] = TRAVEL_HEIGHT
        self.move(travel, part.yaw, 3.0)
        self.move(start, part.yaw, 1.5)

        # Did the part come along?
        tip = action.held_tip_position() - action.tip_pose()[:, :3]
        return error, tip.norm(dim=1)

    def place(self, part, policy):
        """Policy: runs until it predicts success."""

        action = self.action
        action.start_policy()
        policy.reset()
        obs = self.env.get_observations()
        n = self.sim.num_envs
        seconds = torch.full((n,), float("nan"), device=self.sim.device)
        sure = torch.zeros(n, device=self.sim.device)
        start = self.time

        while self.time - start < part.time_limit and not bool(action.scripted.all()):
            with torch.inference_mode():
                command = policy(obs)
            obs = self.step(command)
            predicted = 0.5 * (action.processed_actions[:, 4] + 1.0)
            sure = torch.where(predicted > args.threshold, sure + self.dt, 0.0 * sure)
            done = (sure > args.hold) & ~action.scripted
            seconds[done] = self.time - start
            action.hold(done)

        # Robots that ran out of time also stop here.
        action.hold(~action.scripted)
        return seconds

    def turn_again(self, part):
        """Scripted: grip the nut again and turn it once more, like a hand would.

        The wrist can turn only about half a turn at once. Some nuts are not yet at the
        start of the thread by then. After two more grips, every nut had a full turn and
        the quarter turn that it needs on the thread.
        """

        action = self.action
        here = action.tip_pose()
        yaw = action._yaw(here)

        # Flat sides come every 60 degrees: go back as far as the wrist allows.
        side = math.pi / 3
        back = yaw + side * torch.floor((math.radians(120.0) - yaw) / side)

        action.set_fingers(part.fingers_open)
        self.wait(0.6)
        self.move(here[:, :3], back, 3.0)
        action.set_fingers(0.0)
        self.wait(0.8)

        # The goal is 3 mm lower: a light push of about 5 N.
        down = here[:, :3].clone()
        down[:, 2] -= 0.003
        self.move(down, math.radians(-85.0), 4.0)

    def release(self, part):
        """Scripted: open the fingers and go up."""

        action = self.action
        action.set_fingers(part.fingers_open)
        self.wait(0.6)
        action.cfg.held_mass = 0.0
        up = action.tip_pose()[:, :3].clone()
        up[:, 2] = TRAVEL_HEIGHT
        self.move(up, None, 1.5)


def main():
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed

    # One fixed controller, as in scripts/benchmark.py and on the real robot.
    action = cfg.actions.forge
    action.force_limit_range = (7.5, 7.5)
    action.stiffness_range = (565.0, 565.0)
    action.max_step_range = (0.02, 0.02)
    action.dead_zone_range = (0.0, 0.0)
    action.largest_error = 1e-3 * args.error_mm
    parts = [p for p in cfg.actions.forge.parts if args.parts is None or p.name in args.parts]

    with launch_simulation(cfg, args):
        env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=None)
        policies = load_policies(env, dict.fromkeys(part.task for part in parts))
        env.reset()
        robot = Assembler(env)
        action = robot.action
        robot.wait(0.5)

        for part in parts:
            action.select(cfg.actions.forge.parts.index(part))
            reach, slip = robot.pick(part)
            seconds = robot.place(part, policies[part.task])
            before = -1000 * action.part_tip(part)[:, 2]
            if part.name.startswith("nut"):
                for _ in range(args.extra_turns):
                    robot.turn_again(part)
            robot.release(part)
            placed = action.is_placed(part)
            depth = -1000 * action.part_tip(part)[:, 2]
            fmt = lambda x: " ".join(f"{v:6.1f}" for v in x.tolist())
            print(
                f"{robot.time:6.1f} s  {part.name:13s} placed={int(placed.sum())}/{len(placed)}"
                f"  reach error mm [{fmt(1000 * reach)}]  shift in hand mm [{fmt(1000 * slip)}]"
                f"  policy s [{fmt(seconds)}]  depth mm [{fmt(before)}], after release [{fmt(depth)}]",
                flush=True,
            )

        table = torch.stack([action.is_placed(part) for part in parts])
        print("\nAt the end:")
        for part, row in zip(parts, table):
            print(f"  {part.name:13s} {int(row.sum())}/{len(row)}")
        print(f"  complete      {int(table.all(dim=0).sum())}/{table.shape[1]}")

        env.close()


if __name__ == "__main__":
    main()
