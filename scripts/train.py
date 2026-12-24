"""Train a FORGE task with RSL-RL."""

import sys

import warp as wp

# Isaac Lab does not use Warp gradients. Skipping them halves the kernel build time.
wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_train_cli

import forge.tasks  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(run_train_cli(["--rl_library", "rsl_rl", *sys.argv[1:]]))
