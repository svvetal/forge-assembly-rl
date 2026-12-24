"""Play a trained FORGE policy."""

import sys

from isaaclab_rl.entrypoints import run_play_cli

import forge.tasks  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(run_play_cli(["--rl_library", "rsl_rl", *sys.argv[1:]]))
