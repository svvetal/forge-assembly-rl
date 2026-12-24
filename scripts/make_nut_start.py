"""Turn a gear-meshing policy into a starting policy for nut threading."""

import argparse
import os

import torch

parser = argparse.ArgumentParser(description="Prepare the nut-threading start policy.")
parser.add_argument("gear_checkpoint", help="Trained gear-meshing model file.")
parser.add_argument(
    "--output",
    default="logs/rsl_rl/forge_nut_threading/0_start_from_gear/model_0.pt",
)
args = parser.parse_args()

checkpoint = torch.load(args.gear_checkpoint, map_location="cpu", weights_only=False)
actor = checkpoint["actor_state_dict"]

# The fourth output is the yaw. The gear policy only learned small turns, so forget
# it: an output of zero asks for yaw 15 degrees, which turns the nut onto the thread.
actor["mlp.6.weight"][3] = 0.0
actor["mlp.6.bias"][3] = 0.0
checkpoint["iter"] = 0

os.makedirs(os.path.dirname(args.output), exist_ok=True)
torch.save(checkpoint, args.output)
print(f"Saved {args.output}")
