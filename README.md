# Robotic assembly by touch

**A robot arm fits a peg, meshes a gear, threads a nut and builds a whole planetary gearbox without knowing exactly where
the parts go.** It feels the contact force and searches. This is an independent reimplementation of NVIDIA's FORGE [[1]](#references) in
Isaac Lab, trained on one laptop GPU. There are no cameras, and everything in this repository is in simulation.

[Project page with videos](https://svvetal.github.io/forge-assembly-rl/) · [Real-robot report (PDF)](docs/project-report.pdf) · [References](#references)

![Three trained policies: peg insertion, gear meshing and nut threading](docs/skills.gif)

*The first recorded trial of each task, in real time. Orange is the part in the gripper.*

![The robot assembles the planetary gearbox](docs/assembly.gif)

*The whole gearbox: a ring, four gears and three nuts, 20 times faster than real time.*

| Task | Success | Trials | Mean time | "Done" signal correct |
|---|---|---|---|---|
| **Peg insertion**, 8 mm peg, 0.5 mm clearance | **98%** | 255 | 2.9 s | 99% |
| **Gear meshing**, between two other gears | **99%** | 129 | 4.1 s | 99% |
| **M16 nut threading**, still being improved | **86%** | 384 | 2.7 s | 86% |
| **Gearbox: outer ring** over three bolts, "done" for 2 s | **95%** | 129 | 6.2 s | 96% |
| **Gearbox: small gear** on its pin, teeth in the ring | **91%** | 129 | 3.7 s | 91% |
| **Gearbox: large gear** between three small gears | **94%** | 129 | 5.4 s | 95% |
| **Whole gearbox**, eight parts in a row | **10 of 16** | 16 | 4.8 min | |

Single tasks are measured under the paper's test conditions: a fixed controller, a 7.5 N force limit and up to 5 mm of
position error. The whole gearbox uses the same controller and up to 2.5 mm of error. The
paper reports results from a real robot, which is much harder, so these numbers are not a comparison with it.

## Success by position error

![Success and failure of every trial over the position error](docs/circles.png)

Like figure 4 of the paper: 129 trials per task, a third in each ring. The peg and the medium gear hardly
notice the error. The nut does: 95% with up to 1 mm of error, 74% with 2.5 to 5 mm. Success here means that the
part is still in place when the policy says it is done. The data is in `docs/trials`, and
`scripts/plot_circles.py` draws the plot.

## The problem

A robot that locates a hole with a camera is often wrong by a few millimetres, and an 8 mm peg in an 8.5 mm hole leaves only
a quarter of a millimetre on each side. Scripted pushing inserted 13 to 37% of the pegs in my tests. FORGE trains a policy to
search by touch instead, and adds two ideas:

- **A force limit as an input.** The policy is told how hard it may push and pays a penalty for pushing harder.
- **A "done" signal.** The policy predicts its own success, so the robot knows when to stop.

## How it works

| Part | What it does |
|---|---|
| **Observation** | 20 noisy values: tip position, yaw and velocity, contact force, force limit, last action |
| **Policy** | 2-layer LSTM (1024 units) trained with PPO [[2]](#references). The critic sees the true state |
| **Action** | target position, wrist yaw and predicted success, 15 times per second |
| **Controller** | impedance control that turns the target into joint torques, 120 times per second |
| **Randomisation** | stiffness, step size, lost joint force, friction, force limit, part positions and grip |

The reward for closing the distance *d* to the goal is `1 / (exp(-a d) + b + exp(a d))` at three scales. Two bonuses mark
entering the hole and full insertion. Force above the limit, jerky actions and wrong success predictions cost reward.

## The whole gearbox

`scripts/assemble.py` chains the skills, as in the paper. For each part, a scripted motion picks it up and carries it above its
goal. Then the policy of that part takes over until it predicts success with more than 90% for 2 seconds.

| Part | Placed, 16 trials |
|---|---|
| Ring | 16 |
| Small gears | 16, 16, 15 |
| Large gear | 15 |
| Nuts | 15, 14, 14 |

After the policy, the robot grips each nut again and turns it twice more. This scripted step is not in the paper. Without it,
an earlier run completed 2 of 16 gearboxes, because the wrist turns only about half a turn at once.

## What went wrong, and how I fixed it

- **The policy parked the peg beside the socket.** The first run inserted 0 of 64 pegs while the reward kept rising, because
  the depth also counted next to the hole. Now it only counts over the hole.
- **Gears turned together.** Neighbouring gears had too little friction, so their teeth never lined up. With the paper's
  friction range, the same policy went from 82% to 99%.
- **It said "done" too early with a soft controller.** Training on random controllers raised the share of correct signals
  there from 32% to 66%.

- **The ring was "done" before it was down.** Waiting for 2 seconds of sure predictions raised its success from 71% to 95%
  without new training.

## Where it still falls short

- **Nut threading is not finished.** Failed nuts are mostly turned before the thread catches, the policy never turns back, and it still
  reports success. A penalty for turning early and harder starting angles did not fix this.
- **It hardly reacts to the force limit.** Raising the limit from 5 to 10 N changes the mean force only from 6.7 to 7.6 N.
- **The gearbox test is small.** With 16 trials, the true rate can be anywhere from about 39% to 82%. The robot also knows
  where to pick up each part.
- **One training seed** per task, and these policies have not run on a real robot. In a separate course project, I was part of a
  team of four that ran FORGE peg insertion on a real Franka, with policies trained in NVIDIA's own environment. See the
  [report](docs/project-report.pdf).

## Run it

Put this repository next to an [Isaac Lab](https://github.com/isaac-sim/IsaacLab) checkout. I used commit `0e073af`.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
git clone https://github.com/svvetal/forge-assembly-rl.git forge
cd forge && uv sync

# train the peg task; the gear and nut tasks work the same way
uv run python scripts/train.py --task Forge-Peg-Insertion-Franka --num_envs 256 --max_iterations 200 --viz none

# continue from a trained policy of another task
uv run python scripts/train.py --task Forge-Gear-Meshing-Franka --num_envs 256 --max_iterations 150 --viz none --checkpoint <model.pt>

# the paper's test: success, time, forces, precision and recall
uv run python scripts/benchmark.py --task Forge-Peg-Insertion-Franka --viz none

# assemble the whole gearbox with the newest policy of each skill
uv run python scripts/assemble.py --num_envs 4 --viz none
```

Tasks: `Forge-Peg-Insertion-Franka`, `Forge-Gear-Meshing-Franka`, `Forge-Nut-Threading-Franka`, `Forge-Gearbox-Ring-Franka`,
`Forge-Gearbox-Small-Gear-Franka`, `Forge-Gearbox-Center-Gear-Franka`. Training 256 robots needs about
3.1 GB of GPU memory. The trained policies are not in this repository because each file is about 320 MB.

| Path | What it holds |
|---|---|
| `src/forge/tasks/common/` | controller, grasp geometry, robot, scene and physics settings |
| `src/forge/tasks/peg_insertion/` | observations, rewards and resets, and the peg environment |
| `src/forge/tasks/gear_meshing/` | the gear environment, which inherits from the peg task |
| `src/forge/tasks/nut_threading/` | the nut environment, which inherits from the peg task |
| `src/forge/tasks/gearbox/` | the gearbox parts, their three tasks and the whole assembly |
| `scripts/` | training, assembly, evaluation, the paper's test and scene checks |

## References

1. [FORGE: Force-Guided Exploration for Robust Contact-Rich Manipulation under Uncertainty](https://arxiv.org/abs/2408.04587). M. Noseworthy, B. Tang, B. Wen, et al. 2024.
2. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. 2017.
3. [Factory: Fast Contact for Robotic Assembly](https://arxiv.org/abs/2205.03532). Y. Narang, K. Storey, I. Akinola, et al. RSS 2022.
4. [IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality](https://arxiv.org/abs/2305.17110). B. Tang, M. A. Lin, I. Akinola, et al. RSS 2023.

Not affiliated with NVIDIA. The robot and part models come from Isaac Lab. BSD-3-Clause.
