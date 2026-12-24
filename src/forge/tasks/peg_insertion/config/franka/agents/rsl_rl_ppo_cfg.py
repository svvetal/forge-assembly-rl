# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Recurrent PPO for FORGE, based on NVIDIA's settings for this task."""

    num_steps_per_env = 128
    max_iterations = 200
    save_interval = 25
    experiment_name = "forge_peg_insertion"
    clip_actions = 1.0

    # The actor sees noisy sensor data, the critic sees the true state.
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = RslRlRNNModelCfg(
        rnn_type="lstm",
        rnn_hidden_dim=1024,
        rnn_num_layers=2,
        hidden_dims=[512, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="log"
        ),
    )
    critic = RslRlRNNModelCfg(
        rnn_type="lstm",
        rnn_hidden_dim=1024,
        rnn_num_layers=2,
        hidden_dims=[512, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        gamma=0.995,
        lam=0.95,
        clip_param=0.2,
        entropy_coef=0.0,
        value_loss_coef=2.0,
        use_clipped_value_loss=True,
        num_learning_epochs=4,
        num_mini_batches=32,
        learning_rate=1.0e-4,
        schedule="adaptive",
        desired_kl=0.008,
        max_grad_norm=1.0,
    )
