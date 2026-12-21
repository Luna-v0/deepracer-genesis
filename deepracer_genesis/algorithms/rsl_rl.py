"""rsl-rl-lib integration: build an OnPolicyRunner over a DeepRacerEnv.

The maintained training backend (the experiment API dispatches here via run_rsl).
"""

from __future__ import annotations

import copy
import os
import pickle
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from rsl_rl.runners import OnPolicyRunner


def learn(
    runner: OnPolicyRunner, *, num_learning_iterations: int, init_at_random_ep_len: bool
) -> None:
    """Run a training chunk with support for per-environment time limits."""
    if init_at_random_ep_len:
        env = runner.env
        limits = env.max_episode_length
        # rsl-rl 5.4 casts the limit to int. Keep its exact randint_like draw
        # whenever that works, including single-environment tensor limits.
        if isinstance(limits, torch.Tensor) and limits.numel() > 1:
            fractions = torch.rand_like(limits, dtype=torch.float64)
            env.episode_length_buf.copy_((fractions * limits).floor())
            init_at_random_ep_len = False
    runner.learn(
        num_learning_iterations=num_learning_iterations,
        init_at_random_ep_len=init_at_random_ep_len,
    )


def build_runner(env, *, vision: bool, log_dir: str, device: str,
                 num_envs: int):
    """OnPolicyRunner over a DeepRacerEnv, with the cfgs pickled next to
    the logs (the eval CLI reloads them)."""
    from rsl_rl.runners import OnPolicyRunner

    from ..configs.cfgs import get_train_cfg

    train_cfg = get_train_cfg(vision=vision)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "cfgs.pkl"), "wb") as f:
        pickle.dump({"env_cfg": env.cfg, "train_cfg": copy.deepcopy(train_cfg),
                     "num_envs": num_envs}, f)
    return OnPolicyRunner(env, train_cfg, log_dir, device=device)
