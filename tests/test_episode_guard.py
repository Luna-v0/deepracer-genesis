"""CPU regression tests for per-track episode starts in rsl-rl."""

import pytest
import torch
from rsl_rl import runners
from tensordict import TensorDict

from deepracer_genesis.algorithms.rsl_rl import learn
from deepracer_genesis.configs.cfgs import get_train_cfg


class _Env:
    device = "cpu"
    num_actions = 2
    num_envs = 16

    def __init__(self, guard):
        self.cfg = {}
        self.max_episode_length = guard
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        return TensorDict({"state": torch.zeros(self.num_envs, 3)}, [self.num_envs])

    def step(self, actions):
        rewards = torch.ones(self.num_envs)
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        return self.get_observations(), rewards, dones, {}


def _ppo_runner(guard):
    cfg = get_train_cfg()
    cfg["num_steps_per_env"] = 2
    cfg["algorithm"]["num_learning_epochs"] = 1
    return runners.OnPolicyRunner(_Env(guard), cfg, device="cpu")


def _distillation_runner(guard):
    cfg = get_train_cfg()
    cfg["num_steps_per_env"] = 2
    cfg["obs_groups"] = {"student": ["state"], "teacher": ["state"]}
    cfg["student"] = cfg.pop("actor")
    cfg["teacher"] = get_train_cfg()["actor"]
    cfg["algorithm"] = {"class_name": "Distillation", "gradient_length": 2}
    runner = runners.DistillationRunner(_Env(guard), cfg, device="cpu")
    runner.alg.load(_ppo_runner(guard).alg.save(), load_cfg=None, strict=True)
    return runner


@pytest.mark.parametrize("build", [_ppo_runner, _distillation_runner])
def test_random_start_uses_each_tracks_budget(build):
    guards = torch.tensor([1, 7, 100, 1000] * 4)
    runner = build(guards.clone())
    torch.manual_seed(41)
    learn(runner, num_learning_iterations=1, init_at_random_ep_len=True)
    ages = runner.env.episode_length_buf
    assert torch.equal(runner.env.max_episode_length, guards)
    assert ages.dtype == torch.long
    assert ((0 <= ages) & (ages < guards)).all()
    assert (ages[3::4] > 100).any()

    # Subsequent training chunks must leave ages and the RNG alone.
    before = ages.clone()
    state = torch.get_rng_state()
    learn(runner, num_learning_iterations=0, init_at_random_ep_len=False)
    assert torch.equal(runner.env.episode_length_buf, before)
    assert torch.equal(torch.get_rng_state(), state)


def test_scalar_start_preserves_native_draw_and_rng_state():
    runner = _ppo_runner(429)
    torch.manual_seed(103)
    expected = torch.randint_like(runner.env.episode_length_buf, high=429)
    state = torch.get_rng_state()
    torch.manual_seed(103)
    learn(runner, num_learning_iterations=0, init_at_random_ep_len=True)
    assert torch.equal(runner.env.episode_length_buf, expected)
    assert torch.equal(torch.get_rng_state(), state)
