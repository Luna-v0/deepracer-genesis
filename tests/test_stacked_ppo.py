"""Many policies that learn in one operation must get the weights that rsl-rl gives each alone."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from experiments.stacked_ppo import StackedPpo

POLICIES, CARS, STEPS, ACTIONS = 3, 32, 24, 2
GROUPS = {"actor": ["state"], "critic": ["state", "truth"]}
SIZES = {"state": 7, "truth": 4}


def random_inputs(cars: int) -> TensorDict:
    values = {name: 2 * torch.randn(cars, size) + 1 for name, size in SIZES.items()}
    return TensorDict(values, batch_size=cars)


def new_ppo(seed: int) -> PPO:
    """Builds rsl-rl's PPO with small networks."""
    torch.manual_seed(seed)
    seen = random_inputs(CARS)
    noise = {"class_name": "GaussianDistribution", "init_std": 0.3}
    network = {"hidden_dims": [16, 16], "activation": "relu", "obs_normalization": True}
    actor = MLPModel(seen, GROUPS, "actor", ACTIONS, distribution_cfg=noise, **network)
    critic = MLPModel(seen, GROUPS, "critic", 1, **network)
    storage = RolloutStorage("rl", CARS, STEPS, seen, [ACTIONS])
    ppo = PPO(actor, critic, storage, entropy_coef=0.001, schedule="adaptive")
    ppo.train_mode()
    return ppo


def drive(alone: list[PPO], stacked: StackedPpo) -> TensorDict:
    """Lets the separate policies act on made-up inputs and shows the stack the same steps.

    Returns:
        The last inputs of all cars, in the order of the shared simulator.
    """
    memory = stacked.rollout
    seen = random_inputs(CARS * POLICIES)
    for step in range(STEPS):
        after = random_inputs(CARS * POLICIES)
        reward = torch.randn(CARS * POLICIES)
        done = torch.rand(CARS * POLICIES) < 0.1
        time_outs = done & (torch.rand(CARS * POLICIES) < 0.5)
        stacked.act(seen)
        for place, ppo in enumerate(alone):
            own = slice(place, None, POLICIES)
            # Both must judge the same noisy commands, so the stack takes these.
            memory.actions[step, place] = ppo.act(seen[own])
            memory.log_probs[step, place] = ppo.transition.actions_log_prob
            ppo.process_env_step(after[own], reward[own], done[own], {"time_outs": time_outs[own]})
        stacked.remember(after, reward, done, time_outs)
        seen = after
    return seen


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    """Rounding grows with every update, so it must be tiny for a strict comparison."""
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def test_every_policy_learns_as_it_would_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    alone = [new_ppo(seed) for seed in range(POLICIES)]
    copies = deepcopy(alone)
    stacked = StackedPpo(copies)
    with torch.no_grad():
        seen = drive(alone, stacked)
        for place, ppo in enumerate(alone):
            ppo.compute_returns(seen[place::POLICIES])
    usual = [
        torch.stack([values.squeeze(-1) for values in column], dim=1)
        for column in zip(*((p.storage.returns, p.storage.advantages) for p in alone), strict=True)
    ]
    for ours, theirs in zip(stacked.returns_and_advantages(seen), usual, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=0, atol=1e-5)

    # rsl-rl works out its returns in single precision; both learn from the same numbers here.
    monkeypatch.setattr(stacked, "returns_and_advantages", lambda seen: usual)
    torch.manual_seed(0)
    stacked.learn(seen)
    stacked.copy_back()
    for place, (ppo, copy) in enumerate(zip(alone, copies, strict=True)):
        torch.manual_seed(0)  # the same shuffle
        ppo.update()
        assert stacked.rates[place].item() == pytest.approx(ppo.learning_rate)
        for theirs, ours in ((ppo.actor, copy.actor), (ppo.critic, copy.critic)):
            for name, value in theirs.state_dict().items():
                torch.testing.assert_close(ours.state_dict()[name], value, rtol=0, atol=1e-10)
