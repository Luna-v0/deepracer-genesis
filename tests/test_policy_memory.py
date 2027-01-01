"""The memory study: errors by place, the stacked networks, and learning from sequences."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from experiments.feature_match.road_values import NAMES
from experiments.policy_memory.inputs import ROW
from experiments.policy_memory.inputs import VALUE_COUNT
from experiments.policy_memory.inputs import PlaceErrors
from experiments.policy_memory.networks import ALL
from experiments.policy_memory.networks import TODAY
from experiments.policy_memory.networks import StateModel
from experiments.policy_memory.networks import TodayModel
from experiments.policy_memory.recordings import NO_MOMENT
from experiments.policy_memory.recordings import completed
from experiments.policy_memory.recordings import moments_by_place
from experiments.policy_memory.recordings import split_looks
from experiments.policy_memory.training import ARMS
from experiments.policy_memory.training import HISTORY
from experiments.policy_memory.training import STATE
from experiments.policy_memory.training import MemoryPpo

POLICIES, CARS, STEPS, TRUTH = 2, 16, 6, 3
CPU = torch.device("cpu")


def seen_by(cars: int) -> TensorDict:
    """Makes up what some cars see."""
    values = {"state": torch.randn(cars, len(ALL)), "true_values": torch.randn(cars, TRUTH)}
    return TensorDict(values, batch_size=cars)


def new_ppo(arm: str, seed: int) -> PPO:
    """Builds rsl-rl's PPO with the networks of one arm.

    Args:
        arm: Key of ``ARMS``.
        seed: Seed of the first weights.
    """
    torch.manual_seed(seed)
    seen, usual = seen_by(CARS), {"activation": "relu", "obs_normalization": True}
    groups = {"actor": ["state"], "critic": ["state", "true_values"]}
    noise = {"class_name": "GaussianDistribution", "init_std": 0.2}
    actor = ARMS[arm].model(seen, groups, "actor", 2, hidden_dims=list(ARMS[arm].hidden),
                            distribution_cfg=noise, **usual)
    critic = TodayModel(seen, groups, "critic", 1, hidden_dims=[32], **usual)
    return PPO(actor, critic, RolloutStorage("rl", CARS, STEPS, seen, [2]), schedule="adaptive",
               num_mini_batches=4)


def new_stack(arm: str) -> MemoryPpo:
    """Builds the PPO of two policies of one arm."""
    algorithms = [new_ppo(arm, seed) for seed in range(POLICIES)]
    return MemoryPpo(algorithms, arm=ARMS[arm], least_spread=0.05, folders=[])


def gone_through(model: StateModel, rows: torch.Tensor, ended: torch.Tensor) -> torch.Tensor:
    """Lets PyTorch's own GRU cell answer step by step.

    Args:
        model: One policy.
        rows: ``(steps, cars, ROW)``.
        ended: ``(steps, cars)`` True where a car starts again after the step.
    """
    state, answers = torch.zeros(rows.shape[1], model.cell.hidden_size), []
    for row, end in zip(rows, ended, strict=True):
        state = model.cell(model.obs_normalizer(row), state)
        answers.append(model.mlp(state))
        state = state * ~end[:, None]
    return torch.stack(answers)


@pytest.mark.parametrize("arm", ARMS)
def test_all_arms_have_about_the_same_size(arm: str) -> None:
    numbers = sum(part.numel() for part in new_ppo(arm, 0).actor.parameters())
    assert numbers == pytest.approx(70_000, rel=0.02)


@pytest.mark.parametrize("arm", [name for name in ARMS if name != STATE])
def test_the_stack_answers_like_each_network_alone(arm: str) -> None:
    stack, seen = new_stack(arm), seen_by(CARS * POLICIES)
    answers = stack.actor(stack.by_policy(stack.actor.inputs(seen)))
    for place, model in enumerate(stack.actor.models):
        torch.testing.assert_close(answers[place], model(seen[place::POLICIES]))


def test_the_gru_answers_like_pytorch_and_learns_from_the_same_answers() -> None:
    stack, steps = new_stack(STATE), [seen_by(CARS * POLICIES) for _ in range(2 * STEPS)]
    models, rows, ended, driven = deepcopy(stack.actor.models), [], [], []
    for step, seen in enumerate(steps):
        rows.append(stack.by_policy(stack.actor.inputs(seen)))
        driven.append(stack.actor(rows[-1]).detach())
        ended.append(torch.rand(POLICIES, CARS) < 0.2)
        stack.actor.forget(ended[-1])
        if step == STEPS - 1:
            stack.first_state.copy_(stack.actor.state.detach())
    for place, model in enumerate(models):
        alone = gone_through(model, *(torch.stack(all_)[:, place] for all_ in (rows, ended)))
        torch.testing.assert_close(torch.stack(driven)[:, place], alone, atol=1e-5, rtol=1e-4)
    stack.rollout.dones[:] = torch.stack(ended[STEPS:]).float()
    inputs = torch.stack(rows[STEPS:]).transpose(0, 1).flatten(1, 2)
    answers = torch.stack(driven[STEPS:]).transpose(0, 1).flatten(1, 2)
    for picks in stack.minibatches():
        stack.picks = picks
        again = stack.means(inputs[:, picks])
        torch.testing.assert_close(again, answers[:, picks], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arm", (HISTORY, STATE))
def test_a_memory_learns_what_only_the_past_shows(arm: str) -> None:
    stack, seen, lost = new_stack(arm), one_changing_value(None), []
    nobody = torch.zeros(CARS * POLICIES, dtype=torch.bool)
    for _ in range(80):
        with torch.no_grad():
            for _ in range(STEPS):
                steering = stack.act(seen)[:, 0]
                lost.append((steering - 0.5 * seen["state"][:, ROW]).square())
                seen = one_changing_value(seen)
                stack.remember(seen, -lost[-1], nobody, nobody)
        stack.learn(seen)
    means = torch.stack(lost).mean(dim=1)
    print(arm, means[: 10 * STEPS].mean(), means[-10 * STEPS :].mean())
    assert means[-10 * STEPS :].mean() < 0.7 * means[: 10 * STEPS].mean()


def one_changing_value(before: TensorDict | None) -> TensorDict:
    """Makes up what cars see next, when only the first road value ever changes.

    Args:
        before: What they saw one decision earlier, or None at a start.
    """
    seen = seen_by(CARS * POLICIES)
    seen["state"][:, 1:] = 0
    if before is not None:
        seen["state"][:, ROW:] = before["state"][:, :-ROW]
    return seen


def test_todays_columns_are_the_values_and_four_commands() -> None:
    rows = torch.arange(len(ALL))
    sent = [row * ROW + VALUE_COUNT + part for row in range(4) for part in range(2)]
    assert rows[list(TODAY)].tolist() == [*range(VALUE_COUNT), *sent]


def test_a_place_gets_the_moment_in_which_the_car_was_there() -> None:
    along = moments_by_place(np.array([0.95, 1.2, 1.4, 0.1, 0.3]), 1, 1.5)
    assert along[[9, 12, 14, 0, 2]].tolist() == [0, 1, 2, 2, 3]
    assert along[5] == NO_MOMENT
    against = moments_by_place(np.array([0.3, 0.1, 1.4]), -1, 1.5)
    assert against[[2, 0, 14]].tolist() == [0, 1, 1]


def test_another_drive_goes_on_after_a_crash() -> None:
    drives = np.array([[1, NO_MOMENT, NO_MOMENT], [4, 5, NO_MOMENT]])
    assert completed(drives).tolist() == [[1, 5, NO_MOMENT], [4, 5, NO_MOMENT]]


def test_half_of_the_looks_of_a_direction_are_only_for_the_test() -> None:
    assert split_looks(np.array([-1, 1, 1, 1])) == ([0, 1, 2], [3])
    assert split_looks(np.array([-1, 1, -1, 1])) == ([0, 1], [2, 3])


def test_cars_follow_drives_of_their_own_direction(tmp_path: Path) -> None:
    errors = np.repeat(np.arange(5, dtype=np.float32)[:, None], len(NAMES), axis=1)
    errors[-1] = 0
    np.savez(tmp_path / "errors.npz", tracks=np.array(["a", "b"]), errors=errors,
             moments=np.array([[0, 1], [2, 3], [4, 4]], dtype=np.int32),
             first=np.array([[0, 0], [0, 1]]), count=np.array([[0, 0], [1, 1]]))
    replay = PlaceErrors(tmp_path / "errors.npz", ["b", "a"], 4, CPU)
    track, sign = torch.tensor([0, 0, 1, 0]), torch.tensor([-1, 1, 1, 1])
    replay.choose(torch.arange(3), track, sign, torch.tensor([0.9, 0.0, 0.5]))
    read = replay.at(torch.tensor([0.05, 0.15, 0.05, 0.05]))[:, 0]
    assert read.tolist() == [0.0, 3.0, 0.0, 0.0]
    assert replay.drive.tolist() == [0, 1, 2, 2]
