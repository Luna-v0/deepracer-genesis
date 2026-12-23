"""Too little memory must never lose a training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from os import kill
from os import getpid
from pathlib import Path
from signal import SIGKILL

import pytest
import torch

from experiments.machine_fit import Measurement
from experiments.machine_fit import best_size
from experiments.machine_fit import expected
from experiments.mindr_train import MindrRun
from experiments.shared_training import continue_saved
from experiments.shared_training import folder_of
from experiments.shared_training import save_states
from experiments.shared_training import train_safely
from experiments.stacked_ppo import StackedPpo
from tests.test_stacked_ppo import new_ppo

ROOM = 3  # policies that fit in the pretended memory


def runs(out: Path, count: int) -> list[MindrRun]:
    first = MindrRun("F-cam-lasting-sent4", "allDRwidedelay", 0, out)
    return [replace(first, seed_index=seed) for seed in range(count)]


def train_if_it_fits(group: Sequence[MindrRun]) -> bool:
    if len(group) > ROOM:
        return False
    for run in group:
        (folder_of(run) / "group_size").write_text(str(len(group)))
    return True


def killed_if_it_does_not_fit(group: Sequence[MindrRun]) -> bool:
    if len(group) > ROOM:
        kill(getpid(), SIGKILL)  # what Linux does when the RAM is full
    return train_if_it_fits(group)


def never_fits(group: Sequence[MindrRun]) -> bool:
    return False


@pytest.mark.parametrize("train", [train_if_it_fits, killed_if_it_does_not_fit])
def test_every_policy_gets_trained_in_smaller_groups(tmp_path: Path, train) -> None:
    train_safely(runs(tmp_path, 10), train)
    sizes = [int((folder_of(run) / "group_size").read_text()) for run in runs(tmp_path, 10)]
    assert sizes == [2, 2, 3, 3, 3, 2, 2, 3, 3, 3]


def test_it_says_so_when_not_even_one_policy_fits(tmp_path: Path) -> None:
    with pytest.raises(MemoryError):
        train_safely(runs(tmp_path, 2), never_fits)


def test_half_a_group_continues_with_its_own_policies(tmp_path: Path) -> None:
    group = runs(tmp_path, 4)
    whole = StackedPpo([new_ppo(seed) for seed in range(4)])
    whole.rates += torch.arange(4.0)[:, None]
    save_states(group, whole, 20)
    half = StackedPpo([new_ppo(seed + 10) for seed in range(2)])
    assert continue_saved(group[2:], half) == 20
    assert torch.equal(half.actor.weights, whole.actor.weights[2:])
    assert torch.equal(half.critic.variance, whole.critic.variance[2:])
    assert torch.equal(half.rates, whole.rates[2:])


def test_a_new_training_starts_at_zero(tmp_path: Path) -> None:
    assert continue_saved(runs(tmp_path, 2), StackedPpo([new_ppo(0), new_ppo(1)])) == 0


def measured(policies: int, speed: float, gpu: float) -> Measurement:
    return Measurement(policies, speed, gpu, 8 - gpu, 2.0, 20.0)


def test_memory_of_a_larger_group_is_predicted_on_a_line() -> None:
    done = [measured(10, 60, 2.0), measured(20, 40, 3.0)]
    assert expected(done, 40) == pytest.approx((3.0, 20.0))


def test_the_smallest_group_that_is_almost_fastest_wins() -> None:
    done = [measured(10, 60, 2), measured(20, 33, 3), measured(40, 32, 5)]
    assert best_size(done, worth_it=0.05) == 20
