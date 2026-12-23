"""Several policies in one simulator must drive and see as they would alone with rsl-rl.

``test_stacked_ppo`` compares the learning itself.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner

from deepracer_genesis.seeding import seed_everything
from experiments.camera_motion_features import register
from experiments.mindr_train import Learning
from experiments.mindr_train import MindrRun
from experiments.mindr_train import describe
from experiments.mindr_train import ppo_settings
from experiments.mindr_train import training_sim
from experiments.pure_pursuit import PurePursuit
from experiments.shared_training import check_runs
from experiments.shared_training import train_together

ITERATIONS = 1


@pytest.fixture
def run(tmp_path) -> MindrRun:
    return MindrRun(
        "F-cam-lasting-sent", "allDRwidedelay", 0, tmp_path / "shared", iterations=ITERATIONS,
        entropy=0.001, true_critic=True, base=PurePursuit(waypoint=1), correction_size=0.2,
    )


def weights(run: MindrRun) -> dict[str, torch.Tensor]:
    saved = torch.load(run.out / run.name / "model.pt", weights_only=False)
    return saved["actor_state_dict"]


def test_one_policy_sees_the_same_as_with_the_usual_loop(run: MindrRun) -> None:
    train_together([run])

    register()
    training, _ = describe(run, run.plant)
    seed_everything(training.seed)
    sim = training_sim(run, training)
    seed_everything(training.seed)
    runner = OnPolicyRunner(sim, ppo_settings(run, training), device=str(sim.device))
    runner.learn(ITERATIONS)
    usual = runner.alg.save()["actor_state_dict"]

    shared = weights(run)
    assert shared.keys() == usual.keys()
    # Equal statistics of all inputs mean equal cars, starts, errors and commands.
    for name in ("obs_normalizer._mean", "obs_normalizer._var"):
        torch.testing.assert_close(shared[name], usual[name], rtol=0, atol=1e-5)


def test_two_policies_learn_with_their_own_settings(run: MindrRun) -> None:
    quick = replace(run, out=run.out / "quick", learning=Learning(learning_rate=1e-3))
    train_together([run, quick])
    first, second = (weights(entry) for entry in (run, quick))
    assert not torch.equal(first["mlp.0.weight"], second["mlp.0.weight"])


def test_runs_need_the_same_simulator(run: MindrRun) -> None:
    with pytest.raises(ValueError, match="speed"):
        check_runs([run, replace(run, seed_index=1, speed=2.0)])


def test_runs_need_their_own_folders(run: MindrRun) -> None:
    with pytest.raises(ValueError, match="folder"):
        check_runs([run, replace(run, entropy=0.01)])
