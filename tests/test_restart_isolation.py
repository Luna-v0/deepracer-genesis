"""Cars that start again must not disturb the others: policies share one simulator."""

from __future__ import annotations

from pathlib import Path

import torch

from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv
from experiments.camera_motion_features import register
from experiments.mindr_train import MindrRun
from experiments.mindr_train import describe
from experiments.mindr_train import training_sim

STEPS = 12
RESTART_EVERY = 4  # steps
RESTARTED = slice(None, None, 8)  # cars


def drive(sim: VectorDeepRacerEnv, commands: torch.Tensor, restart: bool) -> torch.Tensor:
    """Drives all cars from the same starts and returns their places after every step.

    Args:
        sim: The simulator.
        commands: ``(steps, cars, 2)`` steering and speed.
        restart: Whether the cars ``RESTARTED`` start again on the way.
    """
    everyone = torch.arange(sim.num_envs, device=sim.device)
    sim.reset_scenarios()
    sim.reset_idx(everyone)
    places = []
    for step, command in enumerate(commands):
        if restart and step % RESTART_EVERY == RESTART_EVERY - 1:
            sim.reset_idx(everyone[RESTARTED].contiguous())
        sim.step(command)
        places.append(sim.car.get_pos().clone())
    return torch.stack(places)


def test_a_restart_does_not_move_other_cars(tmp_path: Path) -> None:
    register()
    run = MindrRun("F-cam-lasting-sent4", "allDRwidedelay", 0, tmp_path)
    training, _ = describe(run, run.plant)
    sim = training_sim(run, training)
    generator = torch.Generator().manual_seed(3)
    commands = torch.rand(STEPS, sim.num_envs, 2, generator=generator) * 0.6 - 0.3

    with torch.inference_mode():
        alone, disturbed = (drive(sim, commands, restart) for restart in (False, True))

    others = torch.ones(sim.num_envs, dtype=torch.bool)
    others[RESTARTED] = False
    assert not torch.equal(alone[:, ~others], disturbed[:, ~others])
    torch.testing.assert_close(alone[:, others], disturbed[:, others], rtol=0, atol=0)
