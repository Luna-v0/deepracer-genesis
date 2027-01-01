"""End-to-end: one network from pictures to commands learns by reward."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from deepracer_genesis.experiment import PPO
from experiments.camera_drivers import CameraDriverRun
from experiments.camera_drivers import CameraPolicy
from experiments.camera_drivers import reward_settings
from experiments.campaign_ways import pictures
from experiments.campaign_ways.chain import END_TO_END
from experiments.campaign_ways.chain import PICTURES_AND_COMMANDS
from experiments.campaign_ways.chain import TRUTH_AND_COMMANDS
from experiments.campaign_ways.chain import check_inputs
from experiments.campaign_ways.chain import check_ppo
from experiments.campaign_ways.chain import check_stages
from experiments.campaign_ways.chain import description
from experiments.campaign_ways.chain import stage
from experiments.campaign_ways.new_process import in_new_process
from experiments.campaign_ways.scoring import Driver
from experiments.campaign_ways.scoring import record
from experiments.campaign_ways.scoring import score
from experiments.campaign_ways.stages import CommandSpread
from experiments.campaign_ways.stages import DriverPolicy
from experiments.campaign_ways.stages import SlowerActor
from experiments.three_ways.inputs import prepare

if TYPE_CHECKING:
    from deepracer_genesis.campaign.plan import Cell
    from deepracer_genesis.experiment import EvalRecord


def train(cells: Sequence[Cell]) -> list[EvalRecord]:
    """Train and score the cells, one after the other; one alone nearly fills an 8 GB card.

    Args:
        cells: The trainings.

    Returns:
        One record per cell, in the same order.
    """
    for cell in cells:
        learn([cell])
        score([Driver(cell)])
    return [record(cell) for cell in cells]


def learn(cells: Sequence[Cell]) -> None:
    """Train the cells without the scoring, one after the other.

    Args:
        cells: See ``train``.
    """
    for cell in cells:
        check_stages(cell.pipeline, END_TO_END)
        in_new_process(train_one, cell)


def train_one(cell: Cell) -> None:
    """Train one cell in this program.

    Args:
        cell: The training.
    """
    prepare()
    pictures.train([cell], run_of(cell))


def run_of(cell: Cell) -> CameraDriverRun:
    """Translate a cell into the pilot's training by reward.

    Args:
        cell: The training.

    Returns:
        The pilot's run, with the simulator and the learning of the chain.
    """
    chain = cell.pipeline
    check_inputs(stage(chain, DriverPolicy), PICTURES_AND_COMMANDS, TRUTH_AND_COMMANDS)
    check_ppo(stage(chain, PPO))
    policy = CameraPolicy("driver", cell.seed)
    run = replace(
        pictures.shared_run([cell], description(chain, cell.train_tracks), [policy]),
        least_spread=stage(chain, CommandSpread).least,
        actor_rate_share=stage(chain, SlowerActor).share,
    )
    return replace(run, policies=(replace(policy, settings=learning(cell, run)),))


def learning(cell: Cell, run: CameraDriverRun) -> dict:
    """Build rsl-rl's settings: the pilot's, with every value that the chain names.

    Args:
        cell: The training.
        run: Its run, for the way the pilot names inputs and networks.

    Returns:
        What ``OnPolicyRunner`` takes; PPO's own values come from the description.
    """
    chain = cell.pipeline
    settings = reward_settings(run, run.spec, run.policies[0])
    settings["algorithm"]["entropy_coef"] = stage(chain, PPO).entropy_coef
    settings["actor"]["distribution_cfg"]["init_std"] = stage(chain, CommandSpread).start
    critic = stage(chain, DriverPolicy).critic_mlp
    settings["critic"].update(
        hidden_dims=list(critic["hidden"]), activation=critic["activation"]
    )
    return settings
