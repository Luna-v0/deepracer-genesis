"""The usual way to train the tries of a method: one after the other."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import ceil

from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment.records import EvalRecord
from deepracer_genesis.experiment.run import run
from deepracer_genesis.experiment.spec import EnvSpec
from deepracer_genesis.experiment.spec import ExperimentSpec
from deepracer_genesis.experiment.stages import Evaluation
from deepracer_genesis.experiment.stages import Pipeline

# What a check compares. Not clean laps: a training episode can be too short for a lap.
CHECK_METRIC = "mean_laps"


def train_alone(cells: Sequence[Cell]) -> list[EvalRecord]:
    """Train every cell in its own simulator, then test the driver of its best check.

    Args:
        cells: The trainings to do.

    Returns:
        One record for each cell, in the same order. `holdout` is the test on the scoring
        tracks; `metrics` is the last driver on the training tracks.
    """
    return [_train_one(cell) for cell in cells]


def _train_one(cell: Cell) -> EvalRecord:
    """Train one cell, with its checks and its early stop.

    Args:
        cell: The training to do.

    Returns:
        Its record.
    """
    experiment = experiment_of(cell)
    stop = None
    if cell.stop is not None:
        stop = {
            "metric": CHECK_METRIC,
            "patience": cell.stop.patience,
            "min_steps": cell.stop.least_checks * experiment.eval_every_steps,
            "min_delta": cell.stop.least_gain,
        }
    return run(experiment, root=str(cell.root), early_stop=stop)


def experiment_of(cell: Cell) -> ExperimentSpec:
    """Add what the campaign decides: tracks, seed, steps, checks and the test.

    Args:
        cell: One training, with a pipeline that names no tracks.

    Returns:
        The full experiment. In its test every car drives one lap; the time allowed
        depends only on the length of the track.

    Raises:
        ValueError: If the pipeline names tracks itself or does not fit together.
    """
    experiment = checked(cell.pipeline)
    test = replace(
        experiment.eval,
        real_tracks=cell.score_tracks,
        holdout_laps=1,
        holdout_best=True,
        best_metric=CHECK_METRIC,
        keep_dr=_randomisation_in_the_test(cell.pipeline),
    )
    return replace(
        experiment,
        env=replace(experiment.env, tracks=cell.train_tracks),
        eval=test,
        seed=cell.seed,
        total_env_steps=cell.steps,
        eval_every_steps=_steps_between_checks(experiment, cell),
        variant=cell.method_name,
    )


def _randomisation_in_the_test(pipeline: Pipeline) -> tuple[str, ...]:
    """Choose what stays random when the scoring tracks are driven.

    Args:
        pipeline: The cell's pipeline.

    Returns:
        What its Evaluation stage says, or else "*", the same world as in training.
    """
    for stage in pipeline.stages:
        if isinstance(stage, Evaluation) and stage.keep_dr is not None:
            return stage.keep_dr
    return ("*",)


def _steps_between_checks(experiment: ExperimentSpec, cell: Cell) -> int:
    """Spread the checks over the training, in whole learning steps.

    Args:
        experiment: The pipeline's experiment, for its cars and driving steps.
        cell: The cell, for its steps and its number of checks.

    Returns:
        Environment steps from one check to the next, rounded up, so that there are
        never more checks than asked for.
    """
    learning_step = experiment.env.num_envs * experiment.algorithm.ppo["horizon"]
    learning_steps = max(1, cell.steps // learning_step)
    return ceil(learning_steps / cell.checks) * learning_step


def checked(pipeline: Pipeline) -> ExperimentSpec:
    """Refuse a pipeline that would train or test on tracks of its own choice.

    Args:
        pipeline: What a method's pipeline function returned.

    Returns:
        The pipeline's experiment, still without the campaign's tracks.

    Raises:
        ValueError: If the pipeline names tracks itself or does not fit together.
    """
    experiment = pipeline.build()
    if experiment.env.tracks != EnvSpec.tracks or experiment.eval.real_tracks:
        raise ValueError("the campaign gives the tracks: name none in the pipeline")
    return experiment
