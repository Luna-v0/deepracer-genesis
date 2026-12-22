"""A campaign whose cells sleep instead of training: for the campaign tests only.

FAKE_CELL_MODE: ok, abort, hang, raise or restarts. FAKE_CELL_SECONDS: the sleep.
"""

import os
import time

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Pipeline
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.experiment.records import EvalRecord


def run_cell(cell: Cell) -> EvalRecord:
    """Score = hp x on every scoring track, after an optional sleep or crash."""
    mode = os.environ.get("FAKE_CELL_MODE", "ok")
    time.sleep(float(os.environ.get("FAKE_CELL_SECONDS", "0")))
    if mode == "abort":
        os.abort()  # what a CUDA out-of-memory abort looks like from outside
    if mode == "hang":
        time.sleep(3600)
    if mode == "raise":
        raise RuntimeError("deliberate failure")
    rule = "all_finished" if mode == "restarts" else "first_per_env"
    metrics = {
        "mean_speed_mps": float(cell.hp["x"]),
        "halt_rate": 0.0,
        "episode_rule": rule,
    }
    return EvalRecord(
        seed=cell.seed,
        holdout={track: dict(metrics) for track in cell.score_tracks},
        provenance={"gpu": {"name": "fake-gpu", "reason": None}},
        extra={"train_tracks": list(cell.train_tracks)},
    )


CAMPAIGN = Campaign(
    name="fake",
    pipelines={
        "sleepy": Pipeline(
            run_cell=run_cell,
            space={"x": {"type": "float", "low": 0.0, "high": 1.0}},
            baseline={"x": 0.5},
        )
    },
    tracks=tuple(f"track{i}" for i in range(10)),
    trials_per_study=int(os.environ.get("FAKE_TRIALS", "4")),
    search_steps=1000,
    trial_timeout_s=float(os.environ.get("FAKE_TIMEOUT_S", "120")),
    rounds=(0, 1),
    inner_folds=2,
    pruner_startup_trials=100,
    heartbeat_interval_s=1,
    grace_period_s=4,
)
