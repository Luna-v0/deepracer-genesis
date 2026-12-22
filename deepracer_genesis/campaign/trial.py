"""One trial: draw hyperparameters, run its cells in children, report, maybe prune."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from optuna import Trial
from optuna import TrialPruned

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.child import run_in_child
from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.naming import parse_study_name
from deepracer_genesis.campaign.scoring import hpo_score
from deepracer_genesis.campaign.selection import within_cap
from deepracer_genesis.campaign.studies import LIVE_STATES
from deepracer_genesis.campaign.studies import WITHDRAWN
from deepracer_genesis.experiment.cv import suggest_value
from deepracer_genesis.experiment.records import EvalRecord

logger = logging.getLogger(__name__)


class Withdrawn(RuntimeError):
    """Another worker took the study's last slot first; this trial gives way."""


@dataclass
class TrialRunner:
    """The objective handed to `study.optimize`; remembers how its last trial ended.

    Attributes:
        campaign: The campaign.
        campaign_file: Path of the campaign file, loaded again by each child.
        runs_root: This worker's own output folder.
        worker: Worker name stored with each trial (host and pid).
        last_failed: Whether the last trial failed (not pruned, not withdrawn).
    """

    campaign: Campaign
    campaign_file: Path
    runs_root: Path
    worker: str
    last_failed: bool = False

    def __call__(self, trial: Trial) -> float:
        self.last_failed = False
        started = time.monotonic()
        key = parse_study_name(trial.study.study_name)
        assert key is not None
        live = [
            t.number for t in trial.study.get_trials(deepcopy=False, states=LIVE_STATES)
        ]
        if not within_cap(live, trial.number, self.campaign.trials_per_study):
            trial.set_user_attr(WITHDRAWN, True)
            raise Withdrawn(f"{trial.study.study_name} is full")
        pipeline = self.campaign.pipelines[key.pipeline]
        hp = {
            name: suggest_value(trial, name, space)
            for name, space in pipeline.space.items()
        }
        root = self.runs_root / trial.study.study_name / f"trial{trial.number}"
        cells = self.campaign.cells(key.pipeline, key.round, hp, root)
        # A retry inherits the dead attempt's attributes: overwrite, never append.
        trial.set_user_attr("worker", self.worker)
        trial.set_user_attr("cells", [])
        summaries, scores = [], []
        try:
            for step, cell in enumerate(cells):
                remaining = self.campaign.trial_timeout_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise CellFailed(f"trial time limit reached before cell {step}")
                outcome = run_in_child(self.campaign_file, cell, remaining)
                try:
                    score = hpo_score(outcome.record.holdout, cell.score_tracks)
                except ValueError as error:
                    raise CellFailed(f"cell {step}: {error}") from error
                scores.append(score)
                summaries.append(
                    {
                        "run_dir": str(cell.root),
                        "seed": cell.seed,
                        "train_tracks": list(cell.train_tracks),
                        "score_tracks": list(cell.score_tracks),
                        "score": score,
                        "seconds": outcome.seconds,
                        "gpu": _gpu_name(outcome.record),
                        "worker": self.worker,
                    }
                )
                trial.set_user_attr("cells", summaries)
                trial.report(sum(scores) / len(scores), step)
                if step < len(cells) - 1 and trial.should_prune():
                    raise TrialPruned(f"below the median after cell {step}")
        except CellFailed as error:
            self.last_failed = True
            trial.set_user_attr("error", str(error))
            raise
        return sum(scores) / len(scores)


def _gpu_name(record: EvalRecord) -> str | None:
    """The GPU named in a record's provenance, if the cell recorded one."""
    return (record.provenance.get("gpu") or {}).get("name")
