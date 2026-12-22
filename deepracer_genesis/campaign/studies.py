"""The campaign's studies in the database: create, inspect, pause (impure)."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import optuna
from optuna.exceptions import ExperimentalWarning
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.storages import BaseStorage
from optuna.storages import fail_stale_trials
from optuna.study import Study
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.naming import parse_study_name
from deepracer_genesis.campaign.naming import search_prefix
from deepracer_genesis.campaign.naming import study_name
from deepracer_genesis.campaign.selection import StudyLoad
from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.campaign.version import refusals

logger = logging.getLogger(__name__)

#: Trials that count against a study's cap.
LIVE_STATES = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING)

#: User attribute set on a trial that gave way to another at the cap.
WITHDRAWN = "withdrawn"


class CampaignRefused(RuntimeError):
    """This process may not create or work on the campaign; the message says why."""


def load(campaign: Campaign, name: str, storage: BaseStorage) -> Study:
    """Open one study with the campaign's sampler and pruner."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)  # constant_liar: since 2.8
        # constant_liar: running trials count as bad guesses, so parallel workers
        # do not propose the same point. No seed: workers would draw the same start.
        sampler = TPESampler(constant_liar=True)
    return optuna.load_study(
        study_name=name,
        storage=storage,
        sampler=sampler,
        pruner=MedianPruner(n_startup_trials=campaign.pruner_startup_trials),
    )


def create(
    campaign: Campaign,
    storage: BaseStorage,
    code: CodeVersion,
    *,
    allow_dirty: bool = False,
) -> list[str]:
    """Create every search study (again: a no-op) and store the code version in each.

    Raises:
        CampaignRefused: If the code is dirty or differs from an existing study's.
    """
    problems = refusals(code, allow_dirty=allow_dirty)
    if problems:
        raise CampaignRefused("; ".join(problems))
    names = []
    for pipeline_name, pipeline in campaign.pipelines.items():
        for round_ in campaign.rounds:
            name = study_name(campaign.name, pipeline_name, round_)
            study = optuna.create_study(
                study_name=name,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
            )
            if "code" in study.user_attrs:
                stored = CodeVersion.from_dict(study.user_attrs["code"])
                mismatch = refusals(code, stored, allow_dirty=True)
                if mismatch:
                    raise CampaignRefused(f"{name} exists with other code: {mismatch}")
            else:
                study.set_user_attr("code", code.to_dict())
                study.set_user_attr("allow_dirty", allow_dirty)
                study.set_user_attr("paused", False)
                if pipeline.baseline is not None:
                    study.enqueue_trial(dict(pipeline.baseline))
            names.append(name)
    return names


def campaign_studies(campaign: Campaign, storage: BaseStorage) -> list[str]:
    """Names of the campaign's search studies that exist in the database, sorted."""
    prefix = search_prefix(campaign.name)
    return sorted(
        name
        for name in optuna.get_all_study_names(storage)
        if name.startswith(prefix) and parse_study_name(name) is not None
    )


def check_worker(campaign: Campaign, storage: BaseStorage, code: CodeVersion) -> None:
    """Refuse to work unless every study exists and was created with this code.

    Raises:
        CampaignRefused: With every reason, so one run of the command shows them all.
    """
    names = campaign_studies(campaign, storage)
    if not names:
        raise CampaignRefused(
            f"no studies for {campaign.name!r}: run `dr-hpo create` first"
        )
    problems = []
    for name in names:
        attrs = optuna.load_study(study_name=name, storage=storage).user_attrs
        stored = CodeVersion.from_dict(attrs["code"])
        for reason in refusals(
            code, stored, allow_dirty=bool(attrs.get("allow_dirty"))
        ):
            problems.append(f"{name}: {reason}")
    if problems:
        raise CampaignRefused("\n".join(problems))


def set_paused(campaign: Campaign, storage: BaseStorage, paused: bool) -> list[str]:
    """Stop (or restart) handing out new trials of every study; running ones finish."""
    names = campaign_studies(campaign, storage)
    for name in names:
        optuna.load_study(study_name=name, storage=storage).set_user_attr(
            "paused", paused
        )
    return names


def loads(campaign: Campaign, storage: BaseStorage) -> list[StudyLoad]:
    """How full each study is, after failing the trials whose worker went silent.

    Optuna reaps only the study it is asked for, and nobody asks a full one.
    """
    result = []
    for name in campaign_studies(campaign, storage):
        study = load(campaign, name, storage)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            fail_stale_trials(study)
        trials = study.get_trials(deepcopy=False, states=LIVE_STATES)
        result.append(
            StudyLoad(
                name=name,
                live=len(trials),
                running=sum(t.state == TrialState.RUNNING for t in trials),
                cap=campaign.trials_per_study,
                paused=bool(study.user_attrs.get("paused")),
            )
        )
    return result


@dataclass(frozen=True)
class StudyStatus:
    """One row of `dr-hpo status`."""

    name: str
    paused: bool
    counts: dict[str, int]
    best: float | None
    cell_hours: float


@dataclass(frozen=True)
class GpuUse:
    """Cells and wall-clock hours one GPU type spent on the campaign."""

    gpu: str
    cells: int
    hours: float


def status(
    campaign: Campaign, storage: BaseStorage
) -> tuple[list[StudyStatus], list[GpuUse]]:
    """Counts per state, the best value and hours per study; hours per GPU type."""
    rows, per_gpu = [], {}
    for name in campaign_studies(campaign, storage):
        study = optuna.load_study(study_name=name, storage=storage)
        trials = study.get_trials(deepcopy=False)
        counts = {state.name.lower(): 0 for state in TrialState}
        counts[WITHDRAWN] = 0
        for trial in trials:
            key = (
                WITHDRAWN
                if trial.user_attrs.get(WITHDRAWN)
                else trial.state.name.lower()
            )
            counts[key] += 1
        hours = 0.0
        for cell in _cells(trials):
            gpu = per_gpu.setdefault(cell.get("gpu") or "unknown", [0, 0.0])
            gpu[0] += 1
            gpu[1] += cell["seconds"] / 3600
            hours += cell["seconds"] / 3600
        done = [t for t in trials if t.state == TrialState.COMPLETE]
        best = max((t.value for t in done), default=None)
        rows.append(
            StudyStatus(name, bool(study.user_attrs.get("paused")), counts, best, hours)
        )
    gpus = [
        GpuUse(gpu, cells, hours) for gpu, (cells, hours) in sorted(per_gpu.items())
    ]
    return rows, gpus


def _cells(trials: Sequence[FrozenTrial]) -> list[dict]:
    """The cell summaries of every trial that ran; a queued retry holds a copy."""
    return [
        cell
        for trial in trials
        if trial.state != TrialState.WAITING
        for cell in trial.user_attrs.get("cells", [])
    ]
