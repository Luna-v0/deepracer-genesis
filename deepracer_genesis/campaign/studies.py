"""Manage a campaign's search studies and reclaim stale Optuna trials."""

from __future__ import annotations

from collections.abc import Mapping
from warnings import catch_warnings
from warnings import simplefilter

from optuna import create_study
from optuna import get_all_study_names
from optuna import load_study
from optuna.exceptions import ExperimentalWarning
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.storages import BaseStorage
from optuna.storages import fail_stale_trials
from optuna.study import Study
from optuna.trial import TrialState

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.selection import StudyLoad
from deepracer_genesis.campaign.storage import startup_storage

LIVE_STATES = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING)
WITHDRAWN = "withdrawn"


class CampaignRefused(RuntimeError):
    """The worker has another version than the campaign in the database."""


def open_study(campaign: Campaign, study_name: str, storage: BaseStorage) -> Study:
    """Open an existing study with the campaign's sampler and pruner.

    Args:
        campaign: Configuration with the limits of the pruner.
        study_name: Optuna name, for example "thesis_jan.search.state.r0".
        storage: Shared Optuna study storage.

    Returns:
        The configured Optuna study.

    Raises:
        KeyError: If the study does not exist.
    """
    with catch_warnings():
        simplefilter("ignore", ExperimentalWarning)
        # Count running trials as bad guesses so workers avoid their parameters.
        sampler = TPESampler(constant_liar=True)
    return load_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=MedianPruner(
            n_startup_trials=campaign.pruner_startup_trials,
            n_warmup_steps=campaign.pruner_startup_cells - 1,
        ),
    )


def create_studies(campaign: Campaign, storage: BaseStorage) -> list[str]:
    """Create the search studies that are missing.

    Args:
        campaign: Configuration defining version, methods and rounds.
        storage: Optuna storage, with startup serialized by the caller.

    Returns:
        Database names of the configured search studies.

    Raises:
        CampaignRefused: If the campaign was started with another version.
    """
    _check_version(campaign, storage)
    return [
        _create_search_study(campaign, storage, search)
        for search in _planned_searches(campaign)
    ]


def _check_version(campaign: Campaign, storage: BaseStorage) -> None:
    """Refuse a worker whose campaign file has another version than the database.

    Args:
        campaign: This worker's configuration.
        storage: Shared Optuna study storage.

    Raises:
        CampaignRefused: If a study of the campaign has another version.
    """
    for study in campaign_studies(campaign, storage):
        stored = study.user_attrs.get("version", campaign.version)
        if stored != campaign.version:
            raise CampaignRefused(
                f"campaign {campaign.name!r} runs version {stored!r}, this computer "
                f"has {campaign.version!r}: update the code here, or use a new name"
            )


def _planned_searches(campaign: Campaign) -> tuple[SearchStudy, ...]:
    """Match each configured method with each round of the search.

    Args:
        campaign: Configuration listing the methods and rounds.

    Returns:
        The searches, method by method; they may not exist in the database yet.
    """
    return tuple(
        SearchStudy(campaign.name, method_name, round_index)
        for method_name in campaign.methods
        for round_index in campaign.rounds
    )


def _create_search_study(
    campaign: Campaign, storage: BaseStorage, search: SearchStudy
) -> str:
    """Create one study, or finish one whose setup was interrupted.

    Args:
        campaign: Configuration with the version and the methods.
        storage: Shared Optuna study storage.
        search: The method and round that the study is for.

    Returns:
        The study's database name.
    """
    study = create_study(
        study_name=search.database_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    if not study.user_attrs.get("ready"):
        _set_up(study, campaign.version, campaign.methods[search.method_name].first_try)
    return study.study_name


def _set_up(
    study: Study,
    version: str,
    first_try: Mapping[str, bool | int | float | str] | None,
) -> None:
    """Store the version and queue the settings of the first try.

    Args:
        study: The Optuna study, new or half set up.
        version: Version of the campaign that creates it, for example "1".
        first_try: The settings by name, or None to let Optuna choose them.
    """
    study.set_user_attr("version", version)
    if first_try is not None:
        study.enqueue_trial(dict(first_try), skip_if_exists=True)
    study.set_user_attr("paused", False)
    study.set_user_attr("ready", True)


def campaign_studies(campaign: Campaign, storage: BaseStorage) -> list[Study]:
    """Find the existing search studies for a campaign.

    Args:
        campaign: Configuration whose name identifies the search studies.
        storage: Shared Optuna study storage.

    Returns:
        Studies sorted by their database name.
    """
    return [
        load_study(study_name=study_name, storage=storage)
        for study_name in sorted(get_all_study_names(storage))
        if (search := SearchStudy.from_database_name(study_name)) is not None
        and search.campaign_name == campaign.name
    ]


def set_paused(campaign: Campaign, storage: BaseStorage, paused: bool) -> list[str]:
    """Change whether the campaign hands out new trials.

    Args:
        campaign: Configuration whose studies are paused or resumed together.
        storage: Shared Optuna study storage.
        paused: True to pause; False to offer new trials again.

    Returns:
        Database names of the affected studies.
    """
    studies = campaign_studies(campaign, storage)
    for study in studies:
        study.set_user_attr("paused", paused)
    return [study.study_name for study in studies]


def study_loads(campaign: Campaign, storage: BaseStorage) -> list[StudyLoad]:
    """Count live trials in the studies that this computer can serve.

    Args:
        campaign: Configuration defining the search studies and their trial cap.
        storage: Shared Optuna study storage with heartbeats enabled.

    Returns:
        The load and pause state of each study, after dead trials are given back.
    """
    caps = {
        search.database_name: campaign.tries_of(search.method_name)
        for search in _planned_searches(campaign)
        if campaign.methods[search.method_name].runs_here
    }
    return [
        _read_load(study, caps[study.study_name])
        for study in campaign_studies(campaign, storage)
        if study.study_name in caps  # not one of a method that left the file
    ]


def _read_load(study: Study, cap: int) -> StudyLoad:
    """Reclaim stale trials, then count the trials that occupy slots.

    Args:
        study: The Optuna study; a trial without a recent heartbeat fails here.
        cap: Target number of finished trials for the study.

    Returns:
        The study's load and pause state.
    """
    # Optuna normally reaps only when asked for a trial, which full studies never are.
    with catch_warnings():
        simplefilter("ignore", ExperimentalWarning)
        fail_stale_trials(study)
    trials = study.get_trials(deepcopy=False, states=LIVE_STATES)
    return StudyLoad(
        study_name=study.study_name,
        live=len(trials),
        running=sum(trial.state == TrialState.RUNNING for trial in trials),
        cap=cap,
        paused=bool(study.user_attrs.get("paused")),
    )


def pause(campaign: Campaign) -> None:
    """Pause new trials while letting current trials finish.

    Args:
        campaign: Configuration imported from the campaign script.

    Raises:
        StorageConfigError: If the address of the database is not allowed.
    """
    with startup_storage(campaign) as storage:
        set_paused(campaign, storage, True)


def resume(campaign: Campaign) -> None:
    """Let workers take new trials after a pause.

    Args:
        campaign: Configuration imported from the campaign script.

    Raises:
        StorageConfigError: If the address of the database is not allowed.
    """
    with startup_storage(campaign) as storage:
        set_paused(campaign, storage, False)
