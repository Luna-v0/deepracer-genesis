"""Manage a campaign's search studies and reclaim stale Optuna trials."""

from __future__ import annotations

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
from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.campaign.version import refusals

LIVE_STATES = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING)
WITHDRAWN = "withdrawn"


class CampaignRefused(RuntimeError):
    """The worker's code does not meet the campaign's version requirements."""


def open_study(campaign: Campaign, study_name: str, storage: BaseStorage) -> Study:
    """Open an existing study with the campaign's sampler and pruner.

    Args:
        campaign: Configuration with the pruner's startup trial count.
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
        pruner=MedianPruner(n_startup_trials=campaign.pruner_startup_trials),
    )


def create_studies(
    campaign: Campaign, storage: BaseStorage, code: CodeVersion
) -> list[str]:
    """Create missing search studies and register their code and baselines.

    Args:
        campaign: Configuration defining methods, rounds and the dirty-tree policy.
        storage: Optuna storage, with startup serialized by the caller.
        code: The starting worker's commits, tree status, and config file hash.

    Returns:
        Database names of the configured search studies.

    Raises:
        CampaignRefused: If the code is dirty or differs from an existing study's.
    """
    problems = refusals(code, allow_dirty=campaign.allow_dirty)
    if problems:
        raise CampaignRefused("; ".join(problems))
    for study in campaign_studies(campaign, storage):
        if problems := _study_refusals(study, code, unfinished_ok=True):
            raise CampaignRefused(
                f"{study.study_name} exists with other code: {problems}"
            )
    return [
        _create_search_study(campaign, storage, code, search)
        for search in _planned_searches(campaign)
    ]


def _planned_searches(campaign: Campaign) -> tuple[SearchStudy, ...]:
    """Match each configured method with each round of the search."""
    return tuple(
        SearchStudy(campaign.name, method_name, round_index)
        for method_name in campaign.methods
        for round_index in campaign.rounds
    )


def _create_search_study(
    campaign: Campaign, storage: BaseStorage, code: CodeVersion, search: SearchStudy
) -> str:
    """Pin the code and finish study setup, including after interrupted startup."""
    study = create_study(
        study_name=search.database_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    attrs = study.user_attrs
    if "code" not in attrs:
        study.set_user_attr("initializing", True)
        study.set_user_attr("allow_dirty", campaign.allow_dirty)
        study.set_user_attr("code", code.to_dict())
    elif not attrs.get("initializing"):
        return study.study_name
    baseline = campaign.methods[search.method_name].baseline
    if baseline is not None:
        study.enqueue_trial(dict(baseline), skip_if_exists=True)
    study.set_user_attr("paused", False)
    study.set_user_attr("initializing", False)
    return study.study_name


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


def check_worker(campaign: Campaign, storage: BaseStorage, code: CodeVersion) -> None:
    """Check every search study before a worker begins taking trials.

    Args:
        campaign: Configuration whose studies the worker will serve.
        storage: Shared Optuna study storage.
        code: The worker's commits, tree status, and config file hash.

    Raises:
        CampaignRefused: If any configured study is missing or the code cannot join.
    """
    studies = campaign_studies(campaign, storage)
    expected_names = {search.database_name for search in _planned_searches(campaign)}
    missing = expected_names.difference(study.study_name for study in studies)
    problems = [f"missing study: {study_name}" for study_name in sorted(missing)]
    problems.extend(
        f"{study.study_name}: {reason}"
        for study in studies
        for reason in _study_refusals(study, code)
    )
    if problems:
        raise CampaignRefused("\n".join(problems))


def _study_refusals(
    study: Study, code: CodeVersion, *, unfinished_ok: bool = False
) -> list[str]:
    """Compare pinned code and, for a running worker, require finished setup."""
    attrs = study.user_attrs
    problems = []
    if not unfinished_ok and (attrs.get("initializing") or "code" not in attrs):
        problems.append("study initialization is incomplete")
    if "code" not in attrs:
        return problems
    problems.extend(
        refusals(
            code,
            CodeVersion.from_dict(attrs["code"]),
            allow_dirty=bool(attrs.get("allow_dirty")),
        )
    )
    return problems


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
    """Count live trials after reclaiming stale trials in every study.

    Args:
        campaign: Configuration defining the search studies and their trial cap.
        storage: Shared Optuna study storage with heartbeats enabled.

    Returns:
        The load and pause state of each search study.
    """
    return [
        _read_load(study, campaign.trials_per_study)
        for study in campaign_studies(campaign, storage)
    ]


def _read_load(study: Study, cap: int) -> StudyLoad:
    """Reclaim stale trials before counting the trials occupying slots."""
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
        StorageConfigError: If the environment does not specify an allowed database.
    """
    with startup_storage(campaign) as storage:
        set_paused(campaign, storage, True)


def resume(campaign: Campaign) -> None:
    """Let workers take new trials after a pause.

    Args:
        campaign: Configuration imported from the campaign script.

    Raises:
        StorageConfigError: If the environment does not specify an allowed database.
    """
    with startup_storage(campaign) as storage:
        set_paused(campaign, storage, False)
