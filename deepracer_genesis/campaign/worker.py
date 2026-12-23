"""Start a worker from a campaign script and serve trials until it should stop."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from logging import INFO
from logging import basicConfig
from logging import getLogger
from os import getpid
from pathlib import Path
from signal import SIG_DFL
from signal import SIGINT
from signal import SIGTERM
from signal import getsignal
from signal import signal
from socket import gethostname
from threading import Event
from types import FrameType

from optuna.exceptions import StorageInternalError
from optuna.storages import BaseStorage
from sqlalchemy.exc import SQLAlchemyError

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.files import capture_code_version
from deepracer_genesis.campaign.selection import decide
from deepracer_genesis.campaign.storage import StorageConfigError
from deepracer_genesis.campaign.storage import startup_storage
from deepracer_genesis.campaign.studies import CampaignRefused
from deepracer_genesis.campaign.studies import check_worker
from deepracer_genesis.campaign.studies import create_studies
from deepracer_genesis.campaign.studies import open_study
from deepracer_genesis.campaign.studies import study_loads
from deepracer_genesis.campaign.trial import TrialRunner
from deepracer_genesis.campaign.trial import Withdrawn

logger = getLogger(__name__)


def run_worker(campaign: Campaign, *, config_file: Path) -> None:
    """Create missing studies, check the code version, and serve trials.

    Args:
        campaign: Configuration defined as CAMPAIGN in the running script.
        config_file: Path(__file__) from that script, used to verify the code version.

    Raises:
        SystemExit: With code 2 for a refusal, 3 for repeated cell failures, or
            1 for a database error.
    """
    basicConfig(level=INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        with _stop_on_signal() as stop:
            storage = _initialize(campaign, config_file)
            exit_code = work(campaign, storage, stop)
    except (CampaignRefused, StorageConfigError) as error:
        logger.error("refused: %s", error)
        raise SystemExit(2) from None
    except (StorageInternalError, SQLAlchemyError) as error:
        logger.error("database error: %s", error)
        raise SystemExit(1) from None
    if exit_code:
        raise SystemExit(exit_code)


def _initialize(campaign: Campaign, config_file: Path) -> BaseStorage:
    """Register studies and check the worker's code under the startup lock."""
    code = capture_code_version(config_file)
    with startup_storage(campaign) as storage:
        create_studies(campaign, storage, code)
        check_worker(campaign, storage, code)
    return storage


@contextmanager
def _stop_on_signal() -> Iterator[Event]:
    """Request a stop on the first signal and restore the caller's handlers on exit."""
    stop = Event()

    def handle(signum: int, frame: FrameType | None) -> None:
        signal(signum, SIG_DFL)
        stop.set()
        logger.warning("signal %d: finishing the current trial, then stopping", signum)

    previous = {signum: getsignal(signum) for signum in (SIGTERM, SIGINT)}
    try:
        for signum in previous:
            signal(signum, handle)
        yield stop
    finally:
        for signum, handler in previous.items():
            if handler is not None:
                signal(signum, handler)


def worker_name() -> str:
    """Identify this worker by hostname and PID, for example "lab1-1240"."""
    return f"{gethostname()}-{getpid()}"


def work(campaign: Campaign, storage: BaseStorage, stop: Event | None = None) -> int:
    """Serve trials from the initialized studies until done or stopped.

    Args:
        campaign: Configuration already checked against the studies' code version.
        storage: Shared Optuna study storage.
        stop: Event set on a shutdown signal, or None to run without signal handlers.

    Returns:
        Zero when done or stopped, or 3 after consecutive cell failures.
    """
    stop = stop or Event()
    worker = worker_name()
    runner = TrialRunner(campaign, campaign.runs_root / campaign.name / worker, worker)
    failures = 0
    while not stop.is_set():
        study_name = _next_study(campaign, storage, stop)
        if study_name is None:
            return 0
        study = open_study(campaign, study_name, storage)
        study.optimize(
            runner, n_trials=1, catch=(CellFailed, Withdrawn), gc_after_trial=True
        )
        failures = failures + 1 if runner.last_failed else 0
        if failures >= campaign.max_failures_in_a_row:
            logger.error("stopped: %d failed trials in a row, probably a bug", failures)
            return 3
    return 0


def _next_study(campaign: Campaign, storage: BaseStorage, stop: Event) -> str | None:
    """Wait for a study with room or for the worker to stop."""
    while not stop.is_set():
        decision = decide(study_loads(campaign, storage))
        if decision.done:
            logger.info("nothing left to do")
            break
        if decision.study_name is not None and not stop.is_set():
            return decision.study_name
        logger.info("all studies are full, waiting for running trials to end")
        stop.wait(campaign.heartbeat_interval_s)
    return None
