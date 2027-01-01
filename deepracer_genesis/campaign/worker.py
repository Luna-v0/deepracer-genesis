"""Start a worker from a campaign script and serve trials until it should stop."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from logging import INFO
from logging import basicConfig
from logging import getLogger
from os import getpid
from signal import SIG_DFL
from signal import SIGINT
from signal import SIGTERM
from signal import getsignal
from signal import signal
from socket import gethostname
from threading import Event
from types import FrameType

from optuna.exceptions import StorageInternalError
from sqlalchemy.exc import SQLAlchemyError

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Method
from deepracer_genesis.campaign.locks import CardRefused
from deepracer_genesis.campaign.locks import card_for_one_worker
from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.selection import Decision
from deepracer_genesis.campaign.selection import decide
from deepracer_genesis.campaign.storage import CampaignStorage
from deepracer_genesis.campaign.storage import StorageConfigError
from deepracer_genesis.campaign.storage import startup_storage
from deepracer_genesis.campaign.studies import CampaignRefused
from deepracer_genesis.campaign.studies import create_studies
from deepracer_genesis.campaign.studies import open_study
from deepracer_genesis.campaign.studies import study_loads
from deepracer_genesis.campaign.trial import TrialRunner

logger = getLogger(__name__)


def run_worker(campaign: Campaign) -> None:
    """Take tries from the database and train them, until none is left.

    Args:
        campaign: Configuration defined as CAMPAIGN in the running script.

    Raises:
        SystemExit: With code 2 for a refusal, 3 for repeated cell failures, or
            1 for a database error.
    """
    basicConfig(level=INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    with (
        _errors_end_the_worker(),
        card_for_one_worker(campaign),
        _stop_on_signal() as stop,
    ):
        storage = _initialize(campaign)
        exit_code = work(campaign, storage, stop)
    if exit_code:
        raise SystemExit(exit_code)


@contextmanager
def _errors_end_the_worker() -> Iterator[None]:
    """Log an expected error in one line and end with its exit code.

    Raises:
        SystemExit: With code 2 for a refusal or 1 for a database error.
    """
    try:
        yield
    except (CampaignRefused, CardRefused, StorageConfigError) as error:
        logger.error("refused: %s", error)
        raise SystemExit(2) from None
    except (StorageInternalError, SQLAlchemyError) as error:
        logger.error("database error: %s", error)
        raise SystemExit(1) from None


def _initialize(campaign: Campaign) -> CampaignStorage:
    """Create the missing studies while no other worker can.

    Args:
        campaign: Configuration defined as CAMPAIGN in the running script.

    Returns:
        The open storage, also usable after the lock is released.

    Raises:
        CampaignRefused: If the campaign was started with another version.
        StorageConfigError: If the address of the database is not allowed.
    """
    with startup_storage(campaign) as storage:
        create_studies(campaign, storage)
    return storage


@contextmanager
def _stop_on_signal() -> Iterator[Event]:
    """Request a stop on the first signal and restore the caller's handlers on exit.

    Yields:
        An event that is set once SIGTERM or SIGINT arrives.
    """
    stop = Event()

    def handle(signum: int, frame: FrameType | None) -> None:
        """Remember the first signal; a second one of the same kind ends the process.

        Args:
            signum: Number of the signal.
            frame: Where the program was interrupted; Python passes it, not used here.
        """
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
    """Identify this worker by hostname and process number.

    Returns:
        The name, for example "lab1-1240".
    """
    return f"{gethostname()}-{getpid()}"


def work(
    campaign: Campaign, storage: CampaignStorage, stop: Event | None = None
) -> int:
    """Serve tries from the initialized studies until done or stopped.

    Args:
        campaign: Configuration already checked against the studies' version.
        storage: Shared Optuna study storage.
        stop: Event set on a shutdown signal, or None to run without signal handlers.

    Returns:
        Zero when done or stopped, or 3 after several failed tries in a row.
    """
    stop = stop or Event()
    worker = worker_name()
    folder = campaign.runs_root / campaign.name / worker
    runner = TrialRunner(campaign, storage, folder, worker)
    here = [name for name, method in campaign.methods.items() if method.runs_here]
    logger.info("%s runs the methods: %s", worker, ", ".join(here) or "none")
    failures = 0
    while (choice := _next_study(campaign, storage, stop)).study_name is not None:
        study = open_study(campaign, choice.study_name, storage)
        together = _method(campaign, choice.study_name).together
        for one in runner.run(study, min(together, choice.room)):
            failures = failures + 1 if one.failed else 0
        if failures >= campaign.max_failures_in_a_row:
            logger.error("stopped: %d failed tries in a row, probably a bug", failures)
            return 3
    return 0


def _method(campaign: Campaign, study_name: str) -> Method:
    """Find the method that a study searches.

    Args:
        campaign: Configuration with the methods.
        study_name: Database name of one of its studies.

    Returns:
        The method.
    """
    search = SearchStudy.from_database_name(study_name)
    assert search is not None
    return campaign.methods[search.method_name]


def _next_study(campaign: Campaign, storage: CampaignStorage, stop: Event) -> Decision:
    """Wait for a study with room or for the worker to stop.

    Args:
        campaign: Configuration defining the studies and their trial cap.
        storage: Shared Optuna study storage.
        stop: Set when the worker should end; it also interrupts the waiting.

    Returns:
        The study to serve and its room; no study when nothing is left to run or a stop
        was requested.
    """
    waiting = False
    while not stop.is_set():
        decision = decide(study_loads(campaign, storage))
        if decision.done:
            logger.info("nothing left to do")
            return decision
        if decision.study_name is not None and not stop.is_set():
            return decision
        if not waiting:
            logger.info("waiting for the last tries, in case a worker dies")
        waiting = True
        stop.wait(campaign.heartbeat_interval_s)
    return Decision(done=True)
