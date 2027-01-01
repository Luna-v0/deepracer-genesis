"""Open the database that the workers share, one starting worker at a time."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from logging import getLogger
from pathlib import Path
from threading import Event
from threading import Thread
from threading import current_thread
from threading import main_thread
from time import monotonic
from time import sleep
from typing import Any
from warnings import catch_warnings
from warnings import simplefilter

from optuna.exceptions import ExperimentalWarning
from optuna.exceptions import StorageInternalError
from optuna.storages import RDBStorage
from optuna.storages import RetryHeartbeatStaleTrialCallback
from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.engine import Dialect
from sqlalchemy.engine import make_url
from sqlalchemy.event import listen
from sqlalchemy.exc import ArgumentError
from sqlalchemy.exc import SQLAlchemyError

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.locks import file_lock

logger = getLogger(__name__)

_LOCAL_HOSTS = frozenset({None, "", "localhost", "127.0.0.1", "::1"})
_TLS_MODES = frozenset({"require", "verify-ca", "verify-full"})
_STARTUP_LOCK = 0x445248504F  # one database-wide lock for the Optuna schema and studies
_SQLITE_WAIT_S = 60  # how long a worker waits while another one writes to the file
_SERVER_WAIT_S = 30 * 60  # how long a worker waits for a server that it cannot reach
_RETRY_S = 10  # time between two attempts to reach it


class StorageConfigError(ValueError):
    """The address of the database is not valid or not allowed."""


def checked_address(database: str) -> URL:
    """Refuse a database that the workers could not share safely.

    Args:
        database: `Campaign.database`, a SQLAlchemy address.

    Returns:
        The address in its parts.

    Raises:
        StorageConfigError: If it is no address, a database in memory or of another
            kind, or a remote one without encryption.
    """
    try:
        address = make_url(database)
    except (ArgumentError, ValueError):
        raise StorageConfigError("Campaign.database is not a valid address") from None
    if address.drivername == "sqlite":
        if address.database in (None, "", ":memory:"):
            raise StorageConfigError("SQLite needs a file: sqlite:///runs/hpo.sqlite")
        return address
    if address.drivername != "postgresql+psycopg":
        raise StorageConfigError("use sqlite:/// or postgresql+psycopg://")
    encrypted = address.query.get("sslmode") in _TLS_MODES
    if address.host not in _LOCAL_HOSTS and not encrypted:
        raise StorageConfigError(
            "remote database: add ?sslmode=require (or verify-full) to the address"
        )
    return address


def masked(address: URL) -> str:
    """Write a database address for the log.

    Args:
        address: The address, possibly with a password.

    Returns:
        The address without password and options.
    """
    return address.set(query={}).render_as_string(hide_password=True)


class CampaignStorage(RDBStorage):
    """Keep the heartbeat thread alive through a failed database write.

    Attributes:
        reachable: Whether the last sign of life was stored.
    """

    reachable = True

    def record_heartbeat(self, trial_id: int) -> None:
        """Record that a worker is still running a trial.

        Args:
            trial_id: Optuna's storage-wide ID of the running trial.
        """
        try:
            super().record_heartbeat(trial_id)
        except (StorageInternalError, SQLAlchemyError):
            if self.reachable:  # one line for each interruption
                logger.warning("no connection for a sign of life, trying again")
            self.reachable = False
        else:
            self.reachable = True


def open_storage(campaign: Campaign) -> CampaignStorage:
    """Open Optuna storage with signs of life and one retry per dead try.

    Args:
        campaign: Configuration with the database, the heartbeat and the grace period.

    Returns:
        The storage used by the campaign's studies.

    Raises:
        StorageConfigError: If the address is not allowed.
    """
    address = checked_address(campaign.database)
    # Every call to the database first tests its connection and opens a new one if needed.
    options = {"pool_pre_ping": True, "hide_parameters": True}
    if address.drivername == "sqlite":
        options["connect_args"] = {"timeout": _SQLITE_WAIT_S}
    else:
        options["connect_args"] = {"connect_timeout": _RETRY_S}
    with catch_warnings():
        simplefilter("ignore", ExperimentalWarning)
        storage = CampaignStorage(
            campaign.database,
            engine_kwargs=options,
            heartbeat_interval=campaign.heartbeat_interval_s,
            grace_period=campaign.grace_period_s,
            heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(
                max_retry=1
            ),
        )
    if address.drivername != "sqlite":
        listen(storage.engine, "do_connect", _connect)
    return storage


def _connect(
    dialect: Dialect, record: object, arguments: list[Any], options: dict[str, Any]
) -> object:
    """Open a connection; the worker itself waits here while the server is away.

    The thread with the signs of life does not wait, because it tries again anyway.

    Args:
        dialect: SQLAlchemy's access to the Postgres driver.
        record: SQLAlchemy's own note about the connection, not used here.
        arguments: What the driver needs to connect.
        options: The same, by name.

    Returns:
        The driver's connection.

    Raises:
        OperationalError: The driver's error, if the server stays away too long.
    """
    deadline = monotonic() + _SERVER_WAIT_S
    waiting = False
    while True:
        try:
            connection = dialect.connect(*arguments, **options)
        except dialect.loaded_dbapi.OperationalError:
            if current_thread() is not main_thread() or monotonic() >= deadline:
                raise
            if not waiting:
                logger.warning(
                    "cannot reach the database, trying again every %d s for %d minutes",
                    _RETRY_S,
                    _SERVER_WAIT_S // 60,
                )
            waiting = True
            sleep(_RETRY_S)
        else:
            if waiting:
                logger.info("the database is back")
            return connection


@contextmanager
def startup_storage(campaign: Campaign) -> Iterator[CampaignStorage]:
    """Open the storage while no other worker can create tables or studies.

    Args:
        campaign: Configuration with the database.

    Yields:
        Open storage, also usable after the block.

    Raises:
        StorageConfigError: If the address is not allowed.
    """
    address = checked_address(campaign.database)
    logger.info("database %s", masked(address))
    start_alone = _file_startup if address.drivername == "sqlite" else _server_startup
    with start_alone(address):
        yield open_storage(campaign)


@contextmanager
def _file_startup(address: URL) -> Iterator[None]:
    """Let one worker at a time start on a SQLite file; the others wait.

    Args:
        address: Address of the file; its folder is created if needed.

    Yields:
        Nothing; a second file beside the database is held.
    """
    file = Path(str(address.database))
    file.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(file.with_name(file.name + ".lock"), wait=True):
        yield


@contextmanager
def _server_startup(address: URL) -> Iterator[None]:
    """Let one worker at a time start on a Postgres server; the others wait.

    Args:
        address: Address of the server.

    Yields:
        Nothing; the server holds a lock for this worker.
    """
    engine = create_engine(address, hide_parameters=True)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": _STARTUP_LOCK}
            )
            yield
    finally:
        engine.dispose()


@contextmanager
def signs_of_life(
    storage: CampaignStorage, study_name: str, trial_numbers: Sequence[int]
) -> Iterator[None]:
    """Tell the database regularly that this worker still runs its tries.

    Args:
        storage: Shared Optuna study storage.
        study_name: Database name of the study that the tries belong to.
        trial_numbers: Numbers of the tries in this study.

    Yields:
        Nothing; a second thread writes until the end of the block.
    """
    study_id = storage.get_study_id_from_name(study_name)
    trial_ids = [
        storage.get_trial_id_from_study_id_trial_number(study_id, number)
        for number in trial_numbers
    ]
    done = Event()

    def write() -> None:
        """Write one sign for each try, wait, and start again."""
        while True:
            for trial_id in trial_ids:
                storage.record_heartbeat(trial_id)
            if done.wait(storage.get_heartbeat_interval()):
                return

    thread = Thread(target=write)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
