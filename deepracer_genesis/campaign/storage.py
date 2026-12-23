"""Open the shared Optuna database and serialize startup on Postgres."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from logging import getLogger
from os import environ
from warnings import catch_warnings
from warnings import simplefilter

from optuna.exceptions import ExperimentalWarning
from optuna.exceptions import StorageInternalError
from optuna.storages import RDBStorage
from optuna.storages import RetryHeartbeatStaleTrialCallback
from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.exc import SQLAlchemyError

from deepracer_genesis.campaign.definition import Campaign

logger = getLogger(__name__)

URL_VARIABLE = "HPO_STORAGE_URL"
_LOCAL_HOSTS = frozenset({None, "", "localhost", "127.0.0.1", "::1"})
_TLS_MODES = frozenset({"require", "verify-ca", "verify-full"})
_STARTUP_LOCK = 0x445248504F  # one database-wide lock for the Optuna schema and studies


class StorageConfigError(ValueError):
    """The database URL is missing or not allowed."""


def check_url(url: str, *, allow_sqlite: bool = False) -> str:
    """Validate the database driver and its remote TLS setting.

    Args:
        url: SQLAlchemy URL, e.g. postgresql+psycopg://hpo@host/hpo?sslmode=require.
        allow_sqlite: Accept SQLite for isolated unit tests.

    Returns:
        The validated URL.

    Raises:
        StorageConfigError: If the URL, driver, or remote TLS setting is invalid.
    """
    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError):
        raise StorageConfigError(
            f"{URL_VARIABLE} is not a valid database URL"
        ) from None
    if parsed.drivername.startswith("sqlite") and allow_sqlite:
        return url
    if parsed.drivername != "postgresql+psycopg":
        raise StorageConfigError("use postgresql+psycopg:// (SQLite is not shared)")
    sslmode = parsed.query.get("sslmode") or environ.get("PGSSLMODE")
    if parsed.host not in _LOCAL_HOSTS and sslmode not in _TLS_MODES:
        raise StorageConfigError(
            "remote database: add ?sslmode=require (or verify-full)"
        )
    return url


def url_from_environment() -> str:
    """Read the URL in HPO_STORAGE_URL.

    Raises:
        StorageConfigError: If the variable is not set.
    """
    url = environ.get(URL_VARIABLE)
    if not url:
        raise StorageConfigError(f"set {URL_VARIABLE} (and PGPASSWORD)")
    return url


def masked(url: str) -> str:
    """Render a database URL for logging.

    Args:
        url: SQLAlchemy URL, possibly with a password in its authority.

    Returns:
        The URL with the password masked and query parameters omitted.
    """
    return make_url(url).set(query={}).render_as_string(hide_password=True)


class CampaignStorage(RDBStorage):
    """Keep the heartbeat thread alive through a failed database write."""

    def record_heartbeat(self, trial_id: int) -> None:
        """Record that a worker is still running a trial.

        Args:
            trial_id: Optuna's storage-wide ID of the running trial.
        """
        try:
            super().record_heartbeat(trial_id)
        except (StorageInternalError, SQLAlchemyError):
            logger.warning("heartbeat of trial %d failed, will retry", trial_id)


def open_storage(
    url: str, campaign: Campaign, *, allow_sqlite: bool = False
) -> RDBStorage:
    """Open Optuna storage with heartbeats and one retry per dead trial.

    Args:
        url: SQLAlchemy database URL, checked by check_url.
        campaign: Configuration supplying heartbeat and grace period settings.
        allow_sqlite: Accept SQLite for isolated unit tests.

    Returns:
        The storage used by the campaign's studies.

    Raises:
        StorageConfigError: If the URL, driver, or remote TLS setting is invalid.
    """
    url = check_url(url, allow_sqlite=allow_sqlite)
    with catch_warnings():
        simplefilter("ignore", ExperimentalWarning)
        return CampaignStorage(
            url,
            engine_kwargs={"pool_pre_ping": True, "hide_parameters": True},
            heartbeat_interval=campaign.heartbeat_interval_s,
            grace_period=campaign.grace_period_s,
            heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(
                max_retry=1
            ),
        )


@contextmanager
def startup_storage(campaign: Campaign) -> Iterator[RDBStorage]:
    """Serialize schema and study initialization across starting workers.

    Args:
        campaign: Configuration supplying heartbeat and grace period settings.

    Yields:
        Open storage while holding the database's startup lock.

    Raises:
        StorageConfigError: If the environment does not specify an allowed database.
    """
    url = check_url(url_from_environment())
    logger.info("database %s", masked(url))
    engine = create_engine(url, hide_parameters=True)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": _STARTUP_LOCK}
            )
            yield open_storage(url, campaign)
    finally:
        engine.dispose()
