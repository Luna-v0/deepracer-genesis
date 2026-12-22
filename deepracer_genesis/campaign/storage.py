"""Open the shared Optuna database: Postgres only, TLS for any remote host."""

from __future__ import annotations

import logging
import os
import warnings

from optuna.exceptions import ExperimentalWarning
from optuna.exceptions import StorageInternalError
from optuna.storages import RDBStorage
from optuna.storages import RetryHeartbeatStaleTrialCallback
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

URL_VARIABLE = "HPO_STORAGE_URL"
_LOCAL_HOSTS = frozenset({None, "", "localhost", "127.0.0.1", "::1"})
_TLS_MODES = frozenset({"require", "verify-ca", "verify-full"})


class StorageConfigError(ValueError):
    """The database URL is missing or not allowed."""


def check_url(url: str, *, allow_sqlite: bool = False) -> str:
    """Return `url` if a campaign may use it.

    Args:
        url: SQLAlchemy URL, e.g. `postgresql+psycopg://hpo@host/hpo?sslmode=require`.
        allow_sqlite: Accept SQLite; for unit tests only, it cannot be shared.

    Raises:
        StorageConfigError: Not Postgres with psycopg, or a remote host without TLS
            (sslmode in the URL or in PGSSLMODE).
    """
    parsed = make_url(url)
    if parsed.drivername.startswith("sqlite") and allow_sqlite:
        return url
    if parsed.drivername != "postgresql+psycopg":
        raise StorageConfigError(
            f"{parsed.drivername!r}: use postgresql+psycopg:// (SQLite is not shared)"
        )
    sslmode = parsed.query.get("sslmode") or os.environ.get("PGSSLMODE")
    if parsed.host not in _LOCAL_HOSTS and sslmode not in _TLS_MODES:
        raise StorageConfigError(
            f"host {parsed.host} is remote: add ?sslmode=require (or verify-full)"
        )
    return url


def url_from_environment() -> str:
    """The URL in HPO_STORAGE_URL; the password belongs in PGPASSWORD, not in a file.

    Raises:
        StorageConfigError: If the variable is not set.
    """
    url = os.environ.get(URL_VARIABLE)
    if not url:
        raise StorageConfigError(f"set {URL_VARIABLE} (and PGPASSWORD)")
    return url


def masked(url: str) -> str:
    """The URL with any password replaced, safe for logs."""
    return make_url(url).render_as_string(hide_password=True)


class CampaignStorage(RDBStorage):
    """RDBStorage whose heartbeat survives a failed beat.

    Optuna 4.9 ends the heartbeat thread at its first failure: one hiccup kills a trial.
    """

    def record_heartbeat(self, trial_id: int) -> None:
        try:
            super().record_heartbeat(trial_id)
        except (StorageInternalError, SQLAlchemyError) as error:
            logger.warning(
                "heartbeat of trial %d failed, will retry: %s", trial_id, error
            )


def open_storage(
    url: str,
    *,
    heartbeat_interval_s: int,
    grace_period_s: int,
    allow_sqlite: bool = False,
) -> RDBStorage:
    """Open the database with heartbeats and one retry of a dead trial.

    Args:
        url: Database URL, checked by `check_url`.
        heartbeat_interval_s: Seconds between heartbeats.
        grace_period_s: Silence after which a running trial is failed and queued again.
        allow_sqlite: Accept SQLite (unit tests only).

    Returns:
        The storage every study of the campaign is opened with.
    """
    url = check_url(url, allow_sqlite=allow_sqlite)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)  # heartbeats: since 2.9
        return CampaignStorage(
            url,
            engine_kwargs={"pool_pre_ping": True},
            heartbeat_interval=heartbeat_interval_s,
            grace_period=grace_period_s,
            heartbeat_stale_trial_callback=RetryHeartbeatStaleTrialCallback(
                max_retry=1
            ),
        )
