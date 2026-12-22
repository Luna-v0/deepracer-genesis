"""The worker loop: pick a study, run one trial, repeat until nothing is left."""

from __future__ import annotations

import logging
import os
import signal
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType

from optuna.storages import BaseStorage

from deepracer_genesis.campaign.child import CellFailed
from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.selection import decide
from deepracer_genesis.campaign.studies import load
from deepracer_genesis.campaign.studies import loads
from deepracer_genesis.campaign.trial import TrialRunner
from deepracer_genesis.campaign.trial import Withdrawn

logger = logging.getLogger(__name__)

#: Exit codes of `dr-hpo work`.
EXIT_DONE, EXIT_STOPPED, EXIT_FAILURES = 0, 0, 3


@dataclass
class StopFlag:
    """Set by the first SIGTERM or SIGINT: finish the current trial, then exit.

    A second signal kills the worker at once; its trial is then retried elsewhere.
    """

    stopped: bool = field(default=False)

    def install(self) -> None:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, self._handle)

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        logger.warning("signal %d: finishing the current trial, then stopping", signum)
        self.stopped = True
        signal.signal(signum, signal.SIG_DFL)


def worker_name() -> str:
    """Host and process id: unique among the workers of a campaign."""
    return f"{socket.gethostname()}-{os.getpid()}"


def work(
    campaign: Campaign,
    campaign_file: Path,
    storage: BaseStorage,
    runs_root: Path,
    stop: StopFlag | None = None,
    worker: str | None = None,
) -> int:
    """Run trials until every study is full, the campaign is paused, or a stop.

    Args:
        campaign: The campaign, already checked against the stored code version.
        campaign_file: Its file, which every child loads again.
        storage: The shared database.
        runs_root: This worker's output folder.
        stop: Flag set by a signal; None never stops early.
        worker: Name stored with each trial; defaults to host and pid.

    Returns:
        The exit code: 0 when done or stopped, 3 after too many failures in a row.
    """
    stop = stop or StopFlag()
    runner = TrialRunner(
        campaign, campaign_file.resolve(), runs_root, worker or worker_name()
    )
    failures = 0
    while not stop.stopped:
        decision = decide(loads(campaign, storage))
        if decision.done:
            logger.info("nothing left to do")
            return EXIT_DONE
        if decision.study is None:
            logger.info("all studies are full, waiting for running trials to end")
            time.sleep(campaign.heartbeat_interval_s)
            continue
        study = load(campaign, decision.study, storage)
        study.optimize(
            runner, n_trials=1, catch=(CellFailed, Withdrawn), gc_after_trial=True
        )
        failures = failures + 1 if runner.last_failed else 0
        if failures >= campaign.max_failures_in_a_row:
            logger.error("stopped: %d failed trials in a row, probably a bug", failures)
            return EXIT_FAILURES
    logger.info("stopped by signal after the current trial")
    return EXIT_STOPPED
