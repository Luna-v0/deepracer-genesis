"""The `dr-hpo` command: create, work, status, pause, resume."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from deepracer_genesis.campaign.files import capture_code_version
from deepracer_genesis.campaign.files import load_campaign
from deepracer_genesis.campaign.storage import StorageConfigError
from deepracer_genesis.campaign.storage import masked
from deepracer_genesis.campaign.storage import open_storage
from deepracer_genesis.campaign.storage import url_from_environment
from deepracer_genesis.campaign.studies import CampaignRefused
from deepracer_genesis.campaign.studies import GpuUse
from deepracer_genesis.campaign.studies import StudyStatus
from deepracer_genesis.campaign.studies import check_worker
from deepracer_genesis.campaign.studies import create
from deepracer_genesis.campaign.studies import set_paused
from deepracer_genesis.campaign.studies import status
from deepracer_genesis.campaign.worker import StopFlag
from deepracer_genesis.campaign.worker import work
from deepracer_genesis.campaign.worker import worker_name

logger = logging.getLogger("dr-hpo")

#: Exit code of a refusal (dirty tree, other commit, bad URL).
EXIT_REFUSED = 2

_STATES = ("complete", "pruned", "running", "waiting", "fail", "withdrawn")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dr-hpo",
        description="Distributed hyperparameter search. The database URL is read from "
        "HPO_STORAGE_URL and the password from PGPASSWORD.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("create", help="create the search studies (idempotent)")
    make.add_argument(
        "--allow-dirty",
        action="store_true",
        help="accept uncommitted code; recorded, for rehearsals only",
    )
    run = commands.add_parser("work", help="run trials until none are left")
    run.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs/campaigns"),
        help="where cell folders go (default: runs/campaigns)",
    )
    run.add_argument("--worker", default=None, help="worker name (default: host-pid)")
    for name, text in (
        ("status", "progress, failures and hours per GPU"),
        ("pause", "stop handing out trials; running ones finish"),
        ("resume", "hand out trials again"),
    ):
        commands.add_parser(name, help=text)
    for sub in commands.choices.values():
        sub.add_argument("campaign_file", type=Path, help="the campaign's Python file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of `dr-hpo`; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    try:
        campaign = load_campaign(args.campaign_file)
        url = url_from_environment()
        storage = open_storage(
            url,
            heartbeat_interval_s=campaign.heartbeat_interval_s,
            grace_period_s=campaign.grace_period_s,
        )
        logger.info("campaign %s, database %s", campaign.name, masked(url))
        if args.command == "create":
            code = capture_code_version(args.campaign_file)
            for name in create(campaign, storage, code, allow_dirty=args.allow_dirty):
                print(name)
        elif args.command == "work":
            check_worker(campaign, storage, capture_code_version(args.campaign_file))
            name = args.worker or worker_name()
            stop = StopFlag()
            stop.install()
            return work(
                campaign,
                args.campaign_file,
                storage,
                args.runs_root / campaign.name / name,
                stop,
                name,
            )
        elif args.command in ("pause", "resume"):
            for name in set_paused(campaign, storage, args.command == "pause"):
                print(f"{args.command}d {name}")
        else:
            _print_status(*status(campaign, storage))
    except (CampaignRefused, StorageConfigError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    return 0


def _print_status(rows: Sequence[StudyStatus], gpus: Sequence[GpuUse]) -> None:
    header = f"{'study':<40}" + "".join(f"{s:>10}" for s in _STATES)
    print(header + f"{'best':>9}{'cell h':>9}")
    for row in rows:
        name = row.name + (" (paused)" if row.paused else "")
        best = "-" if row.best is None else f"{row.best:.3f}"
        print(
            f"{name:<40}"
            + "".join(f"{row.counts.get(s, 0):>10}" for s in _STATES)
            + f"{best:>9}{row.cell_hours:>9.2f}"
        )
    print()
    print(f"{'gpu':<40}{'cells':>10}{'hours':>10}{'h/cell':>10}")
    for use in gpus:
        print(
            f"{use.gpu:<40}{use.cells:>10}{use.hours:>10.3f}"
            f"{use.hours / max(use.cells, 1):>10.3f}"
        )


if __name__ == "__main__":
    sys.exit(main())
