"""Copies the database and the results of both computers to another disk, every night.

Of every training the small text files; of the finals also the networks. To get the database back:
``docker exec -i campaign-database pg_restore --clean --if-exists -U campaign -d campaign < X.dump``
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from subprocess import run

from sqlalchemy.engine import make_url

from experiments.campaign_ways.database import DATABASE
from experiments.campaign_ways.database_server import CONTAINER
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.places import BACKUPS
from experiments.places import OTHER_COMPUTER
from experiments.places import OTHER_RESULTS

WHAT = ("end/***", "*/", "*.json", "*.txt", "*.log")


def dump_database(file: Path) -> None:
    """Write the whole database into a file, while the workers go on.

    Args:
        file: The new file; an old one is replaced only by a complete new one.
    """
    address = make_url(DATABASE)
    unfinished = file.with_suffix(".new")
    with unfinished.open("wb") as out:
        run(
            ["docker", "exec", CONTAINER, "pg_dump", "--format=custom",
             "-U", str(address.username), str(address.database)],
            stdout=out, check=True,
        )
    unfinished.replace(file)


def copy_results(source: str, target: Path) -> None:
    """Copy new and changed results; nothing is deleted in the copy.

    Args:
        source: Folder of the results, here or on the other computer; it ends with "/".
        target: Folder of the copy.
    """
    target.mkdir(parents=True, exist_ok=True)
    chosen = [f"--include={name}" for name in WHAT]
    run(
        ["rsync", "-a", "--prune-empty-dirs", *chosen, "--exclude=*", source, str(target)],
        check=True,
    )


def main() -> None:
    """Copy everything; the last seven dumps stay.

    Raises:
        FileNotFoundError: If the other disk is not there.
    """
    target = BACKUPS / CAMPAIGN.name
    target.mkdir(exist_ok=True)
    dump_database(target / f"{date.today():%A}.dump")
    copy_results(f"{CAMPAIGN.runs_root}/", target / "here")
    copy_results(f"{OTHER_COMPUTER}:{OTHER_RESULTS}", target / OTHER_COMPUTER)  # may be off


if __name__ == "__main__":
    main()
