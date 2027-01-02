"""Writes the systemd services of the campaign on this computer. Run it once; it starts nothing.

A service starts its program again after a crash and, once enabled, after a power cut. Then
``systemctl --user enable --now campaign@question_1`` starts a program; its log is in ``LOGS``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from socket import gethostname

from sqlalchemy.engine import make_url

from experiments.campaign_ways.database import DATABASE
from experiments.campaign_ways.database_server import CONTAINER
from experiments.places import CARD_LOCK
from experiments.places import DATABASE_COMPUTER
from experiments.places import OTHER_COMPUTER
from experiments.places import PROCESSORS
from experiments.places import REPOSITORY

LOGS = REPOSITORY / "logs/campaign_ways"
UNITS = Path.home() / ".config/systemd/user"
SETTINGS = {
    "OMP_NUM_THREADS": "2",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": REPOSITORY,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "WANDB_MODE": "disabled",
    "XDG_CACHE_HOME": REPOSITORY / "logs/cache",
}
ONCE_A_DAY = "[Timer]\nOnCalendar=04:00\nPersistent=true\n\n[Install]\nWantedBy=timers.target\n"
ALWAYS = ("Restart=always", "RestartSec=30")
TEN_TIMES_A_DAY = ("StartLimitIntervalSec=1d", "StartLimitBurst=10")  # a bug ends at some point
FOR_EVER = ("StartLimitIntervalSec=0",)  # for example while the other computer is off


def python(module: str) -> str:
    """Write the command that runs a program of this folder with the Python that runs now.

    Args:
        module: Its name in ``experiments.campaign_ways``; "%i" is the part after the "@".

    Returns:
        The command.
    """
    return f"{sys.executable} -u -m experiments.campaign_ways.{module}"


def service(
    command: str, log: str, lines: tuple[str, ...], starts: tuple[str, ...] = TEN_TIMES_A_DAY
) -> str:
    """Write a service.

    Args:
        command: What it runs.
        log: Name of its log in ``LOGS``, without ".log".
        lines: Further lines of its ``[Service]`` part.
        starts: How often it may start again.

    Returns:
        The content of its file.
    """
    settings = [f"Environment={name}={value}" for name, value in SETTINGS.items()]
    parts = [
        "[Unit]", f"Description=Campaign: {log}", *starts,
        "", "[Service]", f"WorkingDirectory={REPOSITORY}", *settings, f"ExecStart={command}",
        f"StandardOutput=append:{LOGS / log}.log", "StandardError=inherit", *lines,
        "", "[Install]", "WantedBy=default.target",
    ]
    return "\n".join(parts) + "\n"


def program_service() -> str:
    """Write the service for the programs that use the card: prepare, question_1 or finals.

    Returns:
        The content of ``campaign@.service``; the name after the "@" says which program.
    """
    lines = (
        "Restart=on-failure", "RestartSec=5min",
        "RestartPreventExitStatus=3",  # the worker ends so after several failed tries in a row
        "OOMPolicy=continue",  # the worker itself marks a training without memory as failed
        "KillMode=mixed", "TimeoutStopSec=60",
        f"CPUAffinity={PROCESSORS}",
    )
    return service(f"/usr/bin/flock --no-fork {CARD_LOCK} {python('%i')}", "%i", lines)


def tunnel_service() -> str:
    """Write the service that shows the database to the other computer at the same address.

    Returns:
        The content of its file.
    """
    here = f"127.0.0.1:{make_url(DATABASE).port}"
    command = (
        "/usr/bin/ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes "
        f"-o ServerAliveInterval=15 -R {here}:{here} {OTHER_COMPUTER}"
    )
    return service(command, "tunnel", ALWAYS, FOR_EVER)


def units_of(computer: str) -> dict[str, str]:
    """List the files for a computer.

    Args:
        computer: Its name, as ``hostname`` prints it.

    Returns:
        Name of a file -> its content.
    """
    units = {"campaign@.service": program_service()}
    if computer != DATABASE_COMPUTER:
        return units
    stop = f"ExecStop=/usr/bin/docker stop {CONTAINER}"
    return units | {
        "campaign-database.service": service(
            python("database_server"), "database", (*ALWAYS, stop), FOR_EVER
        ),
        "campaign-tunnel.service": tunnel_service(),
        "campaign-copy.service": service(python("nightly_copy"), "copy", ("Type=oneshot",)),
        "campaign-copy.timer": ONCE_A_DAY,
    }


def main() -> None:
    """Write the files of this computer; ``systemctl --user daemon-reload`` makes them known."""
    UNITS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    for name, text in units_of(gethostname()).items():
        (UNITS / name).write_text(text)
        print(UNITS / name)


if __name__ == "__main__":
    main()
