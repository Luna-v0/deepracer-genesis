"""Runs the database of the campaign in a container, for several computers. Only for its service.

User, password and name are those of ``DATABASE``. It listens on its own computer only; another
computer reaches it at the same address through the ssh tunnel of ``services.py``.
"""

from __future__ import annotations

from os import environ
from os import execvp
from subprocess import run

from sqlalchemy.engine import URL
from sqlalchemy.engine import make_url

from experiments.campaign_ways.database import DATABASE

CONTAINER = "campaign-database"  # also the name of the volume that keeps the data
IMAGE = "postgres:16"


def command(address: URL) -> list[str]:
    """Write the command that runs the database in the foreground.

    Args:
        address: ``DATABASE`` in its parts.

    Returns:
        The command. The password comes from the environment, so no list of programs shows it.
    """
    return [
        "docker", "run", "--rm", "--name", CONTAINER,
        "--env", "POSTGRES_PASSWORD",
        "--env", f"POSTGRES_USER={address.username}",
        "--env", f"POSTGRES_DB={address.database}",
        "--publish", f"127.0.0.1:{address.port}:5432",
        "--volume", f"{CONTAINER}:/var/lib/postgresql/data",
        IMAGE,
    ]


def main() -> None:
    """Remove what a power cut left of the container, never its data, and start it."""
    address = make_url(DATABASE)
    run(["docker", "rm", "--force", CONTAINER], capture_output=True, check=False)
    environ["POSTGRES_PASSWORD"] = str(address.password)
    execvp("docker", command(address))


if __name__ == "__main__":
    main()
