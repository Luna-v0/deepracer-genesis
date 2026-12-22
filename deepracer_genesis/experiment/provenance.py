"""Which code, machine and command produced a run.

Call `capture_provenance()` once, when the run starts: the tree may change while it trains.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any, NamedTuple

from torch import cuda

GENESIS = "deepracer-genesis"
PACKAGE_DIR = Path(__file__).resolve().parents[1]

# Runs write into these folders of their own repo. Counting that output as an
# uncommitted change would mark every run after the first one as dirty.
OUTPUT_DIRS = ("runs", "logs")


class Checkout(NamedTuple):
    """A git working tree and the commit it is on."""

    root: Path
    name: str
    sha: str


def capture_provenance(driver: str | Path | None = None) -> dict:
    """Describe the code, machine and command of this process, for a run record.

    Never raises: a value that cannot be found is None, with a `reason` beside it.

    Args:
        driver: File or folder of the code that launched the run. Defaults to the
            running script, or to the working directory in a notebook.

    Returns:
        A JSON-ready dict; docs/reference/run-record.md describes every key.
    """
    checkout, checkout_reason = _attempt(_driver_checkout, driver)
    gpu, gpu_reason = _attempt(_gpu_name)
    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": _command(checkout),
        "host": platform.node(),
        "gpu": {"name": gpu, "reason": gpu_reason},
        "versions": {
            "python": platform.python_version(),
            "torch": _version("torch"),
            "genesis-world": _version("genesis-world"),
            GENESIS: _version(GENESIS),
        },
        "code": _code_block(checkout, checkout_reason),
    }


def capture_code(driver: str | Path | None = None) -> dict:
    """The `code` block of `capture_provenance()`, without asking for the GPU.

    Args:
        driver: As in `capture_provenance()`.

    Returns:
        `{"deepracer_genesis": {...}, "driver": {...}}` with name, sha, dirty, reason.
    """
    return _code_block(*_attempt(_driver_checkout, driver))


def _code_block(checkout: Checkout | None, reason: str | None) -> dict:
    return {
        "deepracer_genesis": _genesis_code(),
        "driver": _checkout_code(checkout, reason),
    }


# --- which code -------------------------------------------------------------


def _genesis_code() -> dict:
    """The commit of the imported deepracer_genesis: its checkout, else its install."""
    checkout, git_reason = _attempt(_checkout, PACKAGE_DIR)
    if checkout and checkout.root == PACKAGE_DIR.parent:
        return _checkout_code(checkout, None)
    if checkout:
        # A copy in some other repo's .venv or runs/ folder. That repo's commit
        # says nothing about this code, so it must not be recorded as its SHA.
        git_reason = f"the package is a copy inside the {checkout.name} repo"
    sha, install_reason = _attempt(_installed_commit)
    if sha:
        # Built from that commit by the installer, so there is no tree to dirty.
        return _code(GENESIS, sha, False, None)
    return _code(GENESIS, None, None, f"{git_reason}; {install_reason}")


def _driver_checkout(driver: str | Path | None) -> Checkout:
    """The checkout holding the driver; raises when no commit can cover it."""
    if driver is None:
        # A notebook or REPL has no __file__; Jupyter starts in the notebook's folder.
        driver = getattr(sys.modules["__main__"], "__file__", None) or os.getcwd()
    path = Path(driver).resolve()
    checkout = _checkout(path)
    if _is_ignored(checkout.root, path):
        raise LookupError(f"{path.name} is git-ignored in {checkout.name}")
    return checkout


def _checkout_code(checkout: Checkout | None, reason: str | None) -> dict:
    if checkout is None:
        return _code(None, None, None, reason)
    dirty, reason = _attempt(_is_dirty, checkout.root)
    return _code(checkout.name, checkout.sha, dirty, reason)


def _code(
    name: str | None, sha: str | None, dirty: bool | None, reason: str | None
) -> dict:
    return {"name": name, "sha": sha, "dirty": dirty, "reason": reason}


def _installed_commit() -> str:
    """The commit pip or uv recorded when it installed deepracer-genesis from git."""
    installed = distribution(GENESIS)
    if Path(installed.locate_file(PACKAGE_DIR.name)).resolve() != PACKAGE_DIR:
        raise LookupError("the installed package is not the imported one")
    # PEP 610: a git install writes {"url": ..., "vcs_info": {"commit_id": ...}}.
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    if "vcs_info" not in origin:
        raise LookupError("it was not installed from a git commit")
    return origin["vcs_info"]["commit_id"]


# --- git --------------------------------------------------------------------


def _checkout(path: Path) -> Checkout:
    folder = path if path.is_dir() else path.parent
    root, git_dir, sha = _git(
        folder,
        "rev-parse",
        "--path-format=absolute",
        "--show-toplevel",
        "--git-common-dir",
        "HEAD",
    ).splitlines()
    # Named after the main clone, so a worktree reports its repo and not itself.
    return Checkout(root=Path(root), name=Path(git_dir).parent.name, sha=sha)


def _is_dirty(root: Path) -> bool:
    """Whether anything outside the output folders is modified or untracked."""
    skipped = [f":(exclude){folder}" for folder in OUTPUT_DIRS]
    return bool(_git(root, "status", "--porcelain", "--", ".", *skipped))


def _is_ignored(root: Path, path: Path) -> bool:
    command = ["git", "-C", str(root), "check-ignore", "--quiet", str(path)]
    result = subprocess.run(command, capture_output=True, timeout=30, check=False)
    return result.returncode == 0


def _git(folder: Path, *args: str) -> str:
    # --no-optional-locks: never make a git command the user is running wait.
    command = ["git", "--no-optional-locks", "-C", str(folder), *args]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=30, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip().partition("\n")[0])
    return result.stdout


# --- machine and command ----------------------------------------------------


def _gpu_name() -> str:
    if not cuda.is_available():
        raise LookupError("no CUDA device visible")
    return cuda.get_device_name()


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _command(checkout: Checkout | None) -> str:
    """The full command line, with paths relative to the driver's repo or to ~."""
    command = shlex.join(sys.orig_argv)
    if checkout:
        command = command.replace(f"{checkout.root}/", "")
    return _public(command)


def _public(text: str) -> str:
    """Hide the home folder and URL passwords: records go to a public repo."""
    text = re.sub(r"://[^/@\s]+@", "://***@", text)
    home = os.path.expanduser("~")
    return text if home == "/" else re.sub(rf"{re.escape(home)}\b", "~", text)


def _attempt(probe: Callable[..., Any], *args: Any) -> tuple[Any, str | None]:
    """Run one probe; returns (value, None), or (None, reason) when it fails."""
    try:
        return probe(*args), None
    except Exception as error:  # noqa: BLE001 - bookkeeping must never kill a run
        return None, _public(f"{type(error).__name__}: {error}")
