"""Measures the graphics card memory of a program and everything it starts, from the driver.

PyTorch alone would miss the share of the simulator.
"""

from __future__ import annotations

from os import getpid
from pathlib import Path
from subprocess import run
from threading import Event
from threading import Thread
from typing import Self

SECONDS_BETWEEN_LOOKS = 0.5
MEMORY_PER_PROCESS = (
    "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"
)
WHOLE_CARD = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")


class HighestMemory:
    """Looks at the memory again and again while a ``with`` block runs.

    Attributes:
        ours_mib: Highest memory of this program and its children together.
        card_mib: Highest memory of all programs on the card.
    """

    def __init__(self) -> None:
        """Start with nothing measured."""
        self.ours_mib = 0
        self.card_mib = 0
        self._done = Event()
        self._watcher = Thread(target=self._watch, daemon=True)

    def __enter__(self) -> Self:
        """Begin to look.

        Returns:
            This object; its numbers are final after the block.
        """
        self._watcher.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop looking.

        Args:
            *_: The error of the block, if there was one; it is not touched.
        """
        self._done.set()
        self._watcher.join()

    def _watch(self) -> None:
        """Look until the block ends."""
        while not self._done.wait(SECONDS_BETWEEN_LOOKS):
            rows = [line.split(",") for line in _lines(MEMORY_PER_PROCESS)]
            ours = sum(int(mib) for pid, mib in rows if mib.strip().isdigit() and is_ours(int(pid)))
            self.ours_mib = max(self.ours_mib, ours)
            self.card_mib = max(self.card_mib, *map(int, _lines(WHOLE_CARD)))


def _lines(command: tuple[str, ...]) -> list[str]:
    """Ask the driver.

    Args:
        command: Program and arguments.

    Returns:
        The lines of its answer.
    """
    return run(command, capture_output=True, text=True, check=True).stdout.splitlines()


def is_ours(pid: int) -> bool:
    """Tell whether a program was started by this one, directly or not.

    Args:
        pid: Its number.

    Returns:
        True also for this program itself.
    """
    while pid > 1:
        if pid == getpid():
            return True
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except FileNotFoundError:  # it has just ended
            return False
        pid = int(status.split("PPid:")[1].split()[0])
    return False
