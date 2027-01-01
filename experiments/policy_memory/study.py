"""The order of the study: a small check for every arm, then the trainings and their drives."""

from __future__ import annotations

from functools import partial
from json import dumps
from json import loads
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.named_sets.training import in_new_process
from experiments.policy_memory.drives import MAIN_TESTS
from experiments.policy_memory.drives import drive
from experiments.policy_memory.inputs import TEST
from experiments.policy_memory.settings import CHECK_SEEDS
from experiments.policy_memory.settings import GROUP
from experiments.policy_memory.settings import LONGEST_FIRST_GROUP_MIN
from experiments.policy_memory.settings import OUT
from experiments.policy_memory.settings import SEEDS
from experiments.policy_memory.settings import WANTED_CHANGES
from experiments.policy_memory.training import ARMS
from experiments.policy_memory.training import STATE
from experiments.policy_memory.training import runs_of
from experiments.policy_memory.training import train
from experiments.reward_test.training import trained

CHECK, MAIN, LAPS = OUT / "check", OUT / "main", OUT / "laps"
CHOICE_FILE = OUT / "choice.json"


def clean(laps: dict) -> float:
    """Calculates the clean laps of one policy in percent, without laps that do not count."""
    ends, counted = np.array(laps["terminal"]), np.array(laps["counted"])
    return 100 * float((ends[counted] == 0).mean())


def drive_once(runs: list, errors: str, file: Path) -> None:
    """Drives in a new process, unless the laps exist."""
    if not file.exists():
        in_new_process(partial(drive, runs, errors, file))


def check(memory: str) -> float:
    """Trains one arm with each wanted change and compares them.

    Args:
        memory: Key of ``ARMS``.

    Returns:
        The wanted change with the higher mean; its seeds are not used again.

    Raises:
        RuntimeError: If the GRU needs more time than planned; then a person decides.
    """
    runs = [run for change in WANTED_CHANGES for run in runs_of(memory, change, CHECK_SEEDS, CHECK)]
    start, new = perf_counter(), not trained(runs)
    train(runs)
    minutes = (perf_counter() - start) / 60
    if new:
        print(f"check {memory}: trained in {minutes:.0f} minutes", flush=True)
    if memory == STATE and new and minutes > LONGEST_FIRST_GROUP_MIN:
        raise RuntimeError(f"the GRU needed {minutes:.0f} minutes")
    file = LAPS / f"check_{memory}.json"
    drive_once(runs, TEST, file)
    laps = loads(file.read_text())["policies"]
    means = {
        change: float(np.mean([clean(laps[run.name]) for run in runs
                               if run.learning.desired_kl == change]))
        for change in WANTED_CHANGES
    }
    print(f"check {memory}: {means}", flush=True)
    return max(means, key=means.get)


def choose_changes() -> dict[str, float]:
    """Makes the check for every arm, the GRU first, and keeps the choice."""
    if not CHOICE_FILE.exists():
        choice = {memory: check(memory) for memory in (STATE, *(a for a in ARMS if a != STATE))}
        CHOICE_FILE.write_text(dumps(choice))
    return loads(CHOICE_FILE.read_text())


def main_part(choice: dict[str, float]) -> None:
    """Trains and drives every arm, ten seeds of each at a time.

    Args:
        choice: The wanted change of every arm.
    """
    for first in range(0, len(SEEDS), GROUP):
        for memory, change in choice.items():
            runs = runs_of(memory, change, SEEDS[first : first + GROUP], MAIN)
            train(runs)
            for errors in MAIN_TESTS:
                drive_once(runs, errors, LAPS / f"{memory}_{first}_{errors}.json")
            print(f"END {memory}, seeds from {first}", flush=True)
