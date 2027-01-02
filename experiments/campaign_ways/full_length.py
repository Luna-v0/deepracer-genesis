"""Would the stop rule of the search end good trainings too early? About 5 hours on the card.

It was chosen on curves of the pilot, which had another network and always the same car. Here the
first setting of every way trains to the very end, without a stop, on the first set of training
tracks of the search. Then the rule is applied to the finished curves. Start it from the
repository; its files stay apart from those of the campaign, in ``FOLDER``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from json import loads
from os import chdir
from pathlib import Path

from deepracer_genesis.campaign.naming import SearchStudy
from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.plan import Cell
from deepracer_genesis.campaign.plan import EarlyStop
from experiments.campaign_ways import prepare
from experiments.campaign_ways import question_1
from experiments.campaign_ways.finals import LEARN
from experiments.campaign_ways.pictures import CHECKS_FILE
from experiments.campaign_ways.pictures import DRIVER_FILE
from experiments.campaign_ways.pictures import stop_rule
from experiments.three_ways.stopping import reported

FOLDER = Path("runs/full_length")
FIRST = {
    "end_to_end": (question_1.end_to_end, question_1.BY_REWARD_FIRST),
    "copying": (question_1.copying, question_1.COPYING_FIRST),
    "driver_with_reader": (question_1.driver_with_reader, question_1.DRIVER_FIRST),
}
RULES = {"search": question_1.CAMPAIGN.stop, "finals": question_1.FINAL_STOP}
FIRST_LINE = (
    "First setting of every way, trained to the end without a stop, one training each. "
    f"DYNAMICS-SMALL+{question_1.PULL}, 2.0 m/s, reward S, 35 training tracks, checks on these tracks"
)
MOST_LOST = 0.03  # share of clean laps: 3 of 100, as the rule itself asks for a new best


def first_cell(way: str) -> Cell:
    """Plan the training that the search does first, but without a stop.

    Args:
        way: One of ``FIRST``.

    Returns:
        The training on groups 2, 3 and 4.
    """
    pipeline, settings = FIRST[way]
    campaign = replace(question_1.CAMPAIGN, stop=None)
    search = SearchStudy(campaign.name, way, None)
    return campaign.cells(search, pipeline(Fixed(settings)), Path(way))[0]


def lost(shares: Sequence[float], rule: EarlyStop, cell: Cell) -> tuple[int, float]:
    """Apply a stop rule to a finished curve.

    Args:
        shares: Clean laps of every check, from 0 to 1.
        rule: The stop rule.
        cell: The training.

    Returns:
        The check after which it ends, and how much better a later check was.
    """
    own = reported(shares, stop_rule(replace(cell, stop=rule)))
    return own.last, max(shares) - shares[own.best - 1]


def lines_of(way: str, cell: Cell) -> list[str]:
    """Describe the curve of a way and what each rule would have done.

    Args:
        way: One of ``FIRST``.
        cell: Its finished training.

    Returns:
        The lines.
    """
    shares = loads((cell.root / CHECKS_FILE).read_text())["clean"]
    lines = [f"{way}: clean laps {' '.join(f'{100 * share:.1f}' for share in shares)}"]
    for name, rule in RULES.items():
        end, less = lost(shares, rule, cell)
        verdict = "TOO EARLY" if less > MOST_LOST else "not too early"
        lines.append(f"  rule of the {name}: ends after check {end}, {100 * less:.1f} points "
                     f"below the best of all checks: {verdict}")
    return lines


def main() -> None:
    """Train what is missing, then write the table."""
    question_1.BEST_READER = question_1.READER_FIRST  # the best one is not known yet
    FOLDER.mkdir(parents=True, exist_ok=True)
    chdir(FOLDER)
    groups = prepare.training_groups()[0]
    prepare.make_teachers(prepare.tracks_of(groups), question_1.SEEDS)
    reader = question_1.road_reader(Fixed(question_1.READER_FIRST))
    prepare.make_readers(reader, prepare.tracks_of(groups), question_1.SEEDS)
    prepare.make_errors(reader, groups)
    lines = [FIRST_LINE]
    for way in FIRST:
        cell = first_cell(way)
        if not (cell.root / DRIVER_FILE).exists():
            LEARN[way]([cell])
        lines += lines_of(way, cell)
    Path("table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
