"""Chooses the winner of each way: every setting has one training per group of tracks.

Run it when all searches are finished. Copy the laptop's ``runs/campaigns`` here first.
"""

from __future__ import annotations

from experiments.campaign_ways.finalists import DRIVING_WAYS
from experiments.campaign_ways.finalists import finished_tries
from experiments.campaign_ways.finalists import result_of
from experiments.campaign_ways.finalists import save_winner
from experiments.campaign_ways.finalists import winner


def choose(way: str) -> None:
    """Find the winner of one way, print why, and write it down for the finals.

    Args:
        way: One of ``DRIVING_WAYS``.
    """
    tries = {own.number: own for own in finished_tries(way)}
    results = {
        number: [result_of(folder) for folder in own.folders] for number, own in tries.items()
    }
    for number, own in results.items():
        clean = " / ".join(f"{100 * one.clean:.1f}" for one in own)
        scores = " / ".join(f"{one.score:.3f}" for one in own)
        print(f"{way} try {number}: clean laps {clean} %, scores {scores} m/s")
    best = winner(results)
    save_winner(way, tries[best])
    print(f"{way}: try {best} wins, {tries[best].settings}", flush=True)


if __name__ == "__main__":
    for each_way in DRIVING_WAYS:
        choose(each_way)
