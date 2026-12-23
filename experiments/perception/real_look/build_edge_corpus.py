"""Build the outer-edge pictures of every track. Settings are the constants below."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain

from experiments.campaign.s3_queue import completed, corpus_name
from experiments.perception.real_look.lens_corpus import ROOT, policy_split
from experiments.perception.real_look.lens_motion import save_edge_corpus
from experiments.perception.real_look.lens_paint import split_track

STACKS = {"train": 384, "held-out": 200}  # wanted per track
PARALLEL = 5


def build(group: str, track: str) -> str:
    """Builds one track, with the part codes that painting needs for the training tracks.

    Args:
        group: "train" or "held-out".
        track: Track name.

    Returns:
        One line about what was found.
    """
    source = completed(ROOT, corpus_name("base", group, track), "corpus.json")
    out = ROOT / corpus_name("edge", group, track)
    line = save_edge_corpus(source, out, STACKS[group])
    if group == "train":
        split_track(out / "attempt-edge")
    return line


if __name__ == "__main__":
    with ProcessPoolExecutor(PARALLEL) as pool:
        groups = (
            pool.map(partial(build, group), tracks) for group, tracks in policy_split().items()
        )
        for line in chain.from_iterable(list(groups)):
            print(line, flush=True)
    print("ALL END", flush=True)
