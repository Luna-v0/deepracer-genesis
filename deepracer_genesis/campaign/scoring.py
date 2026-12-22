"""The proposal's HPO score: mean over tracks of speed / (1 + c * halt rate) (pure)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

#: Halt penalty c of the proposal, fixed before the search.
HALT_PENALTY = 10.0

#: The evaluator's rule for one episode per car; older records count restarts too.
FIRST_EPISODE_RULE = "first_per_env"


def track_score(metrics: Mapping[str, Any], c: float = HALT_PENALTY) -> float:
    """One track's score, `mean_speed_mps / (1 + c * halt_rate)`.

    Raises:
        ValueError: If the metrics were not counted one episode per car, or a value
            is missing or not finite.
    """
    rule = metrics.get("episode_rule", "all_finished")
    if rule != FIRST_EPISODE_RULE:
        raise ValueError(
            f"episode_rule is {rule!r}; the score needs {FIRST_EPISODE_RULE!r}"
        )
    speed, halt_rate = metrics.get("mean_speed_mps"), metrics.get("halt_rate")
    if speed is None or halt_rate is None:
        raise ValueError("metrics need mean_speed_mps and halt_rate")
    speed, halt_rate = float(speed), float(halt_rate)
    if not (math.isfinite(speed) and math.isfinite(halt_rate)):
        raise ValueError(f"non-finite metrics: speed {speed}, halt rate {halt_rate}")
    return speed / (1.0 + c * halt_rate)


def hpo_score(
    holdout: Mapping[str, Mapping[str, Any]],
    tracks: Sequence[str],
    c: float = HALT_PENALTY,
) -> float:
    """Mean `track_score` over `tracks`, read from a record's `holdout` block.

    Raises:
        ValueError: If `tracks` is empty or a track has no usable metrics.
    """
    if not tracks:
        raise ValueError("no tracks to score")
    scores = []
    for track in tracks:
        if track not in holdout:
            raise ValueError(f"the record has no metrics for {track!r}")
        scores.append(track_score(holdout[track], c))
    return sum(scores) / len(scores)
