# `analysis.anchors` — the versioned anchor file

Anchors are the two pre-registered points every normalized score is
measured against, stored on disk as JSON:

- **floor** — the random-legal policy's score on that track;
- **ceiling** — a frozen reference policy's score on that track.

They are produced once (a random-legal sweep over every track plus the
reference policy's existing eval records), written to a small file, and
never move afterwards. The `version` string is the protocol identity: two
runs normalized under different anchor versions are **not comparable**, and
the dashboards say so instead of silently mixing them.

Deriving min/max from the arms being plotted is deliberately not supported:
it makes every score a function of which arms happen to be present, pins
the best arm to 1.0 and the worst to 0.0 by construction, and moves every
other curve when an arm is added or removed.

## The file

```json
{
  "version": "v1",
  "created": "2026-11-29T12:00:00+00:00",
  "source": "random-legal sweep + frozen reference eval",
  "floor": {"reinvent_base": 0.05, "reInvent2019_track": 0.04},
  "ceiling": {"reinvent_base": 0.95, "reInvent2019_track": 0.72}
}
```

`load_anchors(path, tracks=...)` validates every value, rejects mismatched
floor/ceiling track sets, and reports tracks the caller asked for but the
file lacks as `missing` (those tasks are masked downstream, never filled)
and file tracks the caller did not ask about as `extra`.

## Runnable example

```python
import os
import tempfile

from deepracer_genesis.analysis.anchors import load_anchors, write_anchors
from deepracer_genesis.analysis.stats import normalized_scores

path = os.path.join(tempfile.mkdtemp(), "anchors.json")
write_anchors(
    path,
    floor={"reinvent_base": 0.05, "reInvent2019_track": 0.04},
    ceiling={"reinvent_base": 0.95, "reInvent2019_track": 0.72},
    version="v1",
    source="random-legal sweep + frozen reference eval",
)

anchors = load_anchors(path, tracks=["reinvent_base", "some_new_track"])
print(anchors.version, anchors.tracks, anchors.missing)
# v1 ('reInvent2019_track', 'reinvent_base') ('some_new_track',)

lo, hi = anchors.arrays(["reinvent_base", "some_new_track"])
result = normalized_scores(
    {"reinvent_base": [0.8], "some_new_track": [0.5]}, lo, hi)
print(result.mask, result.n_excluded, result.excluded)
# [ True False] 1 ('some_new_track',)
```

The new track has no anchors, so it is masked out of the aggregate rather
than normalized against an invented span.

## API

::: deepracer_genesis.analysis.anchors
