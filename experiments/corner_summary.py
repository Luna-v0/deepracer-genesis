"""Combine the ceiling, replay and training files into the numbers of RESULT_CORNER.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LOG = Path("logs/corner")
ARMS = ("F-full", "F-cam-speed")


def load(path: Path) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def main() -> None:
    held = {(a, s, d): load(LOG / "replay" / f"capped_{a}_1.0_A4_s{s}__held__{d}.npz")
            for a in ARMS for s in range(3)
            for d in ("all_on", "offset", "gain", "steering", "delay", "deadband", "mps", "all_off")}
    print("== DR part off: clean %, change vs all_on in points per seed")
    for a in ARMS:
        for d in ("all_on", "offset", "gain", "steering", "delay", "deadband", "mps", "all_off"):
            c = np.array([(held[a, s, d]["terminal"] == 0).mean() for s in range(3)]) * 100
            b = np.array([(held[a, s, "all_on"]["terminal"] == 0).mean() for s in range(3)]) * 100
            print(f"{a:12s} {d:9s} {c.mean():5.1f}  {(c - b).mean():+5.1f}  {np.round(c - b, 1)}")
    print("== train vs held-out clean % (mean action)")
    for a in ARMS:
        for s in range(3):
            t = load(LOG / "replay" / f"capped_{a}_1.0_A4_s{s}__train__all_on.npz")
            per = [np.mean(t["terminal"][t["track_index"] == i] == 0) for i in range(47)]
            print(a, s, f"train {np.mean(t['terminal'] == 0) * 100:.1f}",
                  f"held {np.mean(held[a, s, 'all_on']['terminal'] == 0) * 100:.1f}",
                  "training tracks at 0 %:", int(np.sum(np.array(per) == 0)))
    ti = held["F-full", 0, "all_on"]["track_index"]
    names = held["F-full", 0, "all_on"]["tracks"]
    for d in ("all_on", "all_off", "offset"):
        won = np.any([held[a, s, d]["terminal"] == 0 for a in ARMS for s in range(3)], axis=0)
        fast, slow = (LOG / f"ceiling_stock_{d}_1.0{x}.npz" for x in ("", "_slow"))
        diff = LOG / f"ceiling_diff_{d}_1.0.npz"
        cols = {"F-full": np.mean([held["F-full", s, d]["terminal"] == 0 for s in range(3)], 0),
                "any_policy": won}
        if fast.exists():
            z = load(fast)
            cols["stock_plan1.0"] = z["plan_ok"]
            if "terminal" in z:
                cols["stock_drive"] = z["terminal"] == 0
                cols["stock_shown"] = won | (z["terminal"] == 0)
        if slow.exists():
            cols["stock_plan_slow"] = load(slow)["plan_ok"]
            print(d, "policy or driver laps where the slow plan says impossible:",
                  int((cols.get("stock_shown", won) & ~cols["stock_plan_slow"]).sum()))
        if diff.exists():
            z = load(diff)
            cols["diff_plan"], cols["diff_drive"] = z["plan_ok"], z["terminal"] == 0
        print(f"== {d}: " + " | ".join(cols))
        for i, n in enumerate(names):
            print(f"{n:18s}", " ".join(f"{100 * v[ti == i].mean():6.0f}" for v in cols.values()))
        print(f"{'all':18s}", " ".join(f"{100 * v.mean():6.1f}" for v in cols.values()))
    for f in sorted((LOG / "train").glob("*/result.json")):
        r = json.loads(f.read_text())
        for d in ("all_on", "offset", "all_off"):
            t = np.array(r[d]["terminal"])
            k = np.array(r[d]["track_index"])
            print(f.parent.name, d, f"clean {np.mean(t == 0):.3f} off {np.mean(t == 1):.3f} "
                  f"stall {np.mean(t == 5):.3f}", [round(float(np.mean(t[k == i] == 0)), 2) for i in range(12)])


if __name__ == "__main__":
    main()
