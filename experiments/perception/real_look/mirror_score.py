"""Fairer real-picture score: every frame and its mirror, as recorded and repainted."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from collections import defaultdict
from json import dumps
from pathlib import Path

import numpy as np
import torch

from deepracer_genesis.perception.model import load_checkpoint
from experiments.perception.real_look.lens_heads import decode
from experiments.perception.real_look.waypoint_geometry import bend, bend_class
from experiments.perception.real_look.waypoint_real import BEND_REPORT, SIGN

# Which parts of the real picture get the simulator's colours.
LOOKS = {
    "recorded": (),
    "sky": ("sky",),
    "outside": ("outside",),
    "road": ("road",),
    "dash": ("dash",),
    "not sky": ("outside", "road", "dash"),
    "not outside": ("sky", "road", "dash"),
    "not road": ("sky", "outside", "dash"),
    "not dash": ("sky", "outside", "road"),
    "repainted": ("sky", "outside", "road", "dash"),
}


def scene_range(ok: np.ndarray, scenes: np.ndarray, draws: int = 4000) -> list[float]:
    """Return the 95 % range of the mean when whole scenes are drawn again."""
    rng = np.random.default_rng(0)
    names = np.unique(scenes)
    total = np.array([ok[scenes == name].sum() for name in names])
    count = np.array([ok[scenes == name].size for name in names])
    pick = rng.integers(len(names), size=(draws, len(names)))
    return np.quantile(total[pick].sum(1) / count[pick].sum(1), (0.025, 0.975)).tolist()


@torch.inference_mode()
def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--looks", nargs="+", choices=LOOKS, default=["recorded", "repainted"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sys.path.insert(0, str(BEND_REPORT))
    import common
    import variants

    rows = [row for row in common.labels() if row["bend_far"] in SIGN]
    truth = np.array([SIGN[row["bend_far"]] for row in rows])
    scenes = np.array([row["scene"] for row in rows])
    frames = [common.real_frames(row["run"], int(row["frame"])) for row in rows]
    looks = {
        name: np.concatenate(
            [
                common.stack(
                    [variants.look(x, row["run"], **dict.fromkeys(parts, True)) for x in f]
                )
                for f, row in zip(frames, rows, strict=True)
            ]
        )
        for name, parts in LOOKS.items()
        if name in args.looks
    }
    result, pooled = {}, defaultdict(list)
    for path in args.models:
        model = load_checkpoint(path)
        arm = "/".join(path.parts[-5:-3])
        for look, images in looks.items():
            pair = [images, images[..., ::-1].copy()]
            turn = np.stack(
                [bend(decode(model(torch.from_numpy(x)).numpy()).points) for x in pair], 1
            )
            sign = np.stack([truth, -truth], 1)
            side = np.sign(turn) == sign
            strict = bend_class(turn) == sign
            result["/".join(path.parts[-5:-2]) + " " + look] = {
                "side": side.mean(),
                "strict": strict.mean(),
                "says_left": (turn[:, 0] > 0).mean(),
                "says_left_mirror": (turn[:, 1] > 0).mean(),
                "turn_deg": np.rad2deg(turn).round(1).tolist(),
            }
            pooled[arm, look].append(side)
    print(f"{len(rows)} frames + mirrors, {len(set(scenes))} scenes; chance 50 %")
    for look in looks:
        base = np.mean(pooled[next(iter(pooled))[0], look], 0)
        for (arm, name), seeds in pooled.items():
            if name != look:
                continue
            ok = np.mean(seeds, 0)
            lo, hi = scene_range(ok, scenes)
            dlo, dhi = scene_range(ok - base, scenes)
            each = " ".join(f"{100 * seed.mean():.0f}" for seed in seeds)
            print(
                f"{look:11} {arm:12} seeds {each:9} mean {100 * ok.mean():.0f} "
                f"[{100 * lo:.0f}-{100 * hi:.0f}]  against first arm "
                f"{100 * (ok - base).mean():+.0f} [{100 * dlo:+.0f} {100 * dhi:+.0f}]"
            )
    args.out.write_text(dumps(result, indent=1))


if __name__ == "__main__":
    main()
