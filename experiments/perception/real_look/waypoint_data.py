"""Builds a bounded, worktree-local sample of the randomized v1 corpus."""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import label
from scipy.ndimage import uniform_filter

from deepracer_genesis.envs.track import load_route
from experiments.perception.real_look.corpus import FRAMES
from experiments.perception.real_look.parts import DASH
from experiments.perception.real_look.parts import OUTSIDE
from experiments.perception.real_look.parts import ROAD
from experiments.perception.real_look.parts import SKY
from experiments.perception.real_look.parts import encode_parts
from experiments.perception.real_look.parts import floor_grid
from experiments.perception.real_look.waypoint_geometry import DISTANCES
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M
from experiments.perception.real_look.waypoint_geometry import WAYPOINTS
from experiments.perception.real_look.waypoint_geometry import Route
from experiments.perception.real_look.waypoint_geometry import wrap

PROJECT = Path("/home/lunav0/.SecretProjects")
ASSETS = PROJECT / "deepracer-genesis/deepracer_genesis/assets"
CORPUS = PROJECT / "deepracer-studies/runs/perception_corpus/v1"
COUNTS = {"train": 768, "held-out": 500}
CHANNELS = ("code", "size", "pose", "ST", "W4", "W8", "W6", "points", "heading")


def track_route(track: str) -> Route:
    route_path = ASSETS / "routes" / f"{track}.npy"
    if not route_path.is_file():
        route_path = ASSETS / "tracks" / "generated" / track / "route.npy"
    return Route(load_route(str(route_path)))


def classify_randomized(rgb: np.ndarray) -> np.ndarray:
    """Separates the flat painted regions after the corpus's color remapping."""
    luma = np.einsum("ijk,k->ij", rgb, [0.299, 0.587, 0.114])
    bright = luma >= 145
    components, count = label(bright)
    area = np.bincount(components.ravel(), minlength=count + 1)
    # A white shoulder generally connects to an image edge. Interior
    # yellow marks can touch the bottom but occupy much smaller components.
    edge = np.concatenate((components[:, 0], components[:, -1], components[-1]))
    contacts = np.bincount(edge, minlength=count + 1)
    shoulder = (contacts >= 5) & (area >= 160)
    shoulder[0] = False
    outside = shoulder[components]
    if outside.any():
        # Recover disconnected regions of the same paint, including far arms.
        main = np.argmax(np.where(shoulder, area, 0))
        white = np.median(rgb[components == main], axis=0)
        difference = np.abs(rgb - white).max(axis=-1)
        outside |= bright & (difference <= 16)

    part = np.full(rgb.shape[:2], ROAD, dtype=np.uint8)
    part[luma < 32] = SKY
    part[bright] = DASH
    part[outside] = OUTSIDE
    paved = (part == ROAD) | (part == DASH)
    neighbours = uniform_filter(paved.astype(np.float32), 3, mode="nearest") * 9
    part[(part == ROAD) & (neighbours < 3.5)] = OUTSIDE
    return part


def valid_ends(car: np.ndarray, episode: np.ndarray, step: np.ndarray) -> np.ndarray:
    continuous = (np.diff(car) == 0) & (np.diff(episode) == 0) & (np.diff(step) == 1)
    windows = np.lib.stride_tricks.sliding_window_view(continuous, FRAMES - 1)
    return np.flatnonzero(windows.all(axis=1)) + FRAMES - 1


def prepare_track(task: tuple[Path, Path, str, str, int]) -> dict:
    corpus, out, split, track, count = task
    folder = corpus / track
    meta = json.loads((folder / "meta.json").read_text())
    if (
        meta["split"] != split
        or meta["tracks"] != [track]
        or meta["cnn_target_slice"] != [0, 7]
        or meta["resolution"] != [160, 120]
        or meta["frame_interval_s"] != 0.07
    ):
        raise ValueError(f"Unexpected corpus metadata for {track}")
    table = pq.read_table(sorted(folder.glob("rollout_*.parquet")))
    ends = valid_ends(*(table[key].to_numpy() for key in ("env", "episode", "t")))
    picks = np.sort(np.random.default_rng(2302).choice(ends, count, replace=False))
    row, lookup = np.unique(
        picks[:, None] + np.arange(1 - FRAMES, 1), return_inverse=True
    )
    lookup = lookup.reshape(count, FRAMES)
    pose = np.stack(table["pose"].to_numpy()).astype(np.float32)
    state = np.stack(table["state"].to_numpy())[picks, :7].astype(np.float32)
    route = track_route(track)
    selected = pose[picks]
    arc, sign, segment = route.localize(selected, state[:, 1] * np.pi)
    heading = wrap(route.yaw[segment] - selected[:, 2] + np.where(sign < 0, np.pi, 0))
    labels = {
        "ST": state,
        "points": route.points(selected, arc, sign, DISTANCES),
        "heading": heading,
    }
    for name, distances in WAYPOINTS.items():
        points = route.points(selected, arc, sign, distances)
        labels[name] = points.reshape(len(picks), -1) / WAYPOINT_SCALE_M

    floor = floor_grid()
    image = table["image"]
    codes, sizes = [], []
    for index in row:
        rgb = np.asarray(
            Image.open(io.BytesIO(image[int(index)].as_py())).convert("RGB")
        )
        part = classify_randomized(rgb)
        code, size = encode_parts(part, floor)
        codes.append(code)
        sizes.append(size)
    target = out / split / track
    target.mkdir(parents=True, exist_ok=True)
    # Keep the deduplicated frame arrays and the index into them.
    np.save(target / "code.npy", np.stack(codes))
    np.save(target / "size.npy", np.stack(sizes))
    np.save(target / "pose.npy", pose[row])
    np.save(target / "lookup.npy", lookup)
    np.save(target / "source_row.npy", picks)
    for name, values in labels.items():
        np.save(target / f"{name}.npy", values.astype(np.float32))
    return {
        "track": track,
        "split": split,
        "valid_stacks": len(ends),
        "stacks": len(picks),
        "frames": len(row),
        "half_width": route.half_width,
        "reverse_share": float(np.mean(sign < 0)),
    }


def prepare(corpus: Path, out: Path, smoke: bool, workers: int) -> None:
    """Samples exactly the declared split and builds local data for the pilot."""
    split = json.loads((corpus / "config.json").read_text())["split"]
    tracks = [name for names in split.values() for name in names]
    if len(tracks) != len(set(tracks)):
        raise ValueError("A track occurs more than once in the corpus split")
    jobs = [
        (corpus, out, group, track, 12 if smoke else count)
        for group, count in COUNTS.items()
        for track in (split[group][:1] if smoke else split[group])
    ]
    with ProcessPoolExecutor(workers) as pool:
        manifest = []
        for result in pool.map(prepare_track, jobs):
            manifest.append(result)
            print(result, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


class TrackStacks:
    """Loads only the stacks selected for this track."""

    def __init__(self, folder: Path) -> None:
        self.name = folder.name
        self.arrays = {
            key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in CHANNELS
        }
        self.lookup = np.load(folder / "lookup.npy")

    def batch(self, rows: np.ndarray) -> tuple[np.ndarray, ...]:
        lookup = self.lookup[rows]
        return tuple(self.arrays[key][lookup] for key in ("code", "size", "pose"))


def load_tracks(root: Path, manifest: Sequence[dict], split: str) -> list[TrackStacks]:
    return [
        TrackStacks(root / split / row["track"])
        for row in manifest
        if row["split"] == split
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.corpus, args.out, args.smoke, args.workers)


if __name__ == "__main__":
    main()
