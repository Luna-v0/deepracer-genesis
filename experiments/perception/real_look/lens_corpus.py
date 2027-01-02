"""Collect the policy pilot split through the ADR 0013 camera."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from os import environ
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

import experiments
from deepracer_genesis import ASSETS_DIR, measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera, lens_forward_m
from deepracer_genesis.envs.features import PerceptionFeatures
from deepracer_genesis.envs.track import TRACKS, load_route
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.stages import DomainRandomizationCamera, VectorPolicy
from deepracer_genesis.randomization.car_lens import (
    DEFAULT_F_RANGE,
    DEFAULT_K1_RANGE,
    NOMINAL_F_PX,
    NOMINAL_K1,
)
from deepracer_genesis.seeding import seed_everything
from experiments.campaign.jobs import write_record
from experiments.perception.real_look.waypoint_data import valid_ends
from experiments.perception.real_look.waypoint_geometry import (
    DISTANCES,
    WAYPOINT_SCALE_M,
    Route,
)
from experiments.places import RAW_PICTURES
from experiments.sight_speed_pilot import STUDY
from experiments.waypoint_policy_pilot import specs

ROOT = Path("runs/s3")
RAW_ROOT = RAW_PICTURES
NATIVE = (320, 240)
LOW = (160, 120)
DT = 0.07
PITCH = 12.3
HEIGHT = 0.135
HEIGHT_OFFSET = -0.025
CARS = 256
WINDOW = 16
REPEATS = {"train": 4, "held-out": 1}
SAMPLES = {"train": 768, "held-out": 500}
GEOMETRIES = ("base", "lens", "mount", "sharp")
KEEP_NATIVE = ("base", "sharp")  # these also store the 320x240 pictures
# "sharp" is "base" drawn at twice the size: at 1.0 the lens stretches the far road's pixels.
RENDER_SCALE = {"sharp": 2.0}
REBAKE = "1689d18"


def policy_split() -> dict[str, tuple[str, ...]]:
    """Read the same split via the policy protocol's full spec constructor."""
    train, held = specs("A4", 0, False)
    return {"train": tuple(train.env.tracks), "held-out": tuple(held.env.tracks)}


def mesh_hash(track: str) -> str:
    """Verify that the registered mesh is the one in the rebaked tree."""
    mesh = Path(ASSETS_DIR) / TRACKS[track][0]
    relative = mesh.relative_to(Path(ASSETS_DIR).parent.parent)
    expected = check_output(["git", "show", f"{REBAKE}:{relative}"])
    digest = sha256(mesh.read_bytes()).hexdigest()
    if digest != sha256(expected).hexdigest():
        raise ValueError(f"{track} uses a mesh different from {REBAKE}")
    return digest


def simulator(track: str, cars: int, geometry: str, cpu: bool, seed: int):
    """Build the rollout scene with matched render optics across geometry arms."""
    if geometry not in GEOMETRIES:
        raise ValueError(f"Unknown geometry {geometry}")
    if not cpu:
        # The installed adapter sets its default at import time.
        import_module("gs_madrona")
        cache = Path(environ["XDG_CACHE_HOME"]) / "madrona"
        cache.mkdir(parents=True, exist_ok=True)
        environ["MADRONA_ROOT_CACHE_DIR"] = str(cache)
    lens = DomainRandomizationCamera(
        car_lens={
            "f": NOMINAL_F_PX,
            "k1": NOMINAL_K1,
            "render_scale": RENDER_SCALE.get(geometry, 1.0),
        },
        car_lens_f_range=DEFAULT_F_RANGE if geometry == "lens" else None,
        car_lens_k1_range=DEFAULT_K1_RANGE if geometry == "lens" else None,
        camera_jitter={"pitch_deg": 2.0} if geometry == "mount" else False,
        camera_mount_height_m=(
            (HEIGHT_OFFSET - 0.015, HEIGHT_OFFSET + 0.015)
            if geometry == "mount"
            else HEIGHT_OFFSET
        ),
    )
    environment = CameraEnvironment(
        render="madrona",
        backend="cpu" if cpu else "gpu",
        resolution=NATIVE,
        fov=82.0,
        camera_tilt_deg=PITCH,
        frame_stack=1,
        lookahead_k=10,
        tracks=(track,),
        num_envs=cars,
        random_direction=0.5,
        control_dt_s=DT,
        feature_set=PerceptionFeatures,
    )
    sim = Builder(
        replace((environment >> lens >> VectorPolicy()).build(), seed=seed)
    ).sim()
    sim.cfg["spawn"]["spawn_yaw_noise"] = 0.5
    sim.cfg["spawn"]["spawn_lateral_noise"] = 1.1 * float(
        sim.track.tracks[0].half_width.median()
    )
    return sim


def targets(route: Route, pose: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Pack four forward/left pairs, normalized lateral and normalized heading."""
    arc, direction, _ = route.localize(pose, state[:, 1] * np.pi)
    points = route.points(pose, arc, direction, DISTANCES)
    return np.column_stack(
        (points.reshape(-1, 8) / WAYPOINT_SCALE_M, state[:, :2])
    ).astype(np.float32)


def annotate(rgb: np.ndarray, target: np.ndarray, out: Path) -> None:
    """Draw labels in the lens image using the nominal level ground plane."""
    camera = GroundCamera(
        NOMINAL_F_PX,
        NOMINAL_K1,
        0,
        PITCH,
        HEIGHT,
        lens_forward_m(measurements.current()),
        640,
        480,
    ).resized(rgb.shape[1])
    image = Image.fromarray(rgb).resize((640, 480))
    draw = ImageDraw.Draw(image)
    points = camera.project(target[:8].reshape(4, 2) * WAYPOINT_SCALE_M)
    pixels = points * (640 / rgb.shape[1])
    valid = camera.visible(points)
    for i, (x, y) in enumerate(pixels):
        if valid[i]:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#31faff", outline="black")
            draw.text(
                (x + 8, y - 10),
                f"{DISTANCES[i]:.1f} m",
                fill="#31faff",
                stroke_fill="black",
                stroke_width=2,
            )
        if i and valid[i] and valid[i - 1]:
            draw.line([tuple(pixels[i - 1]), (x, y)], fill="#31faff", width=2)
    draw.rectangle((0, 0, 640, 27), fill="black")
    draw.text(
        (8, 4),
        f"lateral {target[8]:+.2f} half-widths   "
        f"car heading error {target[9] * 180:+.1f} deg",
        font=ImageFont.load_default(size=16),
        fill="white",
    )
    image.save(out)


def prepare(
    shards: list[Path],
    track: str,
    out: Path,
    count: int,
    seed: int,
    geometry: str,
    preview: bool,
) -> int:
    """Sample whole stacks and store deduplicated RGB and geometry arrays."""
    tables, candidates = [], []
    offset = 0
    for shard in shards:
        table = pq.read_table(
            shard, columns=["env", "episode", "t", "pose", "state", "image"]
        )
        ends = valid_ends(*(table[key].to_numpy() for key in ("env", "episode", "t")))
        candidates.append(ends + offset)
        offset += len(table)
        tables.append(table)
    table = pa.concat_tables(tables)
    ends = np.concatenate(candidates)
    if len(ends) < count:
        raise ValueError(f"{track}: {len(ends)} valid stacks for {count} samples")
    picks = np.sort(np.random.default_rng(seed).choice(ends, count, replace=False))
    rows, lookup = np.unique(picks[:, None] + np.arange(-3, 1), return_inverse=True)
    lookup = lookup.reshape(count, 4)
    poses = np.stack(table["pose"].take(picks).to_numpy())
    states = np.stack(table["state"].take(picks).to_numpy())
    route = Route(load_route(str(Path(ASSETS_DIR) / TRACKS[track][1])))
    target = targets(route, poses, states)
    native = None
    if geometry in KEEP_NATIVE:
        width, height = NATIVE
        native = np.lib.format.open_memmap(
            out / "native.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(rows), height, width, 3),
        )
    width, height = LOW
    low = np.lib.format.open_memmap(
        out / "low.npy", mode="w+", dtype=np.uint8, shape=(len(rows), height, width, 3)
    )
    for i, png in enumerate(table["image"].take(rows).to_pylist()):
        with Image.open(BytesIO(png)) as frame:
            if native is not None:
                native[i] = np.asarray(frame)
            low[i] = np.asarray(frame.resize(LOW, Image.Resampling.BOX))
    if native is not None:
        native.flush()
    low.flush()
    np.save(out / "lookup.npy", lookup)
    np.save(out / "target.npy", target)
    if preview:
        for i in np.linspace(0, count - 1, min(count, 8), dtype=int):
            rgb = (native if native is not None else low)[lookup[i, -1]]
            Image.fromarray(rgb).save(out / f"frame-{i:03}.png")
            annotate(rgb, target[i], out / f"labels-{i:03}.png")
    return len(ends)


def collect(
    track: str, group: str, geometry: str, mode: str, attempt: Path, raw_dir: Path
) -> dict:
    """Run the existing teacher and window recorder against the lens scene."""
    split = policy_split()
    if track not in split[group]:
        raise ValueError(f"{track} is absent from the policy's {group} split")
    digest = mesh_hash(track)
    seed = 4100 + (split["train"] + split["held-out"]).index(track) * 20
    seed_everything(seed)
    if str(STUDY / "experiments") not in experiments.__path__:
        experiments.__path__.append(str(STUDY / "experiments"))
    recorder = import_module("experiments.perception_corpus.collect")
    drivers = import_module("experiments.perception_corpus.drivers")
    cars = 4 if mode == "smoke" else CARS
    config = recorder.CorpusConfig(
        split={group: (track,)},
        frames_per_track=cars * WINDOW,
        drive_steps=20 if mode == "smoke" else 120,
        record_from=2 if mode == "smoke" else 8,
        record_steps=WINDOW,
        appearance_strength=0.0,
        seed=seed,
    )
    started = perf_counter()
    sim = simulator(track, cars, geometry, mode == "smoke", seed)
    driver = drivers.CorpusDriver(config, drivers.load_policy(config, sim.device), sim)
    setup = perf_counter() - started
    shards, durations = [], []
    repeats = REPEATS[group] if mode == "full" else 1
    for index in range(repeats):
        start = perf_counter()
        seed_everything(seed + index)
        folder = raw_dir / f"window-{index:02}"
        folder.mkdir(parents=True)
        recorder.write_shards(
            folder, recorder.record(sim, driver, config, seed + index)
        )
        shards.extend(sorted(folder.glob("rollout_*.parquet")))
        durations.append(perf_counter() - start)
        print(f"{track} window {index + 1}/{repeats}: {durations[-1]:.2f}s", flush=True)
    start = perf_counter()
    samples = 8 if mode == "smoke" else SAMPLES[group]
    valid = prepare(shards, track, attempt, samples, seed, geometry, mode != "full")
    prep = perf_counter() - start
    frames = repeats * cars * WINDOW
    end_to_end = perf_counter() - started
    record = {
        "track": track,
        "split": group,
        "geometry": geometry,
        "mode": mode,
        "seed": seed,
        "frames": frames,
        "valid_stacks": valid,
        "sampled": samples,
        "mesh_sha256": digest,
        "teacher_sha256": recorder.teacher_hash(config),
        "lens": {"f": NOMINAL_F_PX, "k1": NOMINAL_K1},
        "render_scale": RENDER_SCALE.get(geometry, 1.0),
        "resolution": NATIVE,
        "fov_deg": 82,
        "frame_interval_s": DT,
        "setup_s": setup,
        "windows_s": durations,
        "prepare_s": prep,
        "wall_s": end_to_end,
        "frames_per_s": frames / end_to_end,
        "raw_dir": str(raw_dir.resolve()),
        "parquet_bytes": sum(shard.stat().st_size for shard in shards),
    }
    if mode == "timing":
        n_tracks = sum(map(len, split.values()))
        n_windows = sum(len(split[key]) * REPEATS[key] for key in split)
        record.update(
            collection_fps=frames / sum(durations),
            projected_frames=n_windows * cars * WINDOW,
            projected_collection_hours=(
                n_tracks * (setup + prep) + n_windows * durations[0]
            )
            / 3600,
        )
    write_record(attempt / "corpus.json", record)
    print(record, flush=True)
    return record


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("track")
    parser.add_argument("group", choices=REPEATS)
    parser.add_argument("geometry", choices=GEOMETRIES)
    parser.add_argument("mode", choices=("full", "smoke", "timing"))
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    args.attempt.mkdir(parents=True, exist_ok=True)
    collect(
        args.track, args.group, args.geometry, args.mode, args.attempt, args.raw_dir
    )


if __name__ == "__main__":
    main()
