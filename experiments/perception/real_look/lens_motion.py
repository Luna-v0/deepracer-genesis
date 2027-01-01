"""Recovers the true motion of every stored picture stack from the raw recordings.

The picture corpus kept only road labels. Its picks come from a recorded seed, so they can
be drawn again; the stored labels prove that the same rows were found.
"""

from __future__ import annotations

from io import BytesIO
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import TRACKS, load_route
from experiments.campaign.jobs import read_record, write_record
from experiments.perception.real_look.lens_corpus import LOW, targets
from experiments.perception.real_look.waypoint_data import valid_ends
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M, Route

MOTION = "motion.npy"  # (stacks, 2): speed / 2 m/s, turn rate / 3 rad/s, at the newest picture
POSES = "poses.npy"  # (stacks, 4, 4): x, y, yaw in the newest picture's frame, and zero
SPEED_SCALE, TURN_SCALE = 2.0, 3.0
SLOW_LIMIT, SLOW_BINS = 1.2, 12  # m/s; the policy drives at up to 1 m/s
# Beyond about 0.8 half-widths on the outside of a bend the base corpus has few pictures.
EDGE_STEPS = (0.8, 0.9, 1.0, 1.1, 1.4)  # half-widths; the car leaves the track near 1.4
EDGE_BEND_M = 0.8  # least sideways distance of the waypoint 2 m ahead that counts as a bend
STATE_SPEED, STATE_TURN = 4.0, 5.0  # how the recorder scaled the same two values


def relative_poses(pose: np.ndarray) -> np.ndarray:
    """Expresses each stack's poses in the frame of its newest picture.

    Args:
        pose: ``(stacks, 4, 4)`` world x, y, yaw and progress, oldest first.

    Returns:
        Same shape; the newest pose is zero and the last channel is always zero.
    """
    last = pose[:, -1:]
    dx, dy = (pose[..., i] - last[..., i] for i in (0, 1))
    cos, sin = np.cos(last[..., 2]), np.sin(last[..., 2])
    turn = pose[..., 2] - last[..., 2]
    out = np.zeros_like(pose)
    out[..., 0], out[..., 1] = cos * dx + sin * dy, cos * dy - sin * dx
    out[..., 2] = (turn + np.pi) % (2 * np.pi) - np.pi
    return out


def _read_rows(raw: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ends, poses, states, offset = [], [], [], 0
    for shard in sorted(raw.glob("window-*/rollout_*.parquet")):
        table = pq.read_table(shard, columns=["env", "episode", "t", "pose", "state"])
        ends.append(valid_ends(*(table[k].to_numpy() for k in ("env", "episode", "t"))) + offset)
        poses.append(np.stack(table["pose"].to_numpy()))
        states.append(np.stack(table["state"].to_numpy()))
        offset += len(table)
    return tuple(map(np.concatenate, (ends, poses, states)))


def save_motion(path: Path) -> str:
    """Writes ``MOTION`` and ``POSES`` next to one track's pictures.

    Args:
        path: The track's finished corpus folder.

    Returns:
        One line about the track's speeds.

    Raises:
        ValueError: If the redrawn rows do not reproduce the stored labels.
    """
    record = read_record(path / "corpus.json")
    ends, poses, states = _read_rows(Path(record["raw_dir"]))
    rng = np.random.default_rng(record["seed"])
    picks = np.sort(rng.choice(ends, record["sampled"], replace=False))
    route = Route(load_route(str(Path(ASSETS_DIR) / TRACKS[record["track"]][1])))
    if not np.array_equal(targets(route, poses[picks], states[picks]), np.load(path / "target.npy")):
        raise ValueError(f"{record['track']}: redrawn rows differ from the stored labels")
    speed = states[picks, 2] * STATE_SPEED
    turn = states[picks, 3] * STATE_TURN
    _write_motion(path, states[picks], poses[picks[:, None] + np.arange(-3, 1)])
    low, middle, high = np.quantile(speed, (0.05, 0.5, 0.95))
    return f"{record['track']}: speed {low:.2f} / {middle:.2f} / {high:.2f} m/s, turn sd {turn.std():.2f}"


def slow_picks(ends: np.ndarray, speed: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Draws stacks with speeds spread evenly between standing and ``SLOW_LIMIT``.

    Args:
        ends: Rows that close a valid stack.
        speed: Speed in m/s at every row.
        count: How many stacks to draw; fewer come back when a speed is rare.
        seed: Seed of the draw.

    Returns:
        Sorted rows, each at most once.
    """
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, SLOW_LIMIT, SLOW_BINS + 1)
    which = np.digitize(speed[ends], edges[1:-1])
    slow = (speed[ends] >= 0) & (speed[ends] < SLOW_LIMIT)
    groups = [ends[slow & (which == i)] for i in range(SLOW_BINS)]
    share = count // SLOW_BINS
    return np.sort(np.concatenate([rng.permutation(group)[:share] for group in groups]))


def outside_of_bend(target: np.ndarray) -> np.ndarray:
    """Measures how far each car stands towards the outside of the bend ahead.

    Args:
        target: ``(stacks, 10)`` road labels as stored in ``target.npy``.

    Returns:
        Half-widths from the centre line, positive outside; zero where the road is straight.
    """
    side = target[:, 7] * WAYPOINT_SCALE_M  # left metres of the waypoint 2 m ahead
    return np.where(abs(side) > EDGE_BEND_M, -np.sign(side) * target[:, 8], 0)


def edge_picks(ends: np.ndarray, outside: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Draws stacks near the outer edge of bends, spread evenly over ``EDGE_STEPS``.

    Args:
        ends: Rows that close a valid stack.
        outside: For each of ``ends``, the result of ``outside_of_bend``.
        count: How many stacks to draw; fewer come back when a distance is rare.
        seed: Seed of the draw.

    Returns:
        Sorted rows, each at most once.
    """
    rng = np.random.default_rng(seed)
    groups = [ends[(outside >= low) & (outside < high)] for low, high in pairwise(EDGE_STEPS)]
    share = count // len(groups)
    return np.sort(np.concatenate([rng.permutation(group)[:share] for group in groups]))


def save_edge_corpus(path: Path, out: Path, count: int) -> str:
    """Builds the outer-edge twin of one track's corpus from the same raw recordings.

    Args:
        path: The track's finished corpus folder.
        out: Folder for the twin; its attempt folder is made inside.
        count: Stacks wanted.

    Returns:
        One line about what was found.
    """
    record = read_record(path / "corpus.json")
    ends, poses, states = _read_rows(Path(record["raw_dir"]))
    route = Route(load_route(str(Path(ASSETS_DIR) / TRACKS[record["track"]][1])))
    outside = outside_of_bend(targets(route, poses[ends], states[ends]))
    picks = edge_picks(ends, outside, count, record["seed"] + 2)
    return _save_twin(record, out, "edge", picks, poses, states)


def save_slow_corpus(path: Path, out: Path, count: int) -> str:
    """Builds the slow twin of one track's corpus from the same raw recordings.

    Args:
        path: The track's finished corpus folder.
        out: Folder for the slow twin; its attempt folder is made inside.
        count: Stacks wanted.

    Returns:
        One line about what was found.
    """
    record = read_record(path / "corpus.json")
    ends, poses, states = _read_rows(Path(record["raw_dir"]))
    speed = states[:, 2] * STATE_SPEED
    picks = slow_picks(ends, speed, count, record["seed"] + 1)
    return _save_twin(record, out, "slow", picks, poses, states)


def _save_twin(
    record: dict, out: Path, kind: str, picks: np.ndarray, poses: np.ndarray, states: np.ndarray
) -> str:
    raw = Path(record["raw_dir"])
    frames = picks[:, None] + np.arange(-3, 1)
    rows, lookup = np.unique(frames, return_inverse=True)
    attempt = out / f"attempt-{kind}"
    attempt.mkdir(parents=True, exist_ok=True)
    np.save(attempt / "low.npy", _read_pictures(raw, rows))
    np.save(attempt / "lookup.npy", lookup.reshape(-1, 4))
    route = Route(load_route(str(Path(ASSETS_DIR) / TRACKS[record["track"]][1])))
    np.save(attempt / "target.npy", targets(route, poses[picks], states[picks]))
    _write_motion(attempt, states[picks], poses[frames])
    write_record(attempt / "corpus.json", {**record, "sampled": len(picks), kind: True})
    write_record(out / "complete.json", {"attempt": attempt.name, "exit_code": 0})
    return f"{record['track']}: {len(picks)} {kind} stacks, {len(rows)} pictures"


def _read_pictures(raw: Path, rows: np.ndarray) -> np.ndarray:
    pictures, offset = [], 0
    for shard in sorted(raw.glob("window-*/rollout_*.parquet")):
        column = pq.read_table(shard, columns=["image"])["image"]
        here = rows[(rows >= offset) & (rows < offset + len(column))] - offset
        for png in column.take(here).to_pylist():
            with Image.open(BytesIO(png)) as picture:
                pictures.append(np.asarray(picture.resize(LOW, Image.Resampling.BOX)))
        offset += len(column)
    return np.stack(pictures)


def _write_motion(folder: Path, state: np.ndarray, stacks: np.ndarray) -> None:
    speed, turn = state[:, 2] * STATE_SPEED, state[:, 3] * STATE_TURN
    motion = np.stack((speed / SPEED_SCALE, turn / TURN_SCALE), 1)
    np.save(folder / MOTION, motion.astype(np.float32))
    np.save(folder / POSES, relative_poses(stacks).astype(np.float32))
