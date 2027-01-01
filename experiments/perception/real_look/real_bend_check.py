"""Score finished campaign checkpoints against real bends and visible dash paint."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from typing import Any

import cv2
import numpy as np
import torch

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay.camera import GroundCamera, lens_forward_m
from deepracer_genesis.perception.model import load_checkpoint
from deepracer_genesis.randomization.car_lens import NOMINAL_F_PX, NOMINAL_K1
from experiments.campaign.jobs import read_record, write_record
from experiments.campaign.s3_queue import completed
from experiments.perception.real_look.lens_corpus import ROOT
from experiments.perception.real_look.lens_heads import (
    _bend_source,
    decode,
    real_inputs,
)
from experiments.perception.real_look.waypoint_geometry import (
    DISTANCES,
    bend,
    bend_class,
)
from experiments.perception.real_look.waypoint_real import SIGN

NEAR = {**SIGN, "straight": 0}
NAMES = {value: name for name, value in NEAR.items()}
CROP_ROW = 130
# Fixed detector from the existing real-frame dash_geometry.py eye-label helper.
HSV_MIN = (12, 110, 130)
HSV_MAX = (32, 255, 255)
DASH_TOP = 150
DASH_MIN_AREA = 12
DASH_LIMIT_M = 4.0
OUTPUT = Path("logs/s3/real-offline")


@dataclass(frozen=True)
class Dash:
    """Visible dash outline and its projected centre at each supported depth."""

    contour: np.ndarray
    forward: np.ndarray
    lateral: np.ndarray


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    camera: GroundCamera
    dashes: tuple[Dash, ...]


def yellow_dashes(image: np.ndarray, camera: GroundCamera) -> tuple[Dash, ...]:
    """Trace yellow connected components and back-project their scanline centres."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_MIN, HSV_MAX)
    mask[:DASH_TOP] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    dashes = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < DASH_MIN_AREA or y + height >= image.shape[0] - 1:
            continue
        component = (labels[y : y + height, x : x + width] == index).astype(np.uint8)
        v, u = np.nonzero(component)
        centre = np.bincount(v, weights=u) / np.bincount(v)
        pixels = np.column_stack((x + centre + 0.5, y + np.arange(height) + 0.5))
        ground = camera.to_floor(pixels)
        usable = np.isfinite(ground).all(axis=1) & (ground[:, 0] > 0)
        usable &= ground[:, 0] < DASH_LIMIT_M
        forward, inverse = np.unique(ground[usable, 0], return_inverse=True)
        if len(forward) < 2:
            continue
        lateral = np.bincount(inverse, weights=ground[usable, 1]) / np.bincount(inverse)
        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(int(x), int(y)),
        )
        dashes.append(Dash(contours[0], forward, lateral))
    return tuple(dashes)


def lateral_errors(points: np.ndarray, dashes: tuple[Dash, ...]) -> list[float | None]:
    """Compare left coordinates where exactly one dash covers the predicted depth."""
    errors = []
    for x, y in points:
        visible = [dash for dash in dashes if dash.forward[0] <= x <= dash.forward[-1]]
        if len(visible) == 1 and np.isfinite(y):
            dash = visible[0]
            reference = np.interp(x, dash.forward, dash.lateral)
            errors.append(float(abs(y - reference)))
        else:
            errors.append(None)
    return errors


def bend_scores(rows: list[dict], predicted: np.ndarray) -> dict:
    """Count near matches and strict left/right reversals on their available labels."""
    far = np.asarray([SIGN[row["bend_far"]] for row in rows])
    near = [NEAR.get(row["bend_near"]) for row in rows]
    return {
        "far_correct": int(np.count_nonzero(predicted == far)),
        "far_total": len(far),
        "far_opposite": int(np.count_nonzero(predicted == -far)),
        "near_correct": sum(
            int(label == value)
            for label, value in zip(near, predicted, strict=True)
            if label is not None
        ),
        "near_total": sum(label is not None for label in near),
    }


def _frame(common: Any, row: dict) -> Frame:
    run = row["run"]
    image = common.real_frames(run, int(row["frame"]))[-1]
    session = read_record(common.DATA / common.RUN_DIR[run] / "session.json")
    camera = GroundCamera(
        NOMINAL_F_PX,
        NOMINAL_K1,
        0.0,
        session["pitch_deg"],
        session["height_m"],
        lens_forward_m(measurements.current()),
        640,
        480,
    ).resized(image.shape[1])
    return Frame(image, camera, yellow_dashes(image, camera))


def _tile(frame: Frame, row: dict, points: np.ndarray, predicted: int) -> np.ndarray:
    image = frame.image.copy()
    cv2.drawContours(
        image, [dash.contour for dash in frame.dashes], -1, (255, 70, 255), 2
    )
    pixels = frame.camera.project(points)
    previous = None
    for index, ((u, v), visible) in enumerate(
        zip(pixels, frame.camera.visible(pixels), strict=True), start=1
    ):
        current = (round(u), round(v)) if visible else None
        if current is not None:
            if previous is not None:
                cv2.line(image, previous, current, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(image, current, 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, current, 5, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(
                image,
                str(index),
                (current[0] + 9, current[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
        previous = current
    tile = cv2.resize(image[CROP_ROW:], (320, 175), interpolation=cv2.INTER_AREA)
    tile = cv2.copyMakeBorder(tile, 23, 2, 0, 2, cv2.BORDER_CONSTANT)
    text = (
        f"{row['run']} f{row['frame']} | far {row['bend_far']} "
        f"near {row['bend_near'] or '-'} | {NAMES[predicted]}"
    )
    cv2.putText(
        tile,
        text,
        (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def _write_sheet(out: Path, tiles: list[np.ndarray]) -> None:
    columns = 4
    padded = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    sheet = np.vstack(
        [np.hstack(padded[i : i + columns]) for i in range(0, len(padded), columns)]
    )
    pending = out.with_name(f".{out.name}")
    if not cv2.imwrite(str(pending), sheet):
        raise OSError(f"Could not write {pending}")
    pending.replace(out)


@torch.inference_mode()
def score(
    checkpoint: Path,
    arm: str,
    out: Path,
    common: Any,
    cache: dict[tuple[str, str], Frame],
) -> dict:
    """Run the clean CPU inference path and write scores beside a contact sheet."""
    rows, missing, images = real_inputs(common, arm, "cpu")
    if not rows:
        raise ValueError("None of the 39 labelled frames were readable")
    model = load_checkpoint(checkpoint)
    points = decode(model(images).numpy()).points
    predicted = bend_class(bend(points))
    reference = bend_scores(rows, predicted)
    per_frame, tiles = [], []
    for row, path, answer in zip(rows, points, predicted, strict=True):
        key = (row["run"], row["frame"])
        if key not in cache:
            cache[key] = _frame(common, row)
        frame = cache[key]
        errors = lateral_errors(path, frame.dashes)
        tiles.append(_tile(frame, row, path, int(answer)))
        per_frame.append(
            {
                **row,
                "predicted": NAMES[answer],
                "detected_dashes": len(frame.dashes),
                "points_xy_m": path.tolist(),
                "abs_lateral_errors_m": errors,
            }
        )
    errors = [entry["abs_lateral_errors_m"] for entry in per_frame]
    pairs = [error for row in errors for error in row if error is not None]
    legacy = read_record(checkpoint.parent / "metrics.json").get("real_bends")
    report = {
        "arm": arm,
        "checkpoint": str(checkpoint),
        **reference,
        "recorded_far": {key: legacy[key] for key in ("correct", "total")}
        if legacy
        else None,
        "missing": missing,
        "dash_frames": sum(entry["detected_dashes"] > 0 for entry in per_frame),
        "point_frames": sum(any(error is not None for error in row) for row in errors),
        "point_count": len(pairs),
        "point_mae_m": float(np.mean(pairs)) if pairs else None,
        "per_waypoint": [
            {
                "distance_m": float(distance),
                "count": len(values),
                "mae_m": float(np.mean(values)) if values else None,
            }
            for distance, column in zip(
                DISTANCES, zip(*errors, strict=True), strict=True
            )
            for values in [[error for error in column if error is not None]]
        ],
        "per_frame": per_frame,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_sheet(out / "overlay.png", tiles)
    write_record(out / "scores.json", report)
    return report


def score_finished(
    root: Path, output: Path, common: Any, cache: dict[tuple[str, str], Frame]
) -> int:
    """Score successfully published runs, including later completed attempts."""
    errors = 0
    for marker in sorted(root.glob("*/*/s*/complete.json")):
        job = marker.parent.relative_to(root)
        attempt = completed(root, str(job), "metrics.json")
        if attempt is None:
            continue
        out = output / job / attempt.name
        if (out / "scores.json").is_file() and (out / "overlay.png").is_file():
            continue
        record = read_record(attempt / "metrics.json")
        try:
            report = score(attempt / "perception.pt", record["arm"], out, common, cache)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            print(f"{job}: offline scoring failed: {error}", flush=True)
            errors += 1
            continue
        print(
            f"{job}: far {report['far_correct']}/{report['far_total']}, "
            f"near {report['near_correct']}/{report['near_total']}, "
            f"opposite {report['far_opposite']}/{report['far_total']}, "
            f"{report['point_count']} scored points across {report['point_frames']} frames",
            flush=True,
        )
    return errors


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--follow-pid", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    common, cache = _bend_source(), {}
    if args.follow_pid is not None:
        proc = Path("/proc") / str(args.follow_pid) / "stat"
        started = _running_since(proc)
        while started is not None and _running_since(proc) == started:
            score_finished(args.root, args.out, common, cache)
            sleep(30)
    return int(score_finished(args.root, args.out, common, cache) > 0)


def _running_since(stat: Path) -> str | None:
    try:
        fields = stat.read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[19] if fields[0] != "Z" else None


if __name__ == "__main__":
    raise SystemExit(main())
