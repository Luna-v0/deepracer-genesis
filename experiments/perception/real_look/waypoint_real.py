"""Checks the pilot checkpoints on the existing lab photos and bend labels."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from deepracer_genesis.perception.model import load_checkpoint
from experiments.perception.real_look.waypoint_data import PROJECT
from experiments.perception.real_look.waypoint_geometry import DISTANCES
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M
from experiments.perception.real_look.waypoint_geometry import bend
from experiments.perception.real_look.waypoint_geometry import bend_class
from experiments.perception.real_look.waypoint_geometry import decode
from experiments.perception.real_look.waypoint_geometry import impossible
from experiments.perception.real_look.waypoint_geometry import wrap

REPORTS = PROJECT / "reports"
BEND_REPORT = REPORTS / "2026-12-21_cnn_real_input"
PHOTOS = REPORTS / "2026-12-21_lab_data/photos"
LAB_WIDTH_M = 0.35
SIGN = {"left": 1, "right": -1}


def report_loaders() -> tuple[Any, Any]:
    sys.path.insert(0, str(BEND_REPORT))
    sys.path.insert(0, str(REPORTS / "2026-12-21_lab_scoring"))
    return importlib.import_module("common"), importlib.import_module("lab_cnns")


def read_bends(common: Any) -> tuple[list[dict], list[dict], np.ndarray]:
    """Reads the same original 39 four-frame inputs used by the real-look report."""
    labelled = [row for row in common.labels() if row["bend_far"] in SIGN]
    if len(labelled) != 39:
        raise ValueError(f"Expected 39 original bend labels, found {len(labelled)}")
    seen, missing, stacks = [], [], []
    for row in labelled:
        frames = common.real_frames(row["run"], int(row["frame"]))
        if any(frame is None for frame in frames):
            missing.append(row)
            continue
        seen.append(row)
        stacks.append(common.stack(frames))
    return seen, missing, np.concatenate(stacks) if stacks else np.empty((0,))


def read_labs(common: Any, lab: Any) -> tuple[list[tuple], list[dict]]:
    """Uses the report's eight central frames and car stack preprocessing per pose."""
    with (PHOTOS / "positions.csv").open(newline="") as handle:
        labelled = list(csv.DictReader(handle))
    if len(labelled) != 3:
        raise ValueError(f"Expected three labelled photo poses, found {len(labelled)}")
    seen, missing = [], []
    for row in labelled:
        paths = sorted(
            (PHOTOS / "poses" / f"pose_{int(row['pose']):02d}").glob("*.jpg")
        )
        if not paths:
            missing.append(row)
            continue
        indices = lab.pick_frames(0, len(paths) - 1)
        images = {
            index: cv2.imread(str(paths[index]))
            for index in {max(0, i - k) for i in indices for k in range(4)}
        }
        if any(frame is None for frame in images.values()):
            missing.append(row)
            continue
        stacks = [lab.stack_at(images.__getitem__, index, 0) for index in indices]
        seen.append((row, np.concatenate(stacks)))
    return seen, missing


@torch.inference_mode()
def run(root: Path, out: Path) -> None:
    """Writes real predictions without requiring transfer or metric bend truth."""
    common, lab = report_loaders()
    rows, missing, frames = read_bends(common)
    photos, missing_photos = read_labs(common, lab)
    real = {
        "labelled_frames": rows,
        "unreadable_frames": missing,
        "unreadable_poses": missing_photos,
        "models": {},
    }
    torch.set_num_threads(4)
    for run_path in sorted(root.glob("*/run.json")):
        record = json.loads(run_path.read_text())
        arm = record["arm"]
        model = load_checkpoint(run_path.parent / "perception.pt")
        lab_rows = []
        for row, stack in photos:
            output = np.median(
                model(torch.from_numpy(stack)).numpy(), axis=0, keepdims=True
            )
            road = decode(arm, output, LAB_WIDTH_M)
            label = row["heading"].split()
            car_yaw = 0.0 if label == ["straight"] else SIGN[label[0]] * float(label[1])
            expected_heading = -np.deg2rad(car_yaw)
            # This projection is illustrative, since only the local pose was measured.
            straight_y = np.sin(expected_heading) * DISTANCES
            lab_rows.append(
                {
                    "pose": int(row["pose"]),
                    "stack_count": len(stack),
                    "car_heading_deg": car_yaw,
                    "predicted_car_heading_deg": float(-np.rad2deg(road.heading[0])),
                    "heading_abs_error_deg": float(
                        np.rad2deg(abs(wrap(road.heading - expected_heading)[0]))
                    ),
                    "impossible_common": bool(impossible(road.points)[0]),
                    "straight_extrapolation_abs_error_m": abs(
                        road.points[0, :, 1] - straight_y
                    ).tolist(),
                    "predicted_points_m": road.points[0].tolist(),
                }
            )

        scored_frames = {}
        if rows:
            expected = np.array([SIGN[row["bend_far"]] for row in rows])
            for variant, stacks, sign in (
                ("original", frames, expected),
                ("mirror", frames[..., ::-1].copy(), -expected),
            ):
                output = model(torch.from_numpy(stacks)).numpy()
                road = decode(arm, output, LAB_WIDTH_M)
                predicted = bend_class(bend(road.points))
                scored_frames[variant] = {
                    "frame_count": len(sign),
                    "correct": int((predicted == sign).sum()),
                    "straight": int((predicted == 0).sum()),
                    "predicted_bend": predicted.tolist(),
                    "impossible_common": int(impossible(road.points).sum()),
                }
                if arm == "W6":
                    scored_frames[variant]["impossible_through_3m"] = int(
                        impossible(output.reshape(-1, 6, 2) * WAYPOINT_SCALE_M).sum()
                    )

        real["models"][run_path.parent.name] = {"bends": scored_frames, "lab": lab_rows}
    out.write_text(json.dumps(real, indent=2, allow_nan=False) + "\n")
    print(f"{len(rows)}/39 bend frames and {len(photos)}/3 photo poses readable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.models, args.out)


if __name__ == "__main__":
    main()
