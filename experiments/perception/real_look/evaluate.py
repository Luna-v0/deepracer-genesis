"""Scores trained runs on the hand-labelled real frames, as the earlier report did.

``python -m experiments.perception.real_look.evaluate RUNS_DIR``: exports each run to
ONNX, then writes RUNS_DIR/real_scores.json and prints one table. CPU only.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from deepracer_genesis.deploy.perception_onnx import export_perception_cnn
from deepracer_genesis.experiment.provenance import capture_provenance
from experiments.places import REPORTS

REPORT = REPORTS / "2026-12-21_cnn_real_input"
sys.path.insert(0, str(REPORT))
import common  # noqa: E402
import variants  # noqa: E402

KIT_CNN = "kit jittered"  # the state CNN that drove K08 and K09
SIGN = {"left": 1, "right": -1}
BEND_RAD = 0.5  # simulator frames turning less than this are not scored
CURVATURE = 2.5  # curvature outputs to radians of turn over 3 m (common.turn_of)
# The confirmation runs' folders; K05 and K07 share K06's camera pose (confirm.py).
common.RUN_DIR.update(
    K04="diag_K04_redscan_l4", K05="diag_K05_redscan_s1", K07="diag_K07_pwgru"
)
OWN_CAMERA = {"K05": "K06", "K07": "K06"}


class TrainedNet(common.Net):
    """One of this pilot's ONNX files behind the car's own backend class."""

    def __init__(self, onnx: Path) -> None:
        self.name, self.b = "jittered", common.create_backend("onnxruntime")
        self.m = self.b.load(str(onnx), "CPU")


def real_stacks(rows: Sequence[dict], repaint: bool) -> list[np.ndarray]:
    """Returns the car-preprocessed stack of each labelled frame."""
    stacks = []
    for row in rows:
        frames = common.real_frames(row["run"], int(row["frame"]))
        if repaint:
            camera = OWN_CAMERA.get(row["run"], row["run"])
            frames = [variants.look(f, camera, **variants.ALL) for f in frames]
        stacks.append(common.stack(frames))
    return stacks


def correct(net, stacks: list[np.ndarray], sign: np.ndarray, side: bool) -> np.ndarray:
    """Returns ``(frames, 2)`` hits: each frame, then its mirror image.

    Args:
        net: A CNN from the kit or from this pilot.
        stacks: Network inputs.
        sign: +1 left or -1 right per frame.
        side: Score the car's side of the road instead of the bend direction.
    """
    read = common.lateral_of if side else common.turn_of
    seen = read("jittered", net(stacks))
    mirrored = read("jittered", net([s[..., ::-1].copy() for s in stacks]))
    return np.stack([np.sign(seen) == sign, np.sign(mirrored) == -sign], 1)


def spread(hits: np.ndarray, scene: np.ndarray) -> list[float]:
    """Returns the mean and its 95 % range over scenes, rounded."""
    values = variants.ci(hits, scene, np.random.default_rng(0))
    return [round(float(v), 3) for v in values]


def main() -> None:
    """Exports and scores every run under the given folder."""
    root = Path(sys.argv[1])
    folders = sorted(p.parent for p in root.glob("*/run.json"))
    nets = {KIT_CNN: common.Net("jittered")}
    for folder in folders:
        export_perception_cnn(folder / "perception.pt", folder / "export")
        nets[folder.name] = TrainedNet(folder / "export" / "perception.onnx")

    bends = [r for r in common.labels() if r["bend_far"] in SIGN]
    sides = [r for r in common.labels() if r["side"] in SIGN]
    extra = list(csv.DictReader((REPORT / "labels_confirm.csv").open()))
    sets = {
        "bend": (bends, "bend_far", False, False),
        "bend, repainted": (bends, "bend_far", False, True),
        "side": (sides, "side", True, False),
        "extra bend": (extra, "bend_far", False, False),
        "extra bend, repainted": (extra, "bend_far", False, True),
    }
    hits: dict[str, dict[str, np.ndarray]] = {name: {} for name in nets}
    scenes = {}
    for title, (rows, column, side, repaint) in sets.items():
        stacks = real_stacks(rows, repaint)
        sign = np.array([SIGN[r[column]] for r in rows])
        # the extra frames have no scene label, so each run counts as one scene
        scenes[title] = np.array([r.get("scene", r["run"]) for r in rows])
        for name, net in nets.items():
            hits[name][title] = correct(net, stacks, sign, side)

    frames, state = common.sim_sets(per_track=60)
    turn = CURVATURE * (2 * state[:, 5] + state[:, 6])
    keep = np.flatnonzero(np.abs(turn) > BEND_RAD)
    stacks = [common.stack(frames[i]) for i in keep]
    for name, net in nets.items():
        answer = np.sign(common.turn_of("jittered", net(stacks)))
        hits[name]["sim bend"] = (answer == np.sign(turn[keep]))[:, None]
    scenes["sim bend"] = keep // 60  # one group per held-out track

    looks = sorted({name.rsplit("_s", 1)[0] for name in nets if name != KIT_CNN})
    for look in looks:  # every frame's average over the seeds
        seeds = [h for name, h in hits.items() if name.rsplit("_s", 1)[0] == look]
        hits[f"{look} mean"] = {t: np.mean([s[t] for s in seeds], 0) for t in scenes}
    scores = {
        name: {title: spread(h[title], scenes[title]) for title in scenes}
        for name, h in hits.items()
    }
    for look in looks:
        if look != "standard" and "standard" in looks:
            scores[f"{look} minus standard"] = {
                t: spread(hits[f"{look} mean"][t] - hits["standard mean"][t], scenes[t])
                for t in scenes
            }
    record = {"scores": scores, "provenance": capture_provenance()}
    (root / "real_scores.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{'':24s}" + "".join(f"{t:>23s}" for t in scenes))
    for name, row in scores.items():
        cells = (f"{m:.2f} [{lo:.2f},{hi:.2f}]" for m, lo, hi in row.values())
        print(f"{name:24s}" + "".join(f"{c:>23s}" for c in cells))


if __name__ == "__main__":
    main()
