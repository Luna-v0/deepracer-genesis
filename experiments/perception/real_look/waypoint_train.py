"""Trains matched camera heads sequentially and scores them on the frozen split."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import mse_loss
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from deepracer_genesis.perception.model import PerceptionCNN
from deepracer_genesis.perception.model import save_checkpoint
from experiments.perception.real_look.corpus import MIRROR_SIGN
from experiments.perception.real_look.paint import LOOKS
from experiments.perception.real_look.paint import Painter
from experiments.perception.real_look.paint import through_camera
from experiments.perception.real_look.train import FRAME_INTERVAL_S
from experiments.perception.real_look.train import Recipe
from experiments.perception.real_look.train import picture_maker
from experiments.perception.real_look.waypoint_data import TrackStacks
from experiments.perception.real_look.waypoint_data import load_tracks
from experiments.perception.real_look.waypoint_geometry import ARM_SIZE
from experiments.perception.real_look.waypoint_geometry import WAYPOINT_SCALE_M
from experiments.perception.real_look.waypoint_geometry import Road
from experiments.perception.real_look.waypoint_geometry import bend
from experiments.perception.real_look.waypoint_geometry import bend_class
from experiments.perception.real_look.waypoint_geometry import decode
from experiments.perception.real_look.waypoint_geometry import impossible
from experiments.perception.real_look.waypoint_geometry import metrics

LOG = logging.getLogger(__name__)
ARMS = ("W4", "W8", "W6", "ST")
SEEDS = (0, 1, 2)
STEPS = 5000
BATCH = 128


class TrainingStacks:
    """Keeps compressed camera parts on the GPU for matched random draws."""

    def __init__(self, tracks: Sequence[TrackStacks]) -> None:
        frames = sum(len(track.arrays["pose"]) for track in tracks)
        stacks = sum(len(track.lookup) for track in tracks)
        height, width = tracks[0].arrays["code"].shape[1:]
        self.code = torch.empty(
            (frames, height, width), device="cuda", dtype=torch.uint8
        )
        self.size = torch.empty_like(self.code)
        self.pose = torch.empty((frames, 4), device="cuda")
        lookup, offset = [], 0
        for track in tracks:
            count = len(track.arrays["pose"])
            sl = slice(offset, offset + count)
            for key, gpu in (
                ("code", self.code),
                ("size", self.size),
                ("pose", self.pose),
            ):
                gpu[sl].copy_(torch.from_numpy(track.arrays[key].copy()))
            lookup.append(track.lookup + offset)
            offset += count
        self.lookup = torch.tensor(np.concatenate(lookup), device="cuda")
        self.target = {
            arm: torch.tensor(
                np.concatenate([track.arrays[arm] for track in tracks]), device="cuda"
            )
            for arm in ARMS
        }
        LOG.info("cached %d training stacks, %d unique frames", stacks, frames)

    def batch(self, ids: Tensor) -> dict[str, Tensor]:
        rows = self.lookup[ids]
        return {
            "code": self.code[rows],
            "size": self.size[rows],
            "pose": self.pose[rows],
        }


def mirror(
    image: Tensor, target: Tensor, flip: Tensor, sign: Tensor
) -> tuple[Tensor, Tensor]:
    """Mirrors image columns and the corresponding signed output channels."""
    return (
        torch.where(flip[:, None, None, None], image.flip(-1), image),
        torch.where(flip[:, None], target * sign, target),
    )


def train(
    data: TrainingStacks,
    picture: Callable[[dict[str, Tensor]], Tensor],
    arm: str,
    seed: int,
    recipe: Recipe,
) -> PerceptionCNN:
    torch.manual_seed(seed)
    order = torch.Generator(device="cuda").manual_seed(seed + 123)
    model = PerceptionCNN(n_targets=ARM_SIZE[arm]).to(
        device="cuda", memory_format=torch.channels_last
    )
    optimizer = Adam(
        model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay, fused=True
    )
    schedule = CosineAnnealingLR(optimizer, T_max=recipe.steps)
    sign = MIRROR_SIGN if arm == "ST" else (1.0, -1.0) * (ARM_SIZE[arm] // 2)
    signs = torch.tensor(sign, device="cuda")
    # The final linear layer uses a different number of random draws in each arm.
    # Reset the augmentation stream after initialization.
    torch.manual_seed(seed + 456)
    start = time.monotonic()
    running_loss = torch.zeros((), device="cuda")
    report_every = min(250, recipe.steps)
    for step in range(1, recipe.steps + 1):
        ids = torch.randint(
            len(data.lookup), (recipe.batch,), generator=order, device="cuda"
        )
        flip = torch.rand(recipe.batch, generator=order, device="cuda") < 0.5
        image, target = mirror(
            picture(data.batch(ids)), data.target[arm][ids], flip, signs
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = mse_loss(
                model(image.contiguous(memory_format=torch.channels_last)), target
            )
        loss.backward()
        optimizer.step()
        schedule.step()
        running_loss += loss.detach()
        if step % report_every == 0 or step == recipe.steps:
            window = (step - 1) % report_every + 1
            loss_value = running_loss.item() / window
            if not np.isfinite(loss_value):
                raise ValueError(f"Nonfinite loss for {arm} seed {seed} at step {step}")
            LOG.info(
                "%s seed %d, step %d/%d, loss %.5f, %.1f steps/s",
                arm,
                seed,
                step,
                recipe.steps,
                loss_value,
                step / (time.monotonic() - start),
            )
            running_loss.zero_()
    return model.eval()


@torch.inference_mode()
def score(
    model: PerceptionCNN,
    tracks: Sequence[TrackStacks],
    arm: str,
    width: float,
    picture: Callable[[dict[str, Tensor]], Tensor],
    batch: int,
) -> tuple[dict, dict]:
    """Scores every held-out track using the same deterministic paint draws."""
    torch.manual_seed(2387)
    by_track, outputs = {}, {}
    for track in tracks:
        # Fixed full batch shape avoids recompiling the painter on the last chunk.
        count = len(track.lookup)
        picks = np.arange(-(-count // batch) * batch) % count
        predictions = []
        for rows in picks.reshape(-1, batch):
            stack = {
                key: torch.from_numpy(values).to("cuda")
                for key, values in zip(
                    ("code", "size", "pose"), track.batch(rows), strict=True
                )
            }
            predictions.append(model(picture(stack)).cpu().numpy())
        output = np.concatenate(predictions)[:count]
        if not np.isfinite(output).all():
            raise ValueError(f"Nonfinite predictions for {arm} on {track.name}")
        truth = Road(track.arrays["points"], track.arrays["heading"])
        by_track[track.name] = metrics(decode(arm, output, width), truth)
        if arm == "W6":
            by_track[track.name]["impossible_through_3m"] = float(
                impossible(output.reshape(-1, 6, 2) * WAYPOINT_SCALE_M).mean()
            )
        outputs[track.name] = output
    return by_track, outputs


def eager_picture(data: dict[str, Tensor], painter: Painter) -> Tensor:
    return through_camera(painter(data["code"], data["size"], data["pose"]))


def main() -> None:
    """Runs one smoke or the complete, sequential GPU pilot."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires local CUDA access")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    manifest = json.loads((args.data / "manifest.json").read_text())
    training = load_tracks(args.data, manifest, "train")
    held_out = load_tracks(args.data, manifest, "held-out")
    assert len(training) == (1 if args.smoke else 37)
    assert len(held_out) == (1 if args.smoke else 12)
    assert {t.name for t in training}.isdisjoint(t.name for t in held_out)
    width = float(
        np.median([r["half_width"] for r in manifest if r["split"] == "train"])
    )
    args.out.mkdir(parents=True, exist_ok=True)
    data = TrainingStacks(training)
    if args.smoke:
        painter = Painter(LOOKS["real"], "cuda")

        def picture(batch: dict[str, Tensor]) -> Tensor:
            return eager_picture(batch, painter)

        recipe = Recipe(steps=6, batch=8, test_stacks=12)
        seeds = (0,)
    else:
        picture = picture_maker("real", "cuda")
        recipe = Recipe(steps=STEPS, batch=BATCH, test_stacks=6000)
        seeds = SEEDS
    oracle = {}
    for track in held_out:
        truth = Road(track.arrays["points"], track.arrays["heading"])
        exact_state = decode("ST", track.arrays["ST"], width)
        oracle[track.name] = {
            "route_flag_share": float(impossible(truth.points).mean()),
            "bend_counts": np.bincount(
                bend_class(bend(truth.points)) + 1, minlength=3
            ).tolist(),
            "exact_stock_state": metrics(exact_state, truth),
        }
    (args.out / "oracle.json").write_text(json.dumps(oracle, indent=2) + "\n")

    for seed in seeds:
        for arm in ARMS:
            folder = args.out / f"{arm}_s{seed}"
            if (folder / "run.json").is_file():
                continue
            folder.mkdir(exist_ok=True)
            started = time.monotonic()
            LOG.info("starting %s seed %d", arm, seed)
            model = train(data, picture, arm, seed, recipe)
            save_checkpoint(
                model, folder / "perception.pt", frame_interval_s=FRAME_INTERVAL_S
            )
            by_track, outputs = score(
                model, held_out, arm, width, picture, recipe.batch
            )
            np.savez_compressed(folder / "held_out_outputs.npz", **outputs)
            record = {
                "arm": arm,
                "seed": seed,
                "steps": recipe.steps,
                "batch": recipe.batch,
                "half_width_m": width,
                "seconds": time.monotonic() - started,
                "tracks": by_track,
            }
            pending = folder / "run.pending.json"
            pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            pending.replace(folder / "run.json")
            LOG.info("completed %s in %.1f s", folder, record["seconds"])


if __name__ == "__main__":
    main()
