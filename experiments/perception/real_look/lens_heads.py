"""Train and score matched W4, lateral and heading camera heads."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Callable
from collections.abc import Sequence
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, interpolate, mse_loss, pixel_unshuffle
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from deepracer_genesis.perception.model import PerceptionCNN, save_checkpoint
from deepracer_genesis.randomization.image_aug import apply_image_aug
from experiments.campaign.jobs import write_record
from experiments.campaign.s3_queue import completed, corpus_name
from experiments.perception.real_look.colour_quantization import (
    COLOUR_ARMS,
    preprocess_colour,
)
from experiments.perception.real_look.dash_score import DASH_FILE
from experiments.perception.real_look.dash_score import score_dashes
from experiments.perception.real_look.lens_corpus import DT, ROOT, policy_split
from experiments.perception.real_look.lens_motion import MOTION, POSES, SPEED_SCALE, TURN_SCALE
from experiments.perception.real_look.lens_paint import LOOK_ARMS, MIXED, PARTS, dress
from experiments.perception.real_look.lens_paint import dress_with_map
from experiments.perception.real_look.train import Recipe
from experiments.perception.real_look.unet_front import FRONT_FILE
from experiments.perception.real_look.unet_front import MAP_WEIGHT
from experiments.perception.real_look.unet_front import UNetFront
from experiments.perception.real_look.unet_front import save_front
from experiments.perception.real_look.waypoint_geometry import (
    WAYPOINT_SCALE_M,
    Road,
    bend,
    bend_class,
    metrics,
)
from experiments.perception.real_look.waypoint_real import BEND_REPORT, SIGN, read_bends

ARMS = (
    "base",
    "base_long",  # plain look with the training length of mix_long
    "low",
    "high",
    "strip",
    "low_sharp",
    "high_sharp",
    "low_sharp_long",
    "high_sharp_long",
    "low_sharp_longest",
    "paint",
    "lens",
    "mount",
    "sensor",
    "floor",
    "partmap",
    *COLOUR_ARMS,
    "alldr",
    "alldr_geo",
    *LOOK_ARMS,
)
# A U-Net makes a part map and a small head reads only that map; trained like wide_long.
UNET_ARMS = ("unet_map", "unet_joint")
# Trained on part codes, scored on plain frames.
PAINTED = ("border", "real", "mix", "real_long", "mix_long", "speed_long", "edge_long", "wide_long",
           "mix_longest", "wide_longest", "narrow_long", "narrow_longest", *UNET_ARMS)
# Also predicts speed and turn rate.
MOTION_ARMS = ("speed_long",)
# Corpora that an arm trains on; the others use "base" only.
EXTRA_PARTS = {
    "speed_long": ("base", "slow"),
    "edge_long": ("base", "edge"),
    "wide_long": ("base", "lens", "mount"),
    "wide_longest": ("base", "lens", "mount"),
    "narrow_long": ("base", "lens", "mount"),
    "narrow_longest": ("base", "lens", "mount"),
    "unet_map": ("base", "lens", "mount"),
    "unet_joint": ("base", "lens", "mount"),
}
# As wide_long and wide_longest, but half of each batch shows roads as narrow as the real
# mat (0.35 m from the middle to a line; these training tracks have 0.30 to 0.38 m).
NARROW_ARMS = ("narrow_long", "narrow_longest")
NARROW_TRACKS = (
    "2024_reinvent_champ_cw",
    "AWS_track",
    "Bowtie_track",
    "China_track",
    "H_track",
    "Mexico_track",
    "Tokyo_Training_track",
    "Virtual_May19_Train_track",
)
# Arms whose pictures, also of the held-out tracks, were drawn at twice the size.
SHARP_ARMS = (
    "low_sharp", "high_sharp", "low_sharp_long", "high_sharp_long", "low_sharp_longest"
)
HIGH_ARMS = ("high", "high_sharp", "high_sharp_long")  # 320x240 instead of 160x120
TRAIN_ONLY_PARTS = ("lens", "mount")  # these have no pictures of the held-out tracks
BATCH = 128
STEPS = 5000
LONG_STEPS = 15_000
LONGEST_STEPS = 45_000
STRIP_ROWS = slice(47, 71)
MIRROR = (1, -1) * 4 + (-1, -1)
MIRROR_MOTION = (1, -1)
SENSOR = {"blur": 1.25, "brightness": (0.75, 1.25), "noise": 0.025}
MIX_GEOMETRIES = ("base", "lens", "mount")


class Frames:
    """Read bounded stacks through memory-mapped, deduplicated RGB frames."""

    def __init__(
        self, path: Path, arm: str, geometry: str = "base", *, motion: bool = False
    ) -> None:
        self.name = path.name
        self.geometry = geometry
        self.lookup = np.load(path / "lookup.npy", mmap_mode="r")
        self.target = np.load(path / "target.npy", mmap_mode="r")
        self.pose = None
        if motion:
            self.target = np.hstack((self.target, np.load(path / MOTION)))
            self.pose = np.load(path / POSES)
        source = "native.npy" if arm in (*HIGH_ARMS, "strip") else "low.npy"
        self.rgb = np.load(
            path / (PARTS if arm in PAINTED else source), mmap_mode="r"
        )
        self.plain = (
            np.load(path / "low.npy", mmap_mode="r") if arm in MIXED else None
        )
        self.strip = arm == "strip"
        self.low = np.load(path / "low.npy", mmap_mode="r") if self.strip else None

    def batch(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        ids = self.lookup[rows]
        if self.plain is not None:
            return np.concatenate((self.plain[ids], self.rgb[ids]), -1), None
        if self.low is None:
            return self.rgb[ids], None
        start, stop = STRIP_ROWS.start * 2, STRIP_ROWS.stop * 2
        return self.low[ids], self.rgb[ids, start:stop]


def pack(rgb: Tensor, strip: Tensor | None = None) -> Tensor:
    """Stack RGB frames and preserve every native pixel in the far strip."""
    batch, frames, channels, height, width = rgb.shape
    if strip is not None:
        detail = pixel_unshuffle(strip.flatten(0, 1), 2)
        detail = detail.reshape(batch, frames, channels * 4, -1, width)
        extra = rgb.new_zeros((batch, frames, channels * 4, height, width))
        extra[..., STRIP_ROWS, :] = detail
        rgb = torch.cat((rgb, extra), dim=2)
    return rgb.flatten(1, 2)


def part_labels(rgb: Tensor) -> Tensor:
    """Recover road, dashes, outside and sky from the flat nominal image."""
    red, green, blue = rgb.unbind(-3)
    row = torch.arange(rgb.shape[-2], device=rgb.device)[:, None]
    road = (blue >= red * 0.92) & (red > 0.10) & (red < 0.67) & (green < 0.70)
    dash = (red > 0.44) & (red > 1.23 * blue) & (green > 1.12 * blue)
    parts = torch.full_like(red, 3, dtype=torch.long)
    parts.masked_fill_(row < rgb.shape[-2] * 0.26, 0)
    parts.masked_fill_(road, 1)
    parts.masked_fill_(dash, 2)
    return parts


def _floor(rgb: Tensor, parts: Tensor) -> Tensor:
    batch = len(rgb)
    blobs = torch.rand((batch, 1, 8, 12), device=rgb.device)
    blobs = interpolate(blobs, rgb.shape[-2:], mode="bilinear", align_corners=False)
    grain = torch.rand_like(blobs)
    gain = 0.65 + 0.65 * blobs + 0.08 * grain
    shine = 0.14 * blobs.pow(3)
    floor = rgb * gain[:, None] + shine[:, None]
    return torch.where((parts == 1).unsqueeze(2), floor.clamp(0, 1), rgb)


def _paint(rgb: Tensor, parts: Tensor) -> Tensor:
    # Paint a single palette per stack, keeping brightness boundaries and
    # the underlying antialiased geometry in the original frame.
    batch = len(rgb)
    palette = (torch.rand((batch, 4, 3), device=rgb.device) - 0.5) * 0.60
    indices = torch.arange(batch, device=rgb.device)[:, None, None, None]
    tint = palette[indices, parts].movedim(-1, 2)
    return (rgb * (1 + tint) + tint * 0.18).clamp(0, 1)


def appearance(rgb: Tensor, arm: str) -> tuple[Tensor, Tensor | None]:
    """Apply the training appearance effects using parts from the clean input."""
    if arm in ("alldr", "alldr_geo"):
        parts = part_labels(rgb)
        return apply_image_aug(_floor(_paint(rgb, parts), parts), SENSOR), None
    if arm == "sensor":
        return apply_image_aug(rgb, SENSOR), None
    if arm == "floor":
        return _floor(rgb, part_labels(rgb)), None
    if arm in ("paint", "partmap"):
        parts = part_labels(rgb)
        return _paint(rgb, parts), parts[:, -1]
    return rgb, None


class PartMapCNN(PerceptionCNN):
    """Share the waypoint trunk with a compact four-class overlay head."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.part_head = nn.Conv2d(self.arch["channels"][1], 4, kernel_size=1)

    def predict_parts(self, x: Tensor) -> tuple[Tensor, Tensor]:
        shallow = self.features[:4](x)
        parts = self.part_head(shallow)
        return self.head(self.features[4:](shallow)), parts


def _input(
    rgb: np.ndarray,
    detail: np.ndarray | None,
    device: str,
    arm: str,
    flip: Tensor | None = None,
    *,
    training: bool = False,
    pose: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    images = torch.as_tensor(rgb, device=device).movedim(-1, 2).float() / 255
    strip = None
    if detail is not None:
        strip = torch.as_tensor(detail, device=device).movedim(-1, 2).float() / 255
    if flip is not None:
        mask = flip[:, None, None, None, None]
        images = torch.where(mask, images.flip(-1), images)
        if strip is not None:
            strip = torch.where(mask, strip.flip(-1), strip)
        if pose is not None:  # the mirrored car drives the mirrored path
            mirrored = pose * pose.new_tensor((1, -1, -1, 1))
            pose = torch.where(flip[:, None, None], mirrored, pose)
    if training and arm in LOOK_ARMS:
        if arm in PAINTED:  # undo the colour scale: these channels are part codes
            codes = (images[:, :, -2:] * 255).round()
            images = torch.cat((images[:, :, :-2], codes), 2)
        classes = None
        if arm in UNET_ARMS:
            images, classes = dress_with_map(images, arm, pose)
        else:
            images = dress(images, arm, pose)
        return images.contiguous(memory_format=torch.channels_last), classes
    images = preprocess_colour(images, arm)
    images, parts = appearance(images, arm) if training else (images, None)
    return pack(images, strip).contiguous(memory_format=torch.channels_last), parts


def _corpus(
    arm: str, geometry: str, group: str, tracks: Sequence[str], *, motion: bool = False
) -> dict[str, Frames]:
    paths = {
        track: completed(ROOT, corpus_name(geometry, group, track), "corpus.json")
        for track in tracks
    }
    missing = [track for track, path in paths.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Incomplete {geometry}/{group} corpus: {missing}")
    return {
        track: Frames(path, arm, geometry, motion=motion)
        for track, path in paths.items()
        if path is not None
    }


def _data(arm: str, group: str) -> dict[str, Frames]:
    tracks = policy_split()[group]
    if arm == "alldr_geo" and group == "train":
        return {
            f"{geometry}/{track}": data
            for geometry in MIX_GEOMETRIES
            for track, data in _corpus(arm, geometry, group, tracks).items()
        }
    if arm in EXTRA_PARTS:
        motion = arm in MOTION_ARMS
        look = arm if group == "train" else "base"
        skipped = () if group == "train" else TRAIN_ONLY_PARTS
        return {
            f"{part}/{track}": data
            for part in EXTRA_PARTS[arm]
            if part not in skipped
            for track, data in _corpus(look, part, group, tracks, motion=motion).items()
        }
    if arm in SHARP_ARMS:
        return _corpus(arm, "sharp", group, tracks)
    geometry = arm if group == "train" and arm in ("lens", "mount") else "base"
    if group != "train" and arm in PAINTED:
        arm = "base"
    return _corpus(arm, geometry, group, tracks)


def mixed_picks(
    order: np.random.Generator,
    bounds: np.ndarray,
    batch: int,
    step: int,
) -> np.ndarray:
    """Sample thirds from base, lens and mount, rotating the extra samples."""
    count, remainder = divmod(batch, len(MIX_GEOMETRIES))
    return np.concatenate(
        [
            order.integers(
                low,
                high,
                size=count + ((index - step) % len(MIX_GEOMETRIES) < remainder),
            )
            for index, (low, high) in enumerate(pairwise(bounds))
        ]
    )


def is_narrow(names: Sequence[str]) -> np.ndarray:
    """Tells which data sets, named ``part/track``, show a road as narrow as the real one."""
    return np.array([name.split("/")[-1] in NARROW_TRACKS for name in names])


def narrow_and_other_rows(ends: np.ndarray, narrow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Splits the rows of all data sets into those of narrow roads and the others.

    Args:
        ends: Row after the last one of every data set, all sets in a row.
        narrow: For every data set, whether its road is narrow.
    """
    is_narrow_row = np.repeat(narrow, np.diff(ends, prepend=0))
    return np.flatnonzero(is_narrow_row), np.flatnonzero(~is_narrow_row)


def equal_picks(order: np.random.Generator, pools: Sequence[np.ndarray], batch: int) -> np.ndarray:
    """Draws the same number of rows from every pool, ``batch`` in total."""
    return np.concatenate([order.choice(pool, batch // len(pools)) for pool in pools])


def _batch(
    data: Sequence[Frames], picks: np.ndarray, ends: np.ndarray, arm: str
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    tracks = np.searchsorted(ends, picks, side="right")
    frames, details, targets, poses = [], [], [], []
    for track in np.unique(tracks):
        selected = data[track]
        rows = picks[tracks == track] - (ends[track - 1] if track > 0 else 0)
        rgb, strip = selected.batch(rows)
        frames.append(rgb)
        targets.append(selected.target[rows])
        if strip is not None:
            details.append(strip)
        if selected.pose is not None:
            poses.append(selected.pose[rows])
    return (
        np.concatenate(frames),
        np.concatenate(details) if arm == "strip" else None,
        np.concatenate(targets),
        np.concatenate(poses) if poses else None,
    )


def decode(target: np.ndarray) -> Road:
    """Decode directly predicted points and car-relative road heading."""
    return Road(
        target[:, :8].reshape(-1, 4, 2) * WAYPOINT_SCALE_M, -target[:, 9] * np.pi
    )


def _no_note() -> str:
    return ""


def training_loss(
    model: nn.Module, image: Tensor, target: Tensor, parts: Tensor | None
) -> tuple[Tensor, Callable[[], str]]:
    """Computes the loss of one batch and a maker of the extra log text.

    Args:
        model: The network that is being trained.
        image: ``(B, C, H, W)`` network input.
        target: ``(B, N)`` road values to predict.
        parts: ``(B, H, W)`` true classes for the networks that make a map, else None.
    """
    if isinstance(model, UNetFront):
        predicted, logits = model.predict_map(image)
        map_loss = cross_entropy(logits, parts)
        road_loss = mse_loss(predicted, target)

        def note() -> str:
            right = (logits.argmax(1) == parts).float().mean()
            return (
                f" road={float(road_loss.detach()):.5f}"
                f" map={float(map_loss.detach()):.4f} map_right={float(right):.4f}"
            )

        return road_loss + MAP_WEIGHT * map_loss, note
    if isinstance(model, PartMapCNN):
        predicted, mask = model.predict_parts(image)
        truth = interpolate(parts[:, None].float(), mask.shape[-2:], mode="nearest")
        map_loss = cross_entropy(mask, truth[:, 0].long())
        return mse_loss(predicted, target) + 0.1 * map_loss, _no_note
    return mse_loss(model(image), target), _no_note


def train(
    data: Sequence[Frames],
    arm: str,
    seed: int,
    device: str,
    steps: int,
    batch_size: int,
    narrow: np.ndarray | None = None,
    signs: Sequence[int] = (*MIRROR, *MIRROR_MOTION),
    layers: dict | None = None,
    rate: float | None = None,
) -> PerceptionCNN:
    """Fit the pilot CNN recipe with a matched order of sampled stacks.

    ``narrow`` marks the data sets that fill half of each batch, or is None.
    ``signs`` tells for every output whether it changes its sign in a mirror (-1) or not (1).
    ``layers`` holds settings of ``PerceptionCNN``; None gives the usual layers.
    ``rate`` is the learning rate at the start; None gives the usual one.
    """
    torch.manual_seed(seed)
    order = np.random.default_rng(seed + 123)
    ends = np.cumsum([len(track.target) for track in data])
    pools = None if narrow is None else narrow_and_other_rows(ends, narrow)
    bounds = None
    if arm == "alldr_geo":
        geometry = np.array([track.geometry for track in data])
        boundaries = np.r_[geometry[:-1] != geometry[1:], True]
        if tuple(geometry[boundaries]) != MIX_GEOMETRIES:
            raise ValueError("alldr_geo requires data grouped by base, lens and mount")
        bounds = np.r_[0, ends[boundaries]]
    in_channels = 60 if arm == "strip" else 12
    input_hw = (240, 320) if arm in HIGH_ARMS else (120, 160)
    outputs = data[0].target.shape[1]
    if arm in UNET_ARMS:
        network = UNetFront(head_trains_unet=arm == "unet_joint", n_targets=outputs)
    else:
        kind = PartMapCNN if arm == "partmap" else PerceptionCNN
        network = kind(
            in_channels=in_channels, input_hw=input_hw, n_targets=outputs, **(layers or {})
        )
    model = network.to(device=device, memory_format=torch.channels_last)
    recipe = Recipe()
    optimizer = Adam(
        model.parameters(),
        lr=rate or recipe.lr,
        weight_decay=recipe.weight_decay,
        fused=device == "cuda",
    )
    schedule = CosineAnnealingLR(optimizer, T_max=steps)
    torch.manual_seed(seed + 456)
    flips = torch.Generator(device=device).manual_seed(seed + 789)
    signs = torch.tensor(signs[:outputs], device=device)
    start = perf_counter()
    for i in range(steps):
        if pools is not None:
            picks = equal_picks(order, pools, batch_size)
        elif bounds is not None:
            picks = mixed_picks(order, bounds, batch_size, i)
        else:
            picks = order.integers(int(ends[-1]), size=batch_size)
        rgb, strip, values, path = _batch(data, picks, ends, arm)
        pose = None if path is None else torch.as_tensor(path, device=device)
        flip = torch.rand(batch_size, device=device, generator=flips) < 0.5
        image, parts = _input(rgb, strip, device, arm, flip, training=True, pose=pose)
        target = torch.as_tensor(values, device=device)
        target = torch.where(flip[:, None], target * signs, target)
        optimizer.zero_grad(set_to_none=True)
        loss, note = training_loss(model, image, target, parts)
        loss.backward()
        optimizer.step()
        schedule.step()
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == steps:
            value = float(loss.detach())
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite loss at step {i + 1}")
            print(
                f"step {i + 1}/{steps} loss={value:.5f}{note()} "
                f"wall={perf_counter() - start:.2f}s",
                flush=True,
            )
    return model.eval()


@torch.inference_mode()
def evaluate(
    model: PerceptionCNN,
    data: dict[str, Frames],
    device: str,
    out: Path,
    *,
    arm: str = "base",
) -> dict:
    """Score the same clean held-out tracks for every training arm."""
    scores = {}
    for name, track in data.items():
        predicted = []
        for rows in np.array_split(
            np.arange(len(track.target)), int(np.ceil(len(track.target) / 64))
        ):
            rgb, strip = track.batch(rows)
            image, _ = _input(rgb, strip, device, arm)
            predicted.append(model(image).cpu().numpy())
        values = np.concatenate(predicted)
        truth = np.asarray(track.target)
        scores[name] = metrics(decode(values), decode(truth))
        scores[name]["lateral_mae_half_widths"] = float(
            abs(values[:, 8] - truth[:, 8]).mean()
        )
        if truth.shape[1] > 10:
            gap = abs(values[:, 10:] - truth[:, 10:]).mean(0)
            scores[name]["speed_mae_mps"] = float(gap[0] * SPEED_SCALE)
            scores[name]["turn_mae_radps"] = float(gap[1] * TURN_SCALE)
        label = name.replace("/", "-")
        np.savez(out / f"predictions-{label}.npz", prediction=values, target=truth)
    return scores


def _bend_source():
    spec = spec_from_file_location("s3_bend_source", BEND_REPORT / "common.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load bend report from {BEND_REPORT}")
    common = module_from_spec(spec)
    spec.loader.exec_module(common)
    return common


def real_inputs(common, arm: str, device: str) -> tuple[list[dict], list[dict], Tensor]:
    """Load the original bend frames using the arm's evaluation preprocessing."""
    if arm not in (*HIGH_ARMS, "strip"):
        rows, missing, stacks = read_bends(common)
        image = torch.as_tensor(stacks, device=device)
        if arm in COLOUR_ARMS:
            image = pack(preprocess_colour(image.unflatten(1, (4, 3)), arm))
    else:
        from cv2 import COLOR_BGR2RGB, INTER_AREA, cvtColor, resize

        rows, missing, images, strips = [], [], [], []
        for row in common.labels():
            if row["bend_far"] not in SIGN:
                continue
            frames = common.real_frames(row["run"], int(row["frame"]))
            if any(frame is None for frame in frames):
                missing.append(row)
                continue
            rows.append(row)
            high = np.stack(
                [
                    cvtColor(
                        resize(frame, (320, 240), interpolation=INTER_AREA),
                        COLOR_BGR2RGB,
                    )
                    for frame in frames
                ]
            )
            if arm in HIGH_ARMS:
                images.append(high)
            else:
                images.append(
                    np.stack(
                        [
                            cvtColor(
                                resize(frame, (160, 120), interpolation=INTER_AREA),
                                COLOR_BGR2RGB,
                            )
                            for frame in frames
                        ]
                    )
                )
                strips.append(high[:, STRIP_ROWS.start * 2 : STRIP_ROWS.stop * 2])
        image, _ = _input(
            np.stack(images), np.stack(strips) if strips else None, device, "base"
        )
    return rows, missing, image


@torch.inference_mode()
def real_bends(model: PerceptionCNN, arm: str, device: str) -> dict:
    """Score the fixed 39 original real images with the pilot's bend convention."""
    rows, missing, image = real_inputs(_bend_source(), arm, device)
    prediction = model(image).cpu().numpy()
    turns = bend_class(bend(decode(prediction).points))
    expected = np.asarray([SIGN[row["bend_far"]] for row in rows])
    return {
        "correct": int(np.sum(turns == expected)),
        "total": len(rows),
        "missing": missing,
        "predicted_bends": turns.tolist(),
        "rows": rows,
    }


def _macro(scores: dict[str, dict]) -> dict[str, float]:
    """Averages every metric over the tracks that have it."""
    names = {key for row in scores.values() for key in row}
    found = {key: [row[key] for row in scores.values() if row.get(key) is not None] for key in names}
    return {key: float(np.mean(values)) for key, values in found.items() if values}


def training_steps(arm: str) -> int:
    """Reads the training length from the ending of the arm's name."""
    if arm in UNET_ARMS:  # as wide_long, the recipe they are compared with
        return LONG_STEPS
    if arm.endswith("_longest"):
        return LONGEST_STEPS
    return LONG_STEPS if arm.endswith("_long") else STEPS


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", type=Path, nargs=2, metavar=("TRAIN", "HELD_OUT"))
    args = parser.parse_args()
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        device, steps, batch = "cpu", 2, 4
        data, held = (
            {path.name: Frames(path, look, motion=args.arm in MOTION_ARMS)}
            for path, look in zip(
                args.smoke, (args.arm, "base" if args.arm in PAINTED else args.arm), strict=True
            )
        )
    else:
        steps = training_steps(args.arm)
        device, batch = "cuda", BATCH
        data, held = (_data(args.arm, group) for group in ("train", "held-out"))
    narrow = is_narrow(tuple(data)) if args.arm in NARROW_ARMS and not args.smoke else None
    model = train(list(data.values()), args.arm, args.seed, device, steps, batch, narrow)
    if isinstance(model, PartMapCNN):
        torch.save(
            {
                "arch": model.arch,
                "state_dict": model.state_dict(),
                "frame_interval_s": DT,
            },
            args.out / "partmap.pt",
        )
        base = PerceptionCNN(**model.arch)
        base.load_state_dict(
            {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith("part_head.")
            }
        )
        save_checkpoint(base, args.out / "perception.pt", frame_interval_s=DT)
    elif isinstance(model, UNetFront):
        save_front(model, args.out / FRONT_FILE, frame_interval_s=DT)
    else:
        save_checkpoint(
            model,
            args.out / "perception.pt",
            frame_interval_s=DT,
            input_transform=args.arm if args.arm in COLOUR_ARMS else None,
        )
    scores = evaluate(model, held, device, args.out, arm=args.arm)
    macro = _macro(scores)
    parts = sorted({name.split("/")[0] for name in scores if "/" in name})
    report = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": steps,
        "batch": batch,
        "held_out": scores,
        "macro": macro,
        "macro_by_part": {
            part: _macro({k: v for k, v in scores.items() if k.startswith(part)})
            for part in parts
        },
        "train_tracks": list(data),
        "target_order": [
            f"waypoint_{i}_{xy}/2m" for i in range(1, 5) for xy in ("forward", "left")
        ]
        + ["lateral/half_width", "heading_error/pi"]
        + (["speed/2mps", "turn/3radps"] if args.arm in MOTION_ARMS else []),
        "wall_s": perf_counter() - started,
    }
    if not args.smoke:
        try:
            report["real_bends"] = real_bends(model, args.arm, device)
        except (FileNotFoundError, ImportError, ValueError) as error:
            report["real_bend_error"] = str(error)
        if args.arm in UNET_ARMS:
            try:
                report["real_dashes"] = score_dashes(model, device, args.out / DASH_FILE)
            except (FileNotFoundError, ImportError, ValueError) as error:
                report["real_dash_error"] = str(error)
    if args.arm in COLOUR_ARMS:
        report["input_transform"] = args.arm
    if args.arm == "alldr_geo":
        report["train_geometries"] = MIX_GEOMETRIES
    write_record(args.out / "metrics.json", report)
    print(report["macro_by_part"] or macro, flush=True)


if __name__ == "__main__":
    main()
