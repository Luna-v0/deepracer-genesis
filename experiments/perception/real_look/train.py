"""Trains the stock state CNN on one look and one seed, then scores held-out tracks.

``run_pilot.sh`` calls it once per look and seed.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import mse_loss
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from deepracer_genesis.experiment.provenance import capture_provenance
from deepracer_genesis.perception.model import CHANNEL_NAMES
from deepracer_genesis.perception.model import PerceptionCNN
from deepracer_genesis.perception.model import save_checkpoint
from experiments.perception.real_look.corpus import StackSampler
from experiments.perception.real_look.corpus import mirror_half
from experiments.perception.real_look.paint import LOOKS
from experiments.perception.real_look.paint import Painter
from experiments.perception.real_look.paint import through_camera

LOG = logging.getLogger(__name__)
FRAME_INTERVAL_S = 0.07  # the corpus's control period, equal to the car's


@dataclass(frozen=True)
class Recipe:
    """The training budget, identical for every look.

    Attributes:
        steps: Gradient steps; the last weights are kept, nothing is selected.
        batch: Stacks per step.
        lr: Adam learning rate at the start of a cosine decay to zero.
        weight_decay: Adam weight decay.
        test_stacks: Held-out stacks scored per look, the same ones for every run.
    """

    steps: int = 8_000
    batch: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    test_stacks: int = 6_000


def picture_maker(look: str, device: str) -> Callable[[dict[str, Tensor]], Tensor]:
    """Returns a function from a batch of part maps to network input.

    Compiling fuses the many small colour steps, six times faster on the GPU.

    Args:
        look: A key of ``LOOKS``.
        device: Where to compute.
    """
    painter = Painter(LOOKS[look], device)

    @torch.compile(disable=device == "cpu")
    def draw(code: Tensor, size: Tensor, pose: Tensor) -> Tensor:
        return through_camera(painter(code, size, pose))

    @torch.no_grad()
    def make(data: dict[str, Tensor]) -> Tensor:
        return draw(data["code"], data["size"], data["pose"])

    return make


def held_out_error(
    net: PerceptionCNN, corpus: StackSampler, look: str, count: int, device: str
) -> dict[str, float]:
    """Returns the mean absolute error per channel, in network units.

    Args:
        net: The trained network.
        corpus: Stacks from tracks that were not trained on.
        look: Which look to paint them in.
        count: Number of stacks; the draw and the colours are fixed.
        device: Where to compute.
    """
    picks = np.random.default_rng(0).permutation(len(corpus))[:count]
    torch.manual_seed(0)
    picture, errors = picture_maker(look, device), []
    for chunk in np.array_split(picks, max(1, count // 250)):
        data = corpus.batch(chunk, device)
        with torch.no_grad():
            errors.append((net(picture(data)) - data["target"]).abs().cpu())
    mean = torch.cat(errors).mean(0).tolist()
    return dict(zip(CHANNEL_NAMES, mean, strict=True))


def train(corpus: StackSampler, look: str, seed: int, recipe: Recipe, device: str):
    """Trains one network and returns it.

    Args:
        corpus: Training stacks.
        look: A key of ``LOOKS``.
        seed: Seeds the weights, the stack order and every colour drawn.
        recipe: The training budget.
        device: Where to compute.
    """
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    picture = picture_maker(look, device)
    net = PerceptionCNN().to(device)
    optimiser = Adam(net.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    schedule = CosineAnnealingLR(optimiser, T_max=recipe.steps)
    begun, running = time.perf_counter(), 0.0
    for step in range(1, recipe.steps + 1):
        data = corpus.batch(order.integers(len(corpus), size=recipe.batch), device)
        image, target = mirror_half(picture(data), data["target"])
        loss = mse_loss(net(image), target)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        running += loss.detach()
        if step % 500 == 0:
            rate = step / (time.perf_counter() - begun)
            LOG.info("step %d loss %.5f %.0f steps/s", step, running / 500, rate)
            running = 0.0
    return net


def main() -> None:
    """Trains, scores and saves one run."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--look", choices=LOOKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=Recipe.steps)
    args = parser.parse_args()
    recipe = Recipe(steps=args.steps)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    provenance = capture_provenance()

    training = StackSampler(args.corpus / "train")
    held_out = StackSampler(args.corpus / "held-out")
    begun = time.perf_counter()
    net = train(training, args.look, args.seed, recipe, device).eval()
    folder = args.out / f"{args.look}_s{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    save_checkpoint(net, folder / "perception.pt", frame_interval_s=FRAME_INTERVAL_S)
    record = {
        "look": args.look,
        "paints": asdict(LOOKS[args.look]),
        "seed": args.seed,
        "recipe": asdict(recipe),
        "seconds": round(time.perf_counter() - begun),
        "train_tracks": training.tracks,
        "train_stacks": len(training),
        "held_out_tracks": held_out.tracks,
        "held_out_error": {
            look: held_out_error(net, held_out, look, recipe.test_stacks, device)
            for look in ("standard", "real")
        },
        "provenance": provenance,
    }
    (folder / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    LOG.info("done %s", folder)


if __name__ == "__main__":
    main()
