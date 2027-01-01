"""Three ways: eight networks that read the set "shape", as in the speed step but on all tracks.

The one-piece drivers learn from pictures of all 47 training tracks, so these do too. Pictures,
labels, steps and look are those of ``speed_step_networks``; only no group of tracks is left out.
Design: reports/2026-12-29_three_ways_basic/DESIGN.md.
"""

from __future__ import annotations

from dataclasses import replace
from json import dumps
from pathlib import Path
from time import perf_counter

from deepracer_genesis.perception.model import save_checkpoint
from experiments.configs.speed_step_networks import CORPUS
from experiments.configs.speed_step_networks import HERE
from experiments.configs.speed_step_networks import LABELS
from experiments.configs.speed_step_networks import PARTS
from experiments.configs.speed_step_networks import read_study
from experiments.configs.speed_step_networks import seen_frames
from experiments.perception.real_look.all_values import NETWORK_FILE
from experiments.perception.real_look.all_values import PLAIN
from experiments.perception.real_look.all_values import REPORT_FILE
from experiments.perception.real_look.all_values import Study
from experiments.perception.real_look.all_values import only
from experiments.perception.real_look.all_values import read_sets
from experiments.perception.real_look.all_values import tracks_in
from experiments.perception.real_look.lens_corpus import DT
from experiments.perception.real_look.lens_heads import BATCH
from experiments.perception.real_look.lens_heads import LONG_STEPS
from experiments.perception.real_look.lens_heads import train

OUT = HERE / "logs/three_ways/readers"
VALUES = "shape"
SEEDS = range(8)
FIRST_SEED = 100  # the speed step used 0 to 42


def train_reader(
    study: Study, seed: int, out: Path, device: str, steps: int, layers: dict | None = None
) -> None:
    """Trains one network and saves it; the report comes last.

    Args:
        study: Files of the study, cut to the values of the network.
        seed: Decides the first weights and the order of the pictures.
        out: Its folder.
        device: "cuda", or "cpu" for a small check.
        steps: Training steps.
        layers: Settings of ``PerceptionCNN``, or None for the usual layers.
    """
    out.mkdir(parents=True, exist_ok=True)
    started, data = perf_counter(), seen_frames(study)
    model = train(data, PLAIN, seed, device, steps, BATCH, signs=study.mirror, layers=layers)
    save_checkpoint(model, out / NETWORK_FILE, frame_interval_s=DT)
    report = {
        "values": study.names,
        "never_seen": study.validation,
        "tracks": len(tracks_in(study, PARTS[0], "train")),
        "pictures": sum(len(frames.target) for frames in data),
        "seed": seed,
        "look": PLAIN,
        "steps": steps,
        "batch": BATCH,
        "network": model.arch,
        "wall_s": perf_counter() - started,
    }
    (out / REPORT_FILE).write_text(dumps(report, indent=1))


def main() -> None:
    """Trains the networks that have no report yet."""
    study, _ = read_study(CORPUS, LABELS)
    own = replace(only(study, read_sets(LABELS)[VALUES]), validation=())
    for number in SEEDS:
        folder = OUT / f"{VALUES}_s{number}"
        if not (folder / REPORT_FILE).exists():
            train_reader(own, FIRST_SEED + number, folder, "cuda", LONG_STEPS)
            print(f"finished {folder.name}", flush=True)


if __name__ == "__main__":
    main()
    print("ALL END", flush=True)
