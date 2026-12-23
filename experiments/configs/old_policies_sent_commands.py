"""How much do the trained policies lose when they see the commands they sent, as on the car?"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from experiments.mindr_batch import run_batch
from experiments.mindr_train import MindrRun
from experiments.pure_pursuit import PurePursuit

CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/sent_commands")
PARALLEL = 6
RULE = {1.0: PurePursuit(waypoint=1, gain=1.5), 1.5: PurePursuit(waypoint=1, gain=1.25)}


@dataclass(frozen=True)
class Trained:
    """Five policies per speed cap that were trained with the applied commands.

    Attributes:
        folder: Folder with the runs per speed cap in m/s.
        arm: Input set they were trained with.
        correction_size: Size of their correction to the rule, or None for the whole command.
    """

    folder: dict[float, str]
    arm: str
    correction_size: float | None = None


GROUPS = {
    "whole": Trained({1.0: "mindr14", 1.5: "mindr16"}, "F-cam-noisy"),
    "whole_less_exploration": Trained({1.0: "mindr35", 1.5: "mindr35"}, "F-cam-lasting"),
    "correction_0.5": Trained({1.0: "mindr28", 1.5: "mindr28"}, "F-cam-lasting", 0.5),
    "correction_0.2": Trained({1.0: "mindr32", 1.5: "mindr32"}, "F-cam-lasting", 0.2),
}


def rescored(name: str, group: Trained, speed: float, seed: int) -> MindrRun:
    """Describes one test, without training, of a trained policy with its sent commands.

    Args:
        name: Key in ``GROUPS``; the result's folder.
        group: That entry.
        speed: Speed cap in m/s.
        seed: Training seed, 0 to 4.
    """
    model = Path(f"logs/{group.folder[speed]}/{group.arm}_{CAR}_{speed}_s{seed}/model.pt")
    size = group.correction_size
    rule = {} if size is None else {"base": RULE[speed], "correction_size": size}
    return MindrRun(f"{group.arm}-sent", CAR, seed, OUT / name, speed=speed, load=model,
                    tests=("held_fresh",), true_critic=True, **rule)


RUNS = [
    rescored(name, group, speed, seed)
    for name, group in GROUPS.items()
    for speed in (1.0, 1.5)
    for seed in range(5)
]

if __name__ == "__main__":
    run_batch(RUNS, PARALLEL)
