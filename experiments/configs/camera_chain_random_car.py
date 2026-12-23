"""Does the policy still drive when its road inputs come from the camera network?"""

from __future__ import annotations

from pathlib import Path

from experiments.camera_chain import NETWORK
from experiments.camera_chain import NOISY
from experiments.camera_chain import TRUE
from experiments.camera_chain import ChainTest
from experiments.camera_chain import Condition
from experiments.camera_chain import gpu_turn
from experiments.camera_chain import run_chain_tests

HELD_OUT = ("Canada_Training", "New_York_Track", "hamption_open", "Aragon", "FS_June2020",
            "2022_august_open", "2022_july_open", "2022_may_open", "2022_may_pro",
            "Singapore", "arctic_open", "caecer_loop")
CAR = "allDRwidedelay"  # every car random, 60-180 ms command delay
OUT = Path("logs/chain/random_car")
GPU_LOCK = Path("/home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock")
CAMERA_RUNS = Path("/home/lunav0/.SecretProjects/wt/s3-cnn/runs/s3")
PARALLEL = 2

# Label of a network -> its training folder. "mixed" saw plain and real-look pictures.
NETWORKS = {"plain": "s3/base", "mixed": "s4mix/mix_long"}
NETWORK_SEEDS = 3


def policy(seed: int) -> Path:
    return Path(f"logs/mindr8/F-cam-noisy_allDRwidedelay_1.0_s{seed}/model.pt")


def network(folder: str, seed: int) -> Path:
    (path,) = (CAMERA_RUNS / folder / f"s{seed}").glob("attempt-*/perception.pt")
    return path


def conditions() -> tuple[Condition, ...]:
    """Lists each policy seed with true, noisy and network inputs."""
    rows = []
    for seed in range(5):
        rows.append(Condition(f"true_p{seed}", policy(seed), TRUE))
        rows.append(Condition(f"noisy_p{seed}", policy(seed), NOISY))
        for label, folder in NETWORKS.items():
            camera = network(folder, seed % NETWORK_SEEDS)
            rows.append(Condition(f"{label}_p{seed}", policy(seed), NETWORK, camera))
    return tuple(rows)


if __name__ == "__main__":
    tests = [ChainTest(track, CAR, conditions(), OUT) for track in HELD_OUT]
    with gpu_turn(GPU_LOCK):
        run_chain_tests(tests, PARALLEL)
