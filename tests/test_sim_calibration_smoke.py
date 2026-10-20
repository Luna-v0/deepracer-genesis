"""End-to-end smoke training (2026-10-17 sim-to-car calibration round): a
camera spec with EVERY new calibration knob ON at once, plus the existing
timing-jitter knobs, trains a few PPO iterations on the GPU (Madrona) without
errors. Small env count, short budget -- this proves the knobs compose and
the sim stays numerically sane together; it is not a training run (see
``examples/camera.py::CameraCarCalibrated`` for the real calibrated spec).

Runs in its own subprocess, exactly like ``test_timing_dr.py``'s digest
check: Genesis's backend is a process-global singleton (one ``gs.init`` per
process, "first call wins" -- ``deepracer_genesis/_gs.py``), so a GPU
(Madrona) build run after another smoke test has already initialized Genesis
on the CPU backend in the same pytest process would fail with
"BatchRenderer requires CUDA backend." A fresh subprocess sidesteps that
ordering dependency entirely.
"""

import math
import os
import subprocess
import sys

import pytest

RATIO_LO, RATIO_HI = 1.0 / 1.7, 1.7

_SCRIPT = r"""
import json, math, sys, tempfile
import torch
from deepracer_genesis.experiment import (
    PPO, AsymmetricCameraPolicy, CameraEnvironment, DomainRandomizationActions,
    DomainRandomizationCamera, DomainRandomizationTrackAppearance, run,
)

RATIO_LO, RATIO_HI = 1.0 / 1.7, 1.7
if not torch.cuda.is_available():
    print("SKIP:no-cuda")
    sys.exit(0)

pipeline = (
    CameraEnvironment(render="madrona", resolution=(160, 120), num_envs=32,
                      frame_stack=2, tracks=("reinvent_base",), random_direction=True)
    >> DomainRandomizationTrackAppearance(strength=0.3)
    >> DomainRandomizationCamera(
        brightness=(0.8, 1.2), blur=0.1,
        camera_mount_height_m=-0.025,                          # sim ~16 cm -> car 13.5 cm
        camera_jitter={"pitch_deg": 2.0, "pos_m": 0.005},
        camera_stall_p=0.1, camera_stall_dur=(1.0, 1.5),        # node-path behaviour
    )
    >> AsymmetricCameraPolicy(actor_keys=("camera",), critic_keys=("camera", "state"))
    >> DomainRandomizationActions(
        steer_noise=0.02, speed_noise=0.05,
        latency_ms=(30.0, 90.0), latency_jitter_ms=15.0, decision_drop=0.05,
        steer_asym_ratio_range=(RATIO_LO, RATIO_HI), steer_asym_trim=0.12,
        steer_asym_symmetric_frac=0.2,
        throttle_scale=0.45, throttle_deadband=0.35,
    )
    >> PPO(minibatches=2)
)
with tempfile.TemporaryDirectory() as root:
    record = run(pipeline, root=root, total_env_steps=32 * 24 * 3,  # 3 PPO iterations
                group="sim_calibration_smoke", variant="all_knobs_on", seed=0)
assert all(math.isfinite(v) for v in record.metrics.values()
           if isinstance(v, float) and not math.isnan(v)), record.metrics
spec = record.spec
assert spec["action_dr"]["steer_asym_ratio_range"] == [RATIO_LO, RATIO_HI]
assert spec["action_dr"]["throttle_scale"] == 0.45
assert spec["obs_dr"]["camera_jitter"]["height_m"] == [-0.025, -0.025]
assert spec["obs_dr"]["image_aug"]["camera_stall_p"] == 0.1
print("METRICS:" + json.dumps(record.metrics))
print("OK")
"""


@pytest.mark.smoke
def test_all_calibration_knobs_on_trains_without_errors():
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True,
        check=False, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env)
    if "SKIP:no-cuda" in proc.stdout:
        pytest.skip("no CUDA device for the Madrona camera smoke train")
    assert proc.returncode == 0, f"smoke train failed:\n{proc.stdout}\n{proc.stderr[-4000:]}"
    assert "OK" in proc.stdout, proc.stdout
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("METRICS:"))
    metrics = __import__("json").loads(line[len("METRICS:"):])
    assert all(math.isfinite(v) for v in metrics.values()
              if isinstance(v, float) and not math.isnan(v))
