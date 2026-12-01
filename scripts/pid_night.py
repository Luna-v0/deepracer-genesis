"""Overnight PID campaign: train under calibration error, cycle train -> evals.

The question is not "does the loop help in a perfectly calibrated sim" (it
cannot — there is nothing to correct there) but "does a policy trained *with*
the loop, on cars whose throttle scale, deadband and steering trim are wrong,
end up better across that population than one trained without it".

Arms (feature front, 1024 envs):

* ``calib_raw``      — calibration DR on, no output controller
* ``calib_pid``      — calibration DR on, output controller on (default gains)
* ``calib_pid_soft`` — same, gains halved (the A/B suggested the defaults were hot)

Each arm runs ``SEEDS`` seeds. After the first cycle the best arm is extended
with another ``EXTEND_STEPS`` and re-evaluated, so the campaign ends with the
best model it found rather than the best first guess.

Run::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      env -u PYTHONPATH .venv/bin/python scripts/pid_night.py
"""

from __future__ import annotations

import glob
import json
import os
import traceback

from deepracer_genesis.envs.features import SelectFeatures
from deepracer_genesis.experiment import (
    DomainRandomizationActions,
    Evaluation,
    Experiment,
    FeatureEnvironment,
    OutputControl,
    VectorPolicy,
)
from deepracer_genesis.randomization.spaces import FloatRange

FULL = ("v_forward", "v_lateral", "yaw_rate", "lateral", "heading",
        "last_action", "lookahead_xy")

STEPS = int(os.environ.get("PID_STEPS", 6_000_000))
EXTEND_STEPS = int(os.environ.get("PID_EXTEND_STEPS", 6_000_000))
SEEDS = int(os.environ.get("PID_SEEDS", 3))
GROUP = "pid_night"
LOG = "runs/%s/campaign.jsonl" % GROUP

#: Calibration error a real car can carry: the node's stock scale, a deadband
#: that stops the car below ~1.45 m/s, and the ~1.5x left/right pull measured
#: on the EVO.
CALIB = dict(
    throttle_scale=0.45,
    throttle_deadband=0.35,
    steer_asym_ratio_range=(1.0 / 1.5, 1.5),
    steer_asym_trim=0.12,
    latency_ms=(30.0, 90.0),
)

PID = dict(
    steer={"kp": 0.8, "ki": 0.6, "kd": 0.2, "i_clamp": 0.35, "ff_gain": 1.0},
    speed={"kp": 0.6, "ki": 0.4, "kd": 0.0, "i_clamp": 1.0,
           "rate_mps2": 4.0, "deadband_margin": 0.01},
)

PID_SOFT = dict(
    steer={"kp": 0.4, "ki": 0.3, "kd": 0.1, "i_clamp": 0.35, "ff_gain": 1.0},
    speed={"kp": 0.3, "ki": 0.2, "kd": 0.0, "i_clamp": 1.0,
           "rate_mps2": 4.0, "deadband_margin": 0.01},
)

ARMS = {
    "calib_raw": None,
    "calib_pid": PID,
    "calib_pid_soft": PID_SOFT,
}


class Arm(Experiment):
    """One arm of the campaign; attributes are set per run below."""

    total_env_steps = STEPS
    eval_every_steps = 1_500_000
    group = GROUP
    variant = "unset"
    seed = 0

    def pipeline(self):
        """Build the calibrate-and-train pipeline for this arm.

        Returns:
            The stage chain for this variant.
        """
        stages = (
            FeatureEnvironment(num_envs=1024, feature_set=SelectFeatures,
                               feature_params={"features": FULL})
            >> DomainRandomizationActions(**CALIB)
        )
        loop = ARMS[self.variant]
        if loop is not None:
            stages = stages >> OutputControl(steer=loop["steer"],
                                             speed=loop["speed"])
        return (stages >> VectorPolicy(keys=("state",)) >> Evaluation())


def _log(record):
    """Append one campaign record to the JSONL log.

    Args:
        record: Dictionary describing the run and its outcome.
    """
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _completion(record_path):
    """Read the pooled completion from an eval record.

    Args:
        record_path: Path to ``eval_record.json``.

    Returns:
        The completion rate, or None when it is missing.
    """
    try:
        data = json.load(open(record_path))
    except (OSError, ValueError):
        return None
    for key in ("completion_rate", "completion"):
        if isinstance(data.get(key), (int, float)):
            return float(data[key])
    metrics = data.get("metrics") or {}
    if isinstance(metrics.get("completion_rate"), (int, float)):
        return float(metrics["completion_rate"])
    final = data.get("final") or {}
    if isinstance(final.get("completion_rate"), (int, float)):
        return float(final["completion_rate"])
    return None


def run_one(variant, seed, steps):
    """Train one arm/seed and record its eval outcome.

    Args:
        variant: Arm name (a key of ``ARMS``).
        seed: Seed for this run.
        steps: Total environment steps.

    Returns:
        The campaign record, or None when the run raised.
    """
    Arm.variant = variant
    Arm.seed = seed
    Arm.total_env_steps = steps
    try:
        Arm().run()
    except Exception:
        _log({"variant": variant, "seed": seed, "steps": steps,
              "status": "error", "error": traceback.format_exc()[-2000:]})
        return None
    pattern = "runs/%s/%s-*" % (GROUP, variant)
    dirs = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not dirs:
        _log({"variant": variant, "seed": seed, "steps": steps,
              "status": "no_run_dir"})
        return None
    run_dir = dirs[-1]
    record = {"variant": variant, "seed": seed, "steps": steps,
              "run_dir": run_dir, "status": "ok"}
    for candidate in sorted(glob.glob(run_dir + "/**/eval_record.json",
                                      recursive=True)):
        completion = _completion(candidate)
        if completion is not None:
            record["completion"] = completion
            record["eval_record"] = candidate
    _log(record)
    return record


def main():
    """Run the campaign: all arms, then extend the best one twice."""
    results = []
    for variant in ARMS:
        for seed in range(SEEDS):
            record = run_one(variant, seed, STEPS)
            if record:
                results.append(record)
                print(record)
    scored = [r for r in results if r.get("completion") is not None]
    if not scored:
        print("no arm produced a completion; stopping")
        return
    by_arm = {}
    for record in scored:
        by_arm.setdefault(record["variant"], []).append(record["completion"])
    ranking = sorted(by_arm.items(),
                     key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True)
    print("ranking:", [(name, round(sum(v) / len(v), 4))
                       for name, v in ranking])
    best = ranking[0][0]
    for round_index in range(2):
        for seed in range(SEEDS):
            record = run_one(best, seed, EXTEND_STEPS)
            if record:
                print("extend", round_index, record)
    print("campaign done; best arm:", best)


if __name__ == "__main__":
    main()
