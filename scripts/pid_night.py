"""Overnight PID campaign and integral-memory sweep runner.

Supports the original calibration-error campaign (default) and the five-arm
PID integral-memory sweep plus raw baseline (``--sweep``), writing results and
``report.md`` under ``runs/pid_integral_sweep/``.

Run::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      python scripts/pid_night.py --sweep
"""

import argparse
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from deepracer_genesis.envs.features import SelectFeatures
from deepracer_genesis.experiment import (
    DomainRandomizationActions,
    Evaluation,
    Experiment,
    FeatureEnvironment,
    OutputControl,
    VectorPolicy,
)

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

SWEEP_GROUP = "pid_integral_sweep"
SWEEP_ROOT = os.path.join("runs", SWEEP_GROUP)
SWEEP_LOG = os.path.join(SWEEP_ROOT, "campaign.jsonl")
SWEEP_REPORT = os.path.join(SWEEP_ROOT, "report.md")
SWEEP_HOLDOUT_TRACKS = ("Oval_track", "di_track")
SWEEP_CRN_EPISODES = 1024

#: Fixed throttle calibration (scale 1.0, deadband 0.0) with pid_night's
#: steering asymmetry and latency DR so both loops remain active.
CALIB_FIXED = dict(
    throttle_scale=1.0,
    throttle_deadband=0.0,
    steer_asym_ratio_range=(1.0 / 1.5, 1.5),
    steer_asym_trim=0.12,
    latency_ms=(30.0, 90.0),
)

#: Raw baseline plus the five integral-memory / D-term / observe-state arms.
SWEEP_ARMS = {
    "raw": None,
    "A_full": {
        "steer": {**PID["steer"], "integral_mode": "full"},
        "speed": {**PID["speed"], "integral_mode": "full"},
        "observe_state": False,
    },
    "B_window": {
        "steer": {**PID["steer"], "integral_mode": "window", "integral_tau_s": 0.267},
        "speed": {**PID["speed"], "integral_mode": "window", "integral_tau_s": 0.267},
        "observe_state": False,
    },
    "C_off": {
        "steer": {**PID["steer"], "integral_mode": "off"},
        "speed": {**PID["speed"], "integral_mode": "off"},
        "observe_state": False,
    },
    "D_full_kd0": {
        "steer": {**PID["steer"], "kd": 0.0, "integral_mode": "full"},
        "speed": {**PID["speed"], "kd": 0.0, "integral_mode": "full"},
        "observe_state": False,
    },
    "E_window_obs": {
        "steer": {**PID["steer"], "integral_mode": "window", "integral_tau_s": 0.267},
        "speed": {**PID["speed"], "integral_mode": "window", "integral_tau_s": 0.267},
        "observe_state": True,
    },
}

SWEEP_ARM_LABELS = {
    "raw": "Raw baseline (no loop)",
    "A_full": "A: full integrator",
    "B_window": "B: window (tau=0.267 s)",
    "C_off": "C: off (pure PD, kd unchanged)",
    "D_full_kd0": "D: full with kd=0",
    "E_window_obs": "E: window + observe_state",
}


class IntegralSweepArm(Experiment):
    """One arm of the integral-memory sweep with CRN and holdout tracks."""

    total_env_steps = STEPS
    eval_every_steps = 1_500_000
    group = SWEEP_GROUP
    variant = "unset"
    seed = 0
    crn = True
    crn_episodes = SWEEP_CRN_EPISODES

    def pipeline(self):
        """Build the fixed-calibration feature pipeline for this sweep arm.

        Returns:
            The stage chain for this variant.
        """
        stages = (
            FeatureEnvironment(num_envs=1024, feature_set=SelectFeatures,
                               feature_params={"features": FULL})
            >> DomainRandomizationActions(**CALIB_FIXED)
        )
        loop = SWEEP_ARMS[self.variant]
        if loop is not None:
            stages = stages >> OutputControl(
                steer=loop["steer"],
                speed=loop["speed"],
                observe_state=bool(loop.get("observe_state", False)),
            )
        return (stages >> VectorPolicy(keys=("state",))
                >> Evaluation(real_tracks=SWEEP_HOLDOUT_TRACKS, charts=False))

    def spec(self):
        """Build the ExperimentSpec with CRN bank enabled.

        Returns:
            The validated ExperimentSpec with ``crn`` and ``crn_episodes`` set.
        """
        from dataclasses import replace
        return replace(super().spec(), crn=self.crn, crn_episodes=self.crn_episodes)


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


def _sweep_log(record):
    """Append one integral-sweep record to its JSONL ledger.

    Args:
        record: Dictionary describing the run and its outcome.
    """
    os.makedirs(os.path.dirname(SWEEP_LOG), exist_ok=True)
    with open(SWEEP_LOG, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _find_finished_sweep_run(variant, seed, root=SWEEP_ROOT):
    """Find a completed sweep run directory for ``(variant, seed)``.

    Args:
        variant: Arm name in ``SWEEP_ARMS``.
        seed: Seed integer.
        root: Sweep root directory.

    Returns:
        Path to the newest completed run directory, or None if missing.
    """
    pattern = os.path.join(root, f"{variant}-{seed}-*")
    for path in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        if (os.path.exists(os.path.join(path, "eval_record.json"))
                and os.path.exists(os.path.join(path, "telemetry", "final.parquet"))):
            return path
    return None


def run_sweep_one(variant, seed, steps):
    """Train one integral-sweep arm/seed in the current process.

    Args:
        variant: Arm name in ``SWEEP_ARMS``.
        seed: Seed integer.
        steps: Total training environment steps.

    Returns:
        Process exit code (0 on success, 1 on failure).
    """
    IntegralSweepArm.variant = variant
    IntegralSweepArm.seed = int(seed)
    IntegralSweepArm.total_env_steps = int(steps)
    IntegralSweepArm.eval_every_steps = min(1_500_000, max(1, int(steps)))
    t0 = time.time()
    try:
        IntegralSweepArm().run()
    except Exception:
        _sweep_log({
            "variant": variant,
            "seed": int(seed),
            "steps": int(steps),
            "wall_s": round(time.time() - t0, 1),
            "status": "error",
            "error": traceback.format_exc()[-2000:],
        })
        traceback.print_exc()
        return 1
    run_dir = _find_finished_sweep_run(variant, int(seed))
    record = {
        "variant": variant,
        "seed": int(seed),
        "steps": int(steps),
        "wall_s": round(time.time() - t0, 1),
        "run_dir": run_dir,
        "status": "ok" if run_dir else "no_run_dir",
    }
    if run_dir:
        er = json.load(open(os.path.join(run_dir, "eval_record.json")))
        m = er.get("metrics") or {}
        record["completion"] = m.get("completion_rate")
        record["clean_completion"] = m.get("clean_completion_rate")
        record["crn_hash"] = (er.get("scenario_bank") or {}).get("hash")
    _sweep_log(record)
    print(f"[sweep-one] {variant} seed={seed} status={record['status']} "
          f"comp={record.get('completion')} clean={record.get('clean_completion')} "
          f"wall={record['wall_s']}s", flush=True)
    return 0 if record["status"] == "ok" else 1


def _sweep_subproc_env():
    """Build subprocess env preserving PYTHONPATH for staged remote execution.

    Returns:
        Environment dict with repo root on PYTHONPATH and expandable CUDA segments.
    """
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if REPO not in parts:
        parts.insert(0, REPO)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault("MPLCONFIGDIR", os.path.join(REPO, SWEEP_ROOT, ".mplconfig"))
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)
    return env


def run_sweep(steps, seeds, arms, timeout_s=1800):
    """Run all requested integral-sweep arms/seeds in isolated GPU subprocesses.

    Args:
        steps: Environment step budget per run.
        seeds: Sequence of integer seeds.
        arms: Sequence of arm names from ``SWEEP_ARMS``.
        timeout_s: Per-run wall-clock timeout in seconds.
    """
    os.makedirs(SWEEP_ROOT, exist_ok=True)
    jobs = [(arm, seed) for arm in arms for seed in seeds]
    t_all = time.time()
    for idx, (arm, seed) in enumerate(jobs, 1):
        existing = _find_finished_sweep_run(arm, seed)
        if existing:
            print(f"[sweep] {idx}/{len(jobs)} {arm} seed={seed} already done ({existing})",
                  flush=True)
            continue
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--sweep-one", arm, str(seed),
            "--steps", str(steps),
        ]
        t0 = time.time()
        print(f"[sweep] {idx}/{len(jobs)} start {arm} seed={seed} steps={steps}",
              flush=True)
        try:
            proc = subprocess.run(
                cmd, cwd=REPO, env=_sweep_subproc_env(),
                timeout=timeout_s, check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
            _sweep_log({
                "variant": arm, "seed": int(seed), "steps": int(steps),
                "wall_s": round(time.time() - t0, 1),
                "status": "timeout",
            })
        print(f"[sweep] {idx}/{len(jobs)} {arm} seed={seed} rc={rc} "
              f"in {time.time() - t0:.1f}s (total {time.time() - t_all:.0f}s)",
              flush=True)
    build_sweep_report(SWEEP_ROOT, SWEEP_REPORT)


def _parquet_diagnostics(parquet_path):
    """Compute speed-tracking and D-term diagnostics from one telemetry parquet.

    Uses ``pyarrow.parquet`` and ``numpy`` directly so it runs without pandas.

    Args:
        parquet_path: Path to a telemetry ``.parquet`` file.

    Returns:
        Dict with ``mean_abs_v_err``, ``transient_share``, ``var_d_speed``,
        ``d_speed_var_share``, ``var_d_steer``, ``d_steer_var_share``,
        ``mean_abs_i_speed``, ``mean_abs_i_steer``, and command divergences.
    """
    import pyarrow.parquet as pq

    if not os.path.exists(parquet_path):
        return {}
    pf = pq.ParquetFile(parquet_path)
    avail = set(pf.schema_arrow.names)
    want = [
        c for c in (
            "speed_v", "cmd_speed", "steer", "throttle",
            "cmd_steer", "cmd_throttle",
            "pid_v_ref", "pid_u_speed", "pid_d_speed", "pid_i_speed",
            "pid_u_steer", "pid_ff_steer", "pid_d_steer", "pid_i_steer",
        )
        if c in avail
    ]
    tbl = pf.read(columns=want)
    cols = {name: np.asarray(tbl.column(name).to_numpy(zero_copy_only=False),
                             dtype=np.float64)
            for name in want}
    out = {}
    if "speed_v" in cols:
        v = cols["speed_v"]
        ref_key = "pid_v_ref" if "pid_v_ref" in cols else "cmd_speed"
        if ref_key in cols:
            v_ref = cols[ref_key]
            mask = np.isfinite(v) & np.isfinite(v_ref)
            if mask.any():
                err = np.abs(v[mask] - v_ref[mask])
                out["mean_abs_v_err"] = float(err.mean())
                out["transient_share"] = float((err > 0.1).mean())
    if "pid_d_speed" in cols and "pid_u_speed" in cols and "pid_v_ref" in cols:
        d_spd = cols["pid_d_speed"]
        corr_spd = cols["pid_u_speed"] - cols["pid_v_ref"]
        var_d = float(np.var(d_spd))
        var_corr = float(np.var(corr_spd))
        out["var_d_speed"] = var_d
        out["var_corr_speed"] = var_corr
        out["d_speed_var_share"] = (var_d / var_corr) if var_corr > 1e-12 else 0.0
    if "pid_d_steer" in cols and "pid_u_steer" in cols and "pid_ff_steer" in cols:
        d_str = cols["pid_d_steer"]
        corr_str = cols["pid_u_steer"] - cols["pid_ff_steer"]
        var_d = float(np.var(d_str))
        var_corr = float(np.var(corr_str))
        out["var_d_steer"] = var_d
        out["var_corr_steer"] = var_corr
        out["d_steer_var_share"] = (var_d / var_corr) if var_corr > 1e-12 else 0.0
    if "pid_i_speed" in cols:
        out["mean_abs_i_speed"] = float(np.abs(cols["pid_i_speed"]).mean())
    if "pid_i_steer" in cols:
        out["mean_abs_i_steer"] = float(np.abs(cols["pid_i_steer"]).mean())
    if "throttle" in cols and "cmd_throttle" in cols:
        d_thr = cols["throttle"] - cols["cmd_throttle"]
        out["mean_abs_throttle_corr"] = float(np.abs(d_thr).mean())
        out["var_throttle_corr"] = float(np.var(d_thr))
    if "steer" in cols and "cmd_steer" in cols:
        out["mean_abs_steer_corr"] = float(np.abs(cols["steer"] - cols["cmd_steer"]).mean())
    return out


def _fmt_spread(vals, pct=False, digits=3):
    """Format a list of per-seed numbers as ``mean (min-max)``.

    Args:
        vals: Iterable of numeric values (None/NaN skipped).
        pct: Format as percentage when True.
        digits: Decimal places.

    Returns:
        Formatted string, or ``n/a`` when no finite values exist.
    """
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return "n/a"
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    d = 1 if pct else digits
    if len(xs) == 1:
        return f"{xs[0] * scale:.{d}f}{suf}"
    return (f"{statistics.mean(xs) * scale:.{d}f}{suf} "
            f"({min(xs) * scale:.{d}f}–{max(xs) * scale:.{d}f}{suf})")


def _fmt_delta(vals, pct=False, digits=3):
    """Format paired per-seed deltas as ``+mean (min to max)``.

    Args:
        vals: Iterable of numeric deltas.
        pct: Format as percentage-point delta when True.
        digits: Decimal places.

    Returns:
        Signed formatted string, or ``n/a`` when empty.
    """
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return "n/a"
    scale = 100.0 if pct else 1.0
    suf = " pp" if pct else ""
    d = 1 if pct else digits
    m = statistics.mean(xs) * scale
    if len(xs) == 1:
        return f"{m:+.{d}f}{suf}"
    return f"{m:+.{d}f}{suf} ({min(xs) * scale:+.{d}f} to {max(xs) * scale:+.{d}f})"


def build_sweep_report(root=SWEEP_ROOT, out_path=SWEEP_REPORT):
    """Aggregate completed integral-sweep runs and write ``report.md``.

    Args:
        root: Directory containing per-run subdirectories.
        out_path: Destination markdown path.

    Returns:
        The written report path.
    """
    by_arm = {}
    for arm in SWEEP_ARMS:
        by_arm[arm] = {}
        for path in sorted(glob.glob(os.path.join(root, f"{arm}-*", "eval_record.json")),
                           key=os.path.getmtime):
            run_dir = os.path.dirname(path)
            er = json.load(open(path))
            seed = int(er.get("seed", -1))
            diag = _parquet_diagnostics(os.path.join(run_dir, "telemetry", "final.parquet"))
            holdout_diag = {}
            for track in SWEEP_HOLDOUT_TRACKS:
                hp = os.path.join(run_dir, "telemetry", f"holdout_{track}.parquet")
                if os.path.exists(hp):
                    holdout_diag[track] = _parquet_diagnostics(hp)
            by_arm[arm][seed] = {
                "run_dir": run_dir,
                "metrics": er.get("metrics") or {},
                "holdout": er.get("holdout") or {},
                "train": er.get("train") or {},
                "crn_hash": (er.get("scenario_bank") or {}).get("hash"),
                "diag": diag,
                "holdout_diag": holdout_diag,
            }

    lines = []
    add = lines.append
    add("# PID Integral-Memory Sweep Report")
    add("")
    add("**Setup.** Feature pipeline (`SelectFeatures`, 1024 envs, `reinvent_base`, "
        "6M steps/seed, seeds 0–2, CRN bank enabled), fixed throttle calibration "
        "(`throttle_scale=1.0`, `throttle_deadband=0.0`) with steering asymmetry "
        "(`ratio=[0.667, 1.5]`, `trim=0.12`) and actuation latency (`30–90 ms`), "
        "plus CRN holdout tracks (`Oval_track`, `di_track`). Default PID gains: "
        "steer `(kp=0.8, ki=0.6, kd=0.2)`, speed `(kp=0.6, ki=0.4, kd=0.0)`.")
    add("")

    add("## 1. In-loop Eval Summary (Matched Calibration, CRN)")
    add("")
    add("| Arm | Completion | Clean Completion | Delta Comp vs raw | Delta Clean vs raw | Mean \\|v - v_ref\\| (m/s) | Transient Share (>0.1 m/s) | Speed D Var / Share | Steer D Var / Share |")
    add("|---|---|---|---|---|---|---|---|---|")
    raw_seeds = by_arm.get("raw", {})
    arm_summary = {}
    for arm in SWEEP_ARMS:
        runs = by_arm.get(arm, {})
        seeds = sorted(runs)
        comps = [runs[s]["metrics"].get("completion_rate") for s in seeds]
        cleans = [runs[s]["metrics"].get("clean_completion_rate") for s in seeds]
        v_errs = [runs[s]["diag"].get("mean_abs_v_err") for s in seeds]
        trans = [runs[s]["diag"].get("transient_share") for s in seeds]
        d_spd_v = [runs[s]["diag"].get("var_d_speed") for s in seeds]
        d_spd_s = [runs[s]["diag"].get("d_speed_var_share") for s in seeds]
        d_str_v = [runs[s]["diag"].get("var_d_steer") for s in seeds]
        d_str_s = [runs[s]["diag"].get("d_steer_var_share") for s in seeds]
        d_comp = [
            runs[s]["metrics"]["completion_rate"] - raw_seeds[s]["metrics"]["completion_rate"]
            for s in seeds
            if s in raw_seeds
            and "completion_rate" in runs[s]["metrics"]
            and "completion_rate" in raw_seeds[s]["metrics"]
        ]
        d_clean = [
            runs[s]["metrics"]["clean_completion_rate"] - raw_seeds[s]["metrics"]["clean_completion_rate"]
            for s in seeds
            if s in raw_seeds
            and "clean_completion_rate" in runs[s]["metrics"]
            and "clean_completion_rate" in raw_seeds[s]["metrics"]
        ]
        arm_summary[arm] = {
            "comp": statistics.mean([c for c in comps if c is not None]) if any(c is not None for c in comps) else None,
            "clean": statistics.mean([c for c in cleans if c is not None]) if any(c is not None for c in cleans) else None,
            "v_err": statistics.mean([x for x in v_errs if x is not None]) if any(x is not None for x in v_errs) else None,
            "trans": statistics.mean([x for x in trans if x is not None]) if any(x is not None for x in trans) else None,
        }
        spd_d_cell = "n/a (no loop)" if arm == "raw" else (
            f"{_fmt_spread(d_spd_v, digits=4)} / {_fmt_spread(d_spd_s, pct=True)}"
        )
        str_d_cell = "n/a (no loop)" if arm == "raw" else (
            f"{_fmt_spread(d_str_v, digits=4)} / {_fmt_spread(d_str_s, pct=True)}"
        )
        dc_cell = "baseline" if arm == "raw" else _fmt_delta(d_comp, pct=True)
        dcl_cell = "baseline" if arm == "raw" else _fmt_delta(d_clean, pct=True)
        add(f"| `{arm}` ({SWEEP_ARM_LABELS[arm]}) | {_fmt_spread(comps, pct=True)} | "
            f"{_fmt_spread(cleans, pct=True)} | {dc_cell} | {dcl_cell} | "
            f"{_fmt_spread(v_errs, digits=3)} | {_fmt_spread(trans, pct=True)} | "
            f"{spd_d_cell} | {str_d_cell} |")
    add("")
    add("Default speed `kd` is `0.0` in all arms (matching `SPEED_DEFAULTS` and `pid_night.py`), "
        "so throttle correction variance attributable to the speed D term is `0.0` (0.0%); "
        "steering `kd` is `0.2` in A/B/C/E and `0.0` in D, shown in the last column.")
    add("")

    add("## 2. Controller Internals (In-Loop Final Eval)")
    add("")
    add("| Arm | Halt Rate | Mean Speed (m/s) | Mean \\|i_speed\\| | Mean \\|i_steer\\| | Mean \\|throttle - cmd\\| | Var(throttle - cmd) | Mean \\|steer - cmd\\| |")
    add("|---|---|---|---|---|---|---|---|")
    for arm in SWEEP_ARMS:
        runs = by_arm.get(arm, {})
        seeds = sorted(runs)
        halts = [runs[s]["metrics"].get("halt_rate") for s in seeds]
        spds = [runs[s]["metrics"].get("mean_speed_mps") for s in seeds]
        ispd = [runs[s]["diag"].get("mean_abs_i_speed") for s in seeds]
        istr = [runs[s]["diag"].get("mean_abs_i_steer") for s in seeds]
        tcor = [runs[s]["diag"].get("mean_abs_throttle_corr") for s in seeds]
        tvar = [runs[s]["diag"].get("var_throttle_corr") for s in seeds]
        scor = [runs[s]["diag"].get("mean_abs_steer_corr") for s in seeds]
        add(f"| `{arm}` | {_fmt_spread(halts, pct=True)} | {_fmt_spread(spds, digits=2)} | "
            f"{_fmt_spread(ispd, digits=3)} | {_fmt_spread(istr, digits=3)} | "
            f"{_fmt_spread(tcor, digits=3)} | {_fmt_spread(tvar, digits=4)} | "
            f"{_fmt_spread(scor, digits=3)} |")
    add("")

    add("## 3. Holdout Tracks (CRN per Seed, Nominal Actuation)")
    add("")
    for track in SWEEP_HOLDOUT_TRACKS:
        add(f"### {track}")
        add("")
        add("| Arm | Completion | Clean Completion | Delta Clean vs raw | Mean \\|v - v_ref\\| (m/s) | Transient Share (>0.1 m/s) |")
        add("|---|---|---|---|---|---|")
        for arm in SWEEP_ARMS:
            runs = by_arm.get(arm, {})
            seeds = sorted(runs)
            comps = [(runs[s]["holdout"].get(track) or {}).get("completion_rate") for s in seeds]
            cleans = [(runs[s]["holdout"].get(track) or {}).get("clean_completion_rate") for s in seeds]
            d_clean = [
                runs[s]["holdout"][track]["clean_completion_rate"]
                - raw_seeds[s]["holdout"][track]["clean_completion_rate"]
                for s in seeds
                if s in raw_seeds
                and track in runs[s]["holdout"] and track in raw_seeds[s]["holdout"]
            ]
            v_errs = [(runs[s]["holdout_diag"].get(track) or {}).get("mean_abs_v_err") for s in seeds]
            trans = [(runs[s]["holdout_diag"].get(track) or {}).get("transient_share") for s in seeds]
            dcl_cell = "baseline" if arm == "raw" else _fmt_delta(d_clean, pct=True)
            add(f"| `{arm}` | {_fmt_spread(comps, pct=True)} | {_fmt_spread(cleans, pct=True)} | "
                f"{dcl_cell} | {_fmt_spread(v_errs, digits=3)} | {_fmt_spread(trans, pct=True)} |")
        add("")

    add("## 4. Does the Training Deficit Move with the Integral's Memory?")
    add("")
    r_c = arm_summary["raw"]["comp"]
    a_c = arm_summary["A_full"]["comp"]
    b_c = arm_summary["B_window"]["comp"]
    c_c = arm_summary["C_off"]["comp"]
    d_c = arm_summary["D_full_kd0"]["comp"]
    e_c = arm_summary["E_window_obs"]["comp"]
    if all(x is not None for x in (r_c, a_c, b_c, c_c, d_c, e_c)):
        add(f"- **Baseline vs full integrator:** `raw` = {100*r_c:.1f}%, "
            f"`A_full` = {100*a_c:.1f}% ({100*(a_c - r_c):+.1f} pp).")
        add(f"- **Integral memory progression (`full` -> `window` -> `off`):** "
            f"`A_full` = {100*a_c:.1f}% -> `B_window` = {100*b_c:.1f}% "
            f"({100*(b_c - a_c):+.1f} pp vs A) -> `C_off` = {100*c_c:.1f}% "
            f"({100*(c_c - a_c):+.1f} pp vs A).")
        add(f"- **Derivative ablation (`kd=0`):** `D_full_kd0` = {100*d_c:.1f}% "
            f"({100*(d_c - a_c):+.1f} pp vs `A_full`).")
        add(f"- **Observable loop state (`observe_state=True`):** `E_window_obs` = {100*e_c:.1f}% "
            f"({100*(e_c - b_c):+.1f} pp vs `B_window`, {100*(e_c - r_c):+.1f} pp vs `raw`).")
    else:
        add("- Sweep incomplete; partial results shown above.")
    add("")

    add("## 5. Per-Seed Run Ledger")
    add("")
    add("| Arm | Seed | Completion | Clean | Mean \\|v - v_ref\\| | Transient | Steps/s | Wall (s) | CRN Hash | Run Dir |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for arm in SWEEP_ARMS:
        for seed, rec in sorted(by_arm.get(arm, {}).items()):
            m = rec["metrics"]
            d = rec["diag"]
            tr = rec["train"]
            comp = f"{100 * m['completion_rate']:.1f}%" if "completion_rate" in m else "n/a"
            clean = f"{100 * m['clean_completion_rate']:.1f}%" if "clean_completion_rate" in m else "n/a"
            ve = f"{d['mean_abs_v_err']:.3f}" if "mean_abs_v_err" in d else "n/a"
            ts = f"{100 * d['transient_share']:.1f}%" if "transient_share" in d else "n/a"
            sps = f"{tr.get('steps_per_s', 0):.0f}" if tr.get("steps_per_s") else "n/a"
            ws = f"{tr.get('wall_clock_s', 0):.1f}" if tr.get("wall_clock_s") else "n/a"
            ch = (rec.get("crn_hash") or "n/a")[:12]
            add(f"| `{arm}` | {seed} | {comp} | {clean} | {ve} | {ts} | {sps} | {ws} | `{ch}` | `{rec['run_dir']}` |")
    add("")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[sweep] wrote {out_path}", flush=True)
    return out_path


def _parse_args(argv=None):
    """Parse CLI arguments for campaign, integral sweep, or report mode.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed ``argparse.Namespace``.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", action="store_true",
                    help="Run the full integral-memory sweep (raw + A..E x seeds).")
    ap.add_argument("--sweep-one", nargs=2, metavar=("ARM", "SEED"),
                    help="Run one integral-sweep (arm, seed) in-process.")
    ap.add_argument("--report", action="store_true",
                    help="Rebuild runs/pid_integral_sweep/report.md from finished runs.")
    ap.add_argument("--steps", type=int, default=STEPS,
                    help="Training env steps per run (default: PID_STEPS or 6M).")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(SEEDS)),
                    help="Seed list for --sweep (default: 0 1 2).")
    ap.add_argument("--arms", nargs="+", default=list(SWEEP_ARMS),
                    choices=list(SWEEP_ARMS),
                    help="Arm subset for --sweep.")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="Per-run subprocess timeout in seconds.")
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    if args.sweep_one:
        raise SystemExit(run_sweep_one(args.sweep_one[0], int(args.sweep_one[1]), args.steps))
    if args.sweep:
        run_sweep(args.steps, args.seeds, args.arms, timeout_s=args.timeout)
    elif args.report:
        build_sweep_report(SWEEP_ROOT, SWEEP_REPORT)
    else:
        main()
