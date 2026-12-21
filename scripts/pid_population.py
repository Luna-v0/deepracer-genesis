"""Cross-calibration PID population study: raw vs pid_soft across C1-C6.

Trains 2 arms (raw, pid_soft) x 4 calibration conditions (C1-C4) x 3 seeds
for 3M steps each, evaluates every trained policy across all 6 calibration
conditions (C1-C6) on holdout tracks, and writes per-cell JSON plus report.md.
"""

import argparse
import datetime as dt
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

FULL_FEATURES = (
    "v_forward",
    "v_lateral",
    "yaw_rate",
    "lateral",
    "heading",
    "last_action",
    "lookahead_xy",
)

GROUP = "pid_population"
OUT_ROOT = os.path.join("runs", GROUP)
CELLS_DIR = os.path.join(OUT_ROOT, "cells")
TRAIN_LEDGER = os.path.join(OUT_ROOT, "train_ledger.jsonl")
EVAL_LEDGER = os.path.join(OUT_ROOT, "eval_rollouts.jsonl")
REPORT_PATH = os.path.join(OUT_ROOT, "report.md")

TRAIN_STEPS = 3_000_000
EVAL_EVERY = 1_500_000
SEEDS = (0, 1, 2)
TRAIN_CONDITIONS = ("C1", "C2", "C3", "C4")
HELD_OUT_CONDITIONS = ("C5", "C6")
ALL_CONDITIONS = ("C1", "C2", "C3", "C4", "C5", "C6")

HOLDOUT_TRACKS = ("Oval_track", "di_track")
TRAIN_TRACK = "reinvent_base"
ALL_EVAL_TRACKS = HOLDOUT_TRACKS

EVAL_NUM_ENVS = 64
EVAL_EPISODE_LENGTH_S = 18.0
EVAL_STEPS = 905
CRN_EVAL_SEED = 42
CRN_SLOTS_PER_ENV = 8
CRN_EVAL_EPISODES = EVAL_NUM_ENVS * CRN_SLOTS_PER_ENV

BASE_CALIB = {
    "throttle_deadband": 0.35,
    "steer_asym_ratio_range": (1.0 / 1.5, 1.5),
    "steer_asym_trim": 0.12,
    "latency_ms": (30.0, 90.0),
}

#: Six calibration conditions. C5 uses C2's spec with steer_trim pinned to
#: -0.12 in the CRN ScenarioBank (ActionDRSpec requires steer_asym_trim >= 0).
CONDITIONS = {
    "C1": {**BASE_CALIB, "throttle_scale": 0.35},
    "C2": {**BASE_CALIB, "throttle_scale": 0.50},
    "C3": {**BASE_CALIB, "throttle_scale": 0.65},
    "C4": {**BASE_CALIB, "throttle_scale": 0.80},
    "C5": {**BASE_CALIB, "throttle_scale": 0.50, "_pinned_steer_trim": -0.12},
    "C6": {**BASE_CALIB, "throttle_scale": 0.65, "throttle_deadband": 0.20},
}

PID_SOFT = {
    "steer": {
        "kp": 0.4,
        "ki": 0.3,
        "kd": 0.1,
        "i_clamp": 0.35,
        "ff_gain": 1.0,
    },
    "speed": {
        "kp": 0.3,
        "ki": 0.2,
        "kd": 0.0,
        "i_clamp": 1.0,
        "rate_mps2": 4.0,
        "deadband_margin": 0.01,
    },
}

ARMS = {
    "raw": None,
    "pid_soft": PID_SOFT,
}


def _dr_kwargs(cond_name):
    """Return ActionDR kwargs for a named condition, excluding private keys.

    Args:
        cond_name: Condition key in ``CONDITIONS``.

    Returns:
        Dict suitable for ``DomainRandomizationActions(**kwargs)``.
    """
    return {k: v for k, v in CONDITIONS[cond_name].items() if not k.startswith("_")}


def _variant_name(arm, train_cond):
    """Build the canonical variant tag for one (arm, train_cond) pair.

    Args:
        arm: Arm name (``"raw"`` or ``"pid_soft"``).
        train_cond: Training calibration label (``"C1"``..``"C4"``).

    Returns:
        Variant string used in run directories and ledgers.
    """
    return f"{arm}_{train_cond}"


def _build_spec(arm, cond_name, seed, steps=TRAIN_STEPS, eval_every=EVAL_EVERY,
                num_envs=1024, tracks=(TRAIN_TRACK,)):
    """Construct a validated ExperimentSpec for one arm and calibration.

    Args:
        arm: Arm name in ``ARMS``.
        cond_name: Calibration condition key in ``CONDITIONS``.
        seed: Random seed for the run.
        steps: Total environment training steps.
        eval_every: Periodic evaluation cadence in steps.
        num_envs: Parallel environment count.
        tracks: Tuple of track names for the environment.

    Returns:
        A validated ``ExperimentSpec``.
    """
    from deepracer_genesis.envs.features import SelectFeatures
    from deepracer_genesis.experiment import (
        DomainRandomizationActions,
        Evaluation,
        FeatureEnvironment,
        OutputControl,
        VectorPolicy,
    )

    stages = (
        FeatureEnvironment(
            num_envs=num_envs,
            tracks=tuple(tracks),
            feature_set=SelectFeatures,
            feature_params={"features": FULL_FEATURES},
        )
        >> DomainRandomizationActions(**_dr_kwargs(cond_name))
    )
    loop = ARMS[arm]
    if loop is not None:
        stages = stages >> OutputControl(steer=loop["steer"], speed=loop["speed"])
    pipe = stages >> VectorPolicy(keys=("state",)) >> Evaluation(charts=False)
    spec = pipe.build(
        total_env_steps=steps,
        eval_every_steps=eval_every,
        seed=seed,
        group=GROUP,
        variant=_variant_name(arm, cond_name),
    )
    return spec.validate()


def _find_finished_run(arm, train_cond, seed):
    """Find a completed run directory for (arm, train_cond, seed) if present.

    Args:
        arm: Arm name.
        train_cond: Training calibration condition.
        seed: Seed integer.

    Returns:
        Path to the run directory containing ``eval_record.json`` and
        ``model.pt``, or None when not yet completed.
    """
    variant = _variant_name(arm, train_cond)
    pattern = os.path.join(OUT_ROOT, f"{variant}-{seed}-*")
    for path in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        if (os.path.exists(os.path.join(path, "eval_record.json"))
                and os.path.exists(os.path.join(path, "model.pt"))):
            return path
    return None


def _append_jsonl(path, record):
    """Append one JSON record as a single line to ``path``.

    Args:
        path: Destination JSONL path.
        record: JSON-serializable dictionary.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _subproc_env():
    """Build a clean environment dict for child GPU processes.

    Returns:
        Copy of ``os.environ`` with CUDA expandable segments and clean
        PYTHONPATH / MPLCONFIGDIR.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault(
        "MPLCONFIGDIR",
        os.path.join(REPO, OUT_ROOT, ".mplconfig"),
    )
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)
    return env


def _train_one_in_process(arm, train_cond, seed, steps):
    """Execute one training run inside the current process.

    Args:
        arm: Arm name.
        train_cond: Training condition key.
        seed: Seed integer.
        steps: Training step budget.

    Returns:
        Exit code (0 on success, 1 on failure).
    """
    from deepracer_genesis.experiment import run

    t0 = time.time()
    spec = _build_spec(arm, train_cond, seed, steps=steps, eval_every=EVAL_EVERY)
    record = run(spec, root="runs")
    wall_s = round(time.time() - t0, 1)
    comp = (record.metrics or {}).get("completion_rate")
    print(
        f"[train-one] {arm}/{train_cond}/s{seed} done in {wall_s}s "
        f"comp={comp}",
        flush=True,
    )
    return 0


def run_train_phase(steps, run_timeout):
    """Train all 24 (arm, C1-C4, seed) policies via isolated subprocesses.

    Args:
        steps: Environment step budget per run.
        run_timeout: Per-run wall-clock timeout in seconds.
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    total = len(ARMS) * len(TRAIN_CONDITIONS) * len(SEEDS)
    idx = 0
    for arm in ARMS:
        for cond in TRAIN_CONDITIONS:
            for seed in SEEDS:
                idx += 1
                existing = _find_finished_run(arm, cond, seed)
                if existing:
                    print(
                        f"[train] {idx}/{total} {arm}/{cond}/s{seed} "
                        f"already done ({existing})",
                        flush=True,
                    )
                    continue
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--train-one",
                    arm,
                    cond,
                    str(seed),
                    "--steps",
                    str(steps),
                ]
                t0 = time.time()
                started = dt.datetime.now().isoformat(timespec="seconds")
                print(
                    f"[train] {idx}/{total} start {arm}/{cond}/s{seed}",
                    flush=True,
                )
                rec = {
                    "arm": arm,
                    "train_cond": cond,
                    "seed": seed,
                    "steps": steps,
                    "started": started,
                    "status": "error",
                }
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=REPO,
                        env=_subproc_env(),
                        timeout=run_timeout,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    rec["returncode"] = proc.returncode
                    rec["stdout_tail"] = (proc.stdout or "").splitlines()[-8:]
                    if proc.returncode != 0:
                        rec["stderr_tail"] = (proc.stderr or "").splitlines()[-20:]
                except subprocess.TimeoutExpired:
                    rec["returncode"] = "timeout"
                    rec["stderr_tail"] = [f"timed out after {run_timeout}s"]
                rec["wall_s"] = round(time.time() - t0, 1)
                run_dir = _find_finished_run(arm, cond, seed)
                rec["run_dir"] = run_dir
                if run_dir and rec.get("returncode") == 0:
                    rec["status"] = "ok"
                    with open(os.path.join(run_dir, "eval_record.json")) as fh:
                        er = json.load(fh)
                    rec["train_metrics"] = er.get("metrics")
                    rec["train_stats"] = er.get("train")
                _append_jsonl(TRAIN_LEDGER, rec)
                comp = (rec.get("train_metrics") or {}).get("completion_rate")
                print(
                    f"[train] {idx}/{total} {arm}/{cond}/s{seed} "
                    f"status={rec['status']} wall={rec['wall_s']}s comp={comp}",
                    flush=True,
                )


def _build_eval_sim(spec, track, num_envs):
    """Build a single-track eval sim preserving ``spec.action_dr`` and control.

    Overrides ``reset_scenarios`` so each parallel env starts on its own
    non-overlapping slice of the CRN ScenarioBank instead of all envs replaying
    scenario 0.

    Args:
        spec: Validated ``ExperimentSpec`` carrying the target calibration.
        track: Single track name to evaluate on.
        num_envs: Number of parallel evaluation environments.

    Returns:
        Built ``DeepRacerEnv`` on GPU.
    """
    import torch
    from deepracer_genesis._gs import ensure_init
    from deepracer_genesis.envs import DeepRacerEnv
    from deepracer_genesis.experiment.builder import Builder

    single = replace(
        spec,
        env=replace(
            spec.env,
            tracks=(track,),
            episode_length_s=EVAL_EPISODE_LENGTH_S,
        ),
    )
    cfg = Builder(single).sim_cfg()
    cfg["sim"]["track"] = track
    ensure_init(cfg["sim"].get("backend", "gpu"))
    sim = DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)
    offsets = torch.arange(num_envs, dtype=torch.long, device=sim.device) * CRN_SLOTS_PER_ENV

    def _reset_distinct():
        sim.scenario_ordinal.copy_(offsets)

    sim.reset_scenarios = _reset_distinct
    return sim


def _build_eval_bank(sim, eval_cond):
    """Build a deterministic CRN ScenarioBank for ``eval_cond`` on ``sim``.

    Args:
        sim: Built evaluation ``DeepRacerEnv``.
        eval_cond: Target calibration label (``"C1"``..``"C6"``).

    Returns:
        ``ScenarioBank`` with ``steer_trim`` pinned when configured (C5).
    """
    from deepracer_genesis.crn import build_scenario_bank

    bank = build_scenario_bank(CRN_EVAL_SEED, CRN_EVAL_EPISODES, sim)
    pinned = CONDITIONS[eval_cond].get("_pinned_steer_trim")
    if pinned is not None:
        entries = tuple(
            replace(e, dr={**e.dr, "steer_trim": float(pinned)})
            for e in bank.entries
        )
        bank = replace(
            bank,
            entries=entries,
            env_sig={**bank.env_sig, "pinned_steer_trim": float(pinned)},
        )
    return bank


def _load_actor(run_dir, spec, sim):
    """Load a trained rsl-rl checkpoint into an inference actor for ``sim``.

    Args:
        run_dir: Run directory containing ``model.pt``.
        spec: ExperimentSpec compatible with the checkpoint and sim.
        sim: Live evaluation ``DeepRacerEnv``.

    Returns:
        Callable ``_RslActor`` ready for ``evaluate_policy``.
    """
    from rsl_rl.runners import OnPolicyRunner
    from deepracer_genesis.experiment.rsl_backend import _RslActor, spec_to_train_cfg

    train_cfg = spec_to_train_cfg(spec)
    runner = OnPolicyRunner(sim, train_cfg, run_dir, device=str(sim.device))
    ckpt = os.path.join(run_dir, "model.pt")
    runner.load(ckpt)
    return _RslActor(runner.get_inference_policy(device=str(sim.device)))


def _eval_group_in_process(arm, eval_cond):
    """Evaluate every trained policy of ``arm`` under ``eval_cond``.

    Builds one scene per track for ``(arm, eval_cond)`` and replays all
    12 trained policies (C1-C4 x 3 seeds) on the same CRN scenario bank.

    Args:
        arm: Arm name (``"raw"`` or ``"pid_soft"``).
        eval_cond: Evaluation calibration condition (``"C1"``..``"C6"``).

    Returns:
        Exit code (0 on completion).
    """
    import torch
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    eval_spec = _build_spec(
        arm, eval_cond, seed=0, steps=TRAIN_STEPS, num_envs=EVAL_NUM_ENVS
    )
    policies = []
    for train_cond in TRAIN_CONDITIONS:
        for seed in SEEDS:
            run_dir = _find_finished_run(arm, train_cond, seed)
            policies.append((train_cond, seed, run_dir))

    for track in ALL_EVAL_TRACKS:
        t_scene = time.time()
        sim = _build_eval_sim(eval_spec, track, EVAL_NUM_ENVS)
        bank = _build_eval_bank(sim, eval_cond)
        sim.attach_scenarios(bank)
        sim.reset_scenarios()
        sim.reset_idx(torch.arange(EVAL_NUM_ENVS, device=sim.device))
        b_min = float(sim._asym_b.min())
        b_max = float(sim._asym_b.max())
        g_uniq = int(torch.unique(sim._asym_g_l).numel())
        print(
            f"[eval] built {arm} -> {eval_cond} on {track} "
            f"({time.time() - t_scene:.1f}s) "
            f"scale={sim.action_dr.get('throttle_scale')} "
            f"db={sim.action_dr.get('throttle_deadband')} "
            f"trim=[{b_min:.3f},{b_max:.3f}] uniq_g={g_uniq}/{EVAL_NUM_ENVS}",
            flush=True,
        )
        from rsl_rl.runners import OnPolicyRunner
        from deepracer_genesis.experiment.rsl_backend import _RslActor, spec_to_train_cfg

        runner = OnPolicyRunner(
            sim,
            spec_to_train_cfg(eval_spec),
            os.path.join(OUT_ROOT, ".eval_tmp"),
            device=str(sim.device),
        )
        for train_cond, seed, run_dir in policies:
            base = {
                "arm": arm,
                "train_cond": train_cond,
                "eval_cond": eval_cond,
                "seed": seed,
                "track": track,
                "is_holdout_track": track in HOLDOUT_TRACKS,
                "run_dir": run_dir,
            }
            if run_dir is None:
                base["status"] = "missing_checkpoint"
                _append_jsonl(EVAL_LEDGER, base)
                print(
                    f"[eval] {arm} {train_cond}/s{seed} -> {eval_cond} "
                    f"{track}: MISSING CHECKPOINT",
                    flush=True,
                )
                continue
            t0 = time.time()
            try:
                runner.load(os.path.join(run_dir, "model.pt"))
                actor = _RslActor(runner.get_inference_policy(device=str(sim.device)))
                metrics = evaluate_policy(
                    sim, actor, steps=EVAL_STEPS, scenarios=bank
                )
                base["status"] = "ok"
                base["metrics"] = metrics
                base["wall_s"] = round(time.time() - t0, 2)
                del actor
            except Exception:
                base["status"] = "error"
                base["error"] = traceback.format_exc()[-2000:]
                base["wall_s"] = round(time.time() - t0, 2)
            _append_jsonl(EVAL_LEDGER, base)
            m = base.get("metrics") or {}
            print(
                f"[eval] {arm:8s} {train_cond}/s{seed} -> {eval_cond} "
                f"{track:14s}: status={base['status']} "
                f"comp={m.get('completion_rate', float('nan')):.3f} "
                f"halt={m.get('halt_rate', float('nan')):.3f} "
                f"lap={m.get('lap_time_s', float('nan')):.2f}s "
                f"({base['wall_s']:.1f}s)",
                flush=True,
            )
        del runner, sim
        torch.cuda.empty_cache()
    return 0


def _load_existing_eval_keys():
    """Read already-completed (arm, eval_cond) groups from ``EVAL_LEDGER``.

    Returns:
        Set of ``(arm, eval_cond)`` pairs that have all expected track/policy
        rollouts recorded.
    """
    expected = len(TRAIN_CONDITIONS) * len(SEEDS) * len(ALL_EVAL_TRACKS)
    counts = {}
    if not os.path.exists(EVAL_LEDGER):
        return set()
    with open(EVAL_LEDGER) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["arm"], row["eval_cond"])
            sub = (row["train_cond"], row["seed"], row["track"])
            counts.setdefault(key, set()).add(sub)
    return {k for k, v in counts.items() if len(v) >= expected}


def run_eval_phase(group_timeout):
    """Run all 12 (arm, eval_cond) evaluation groups via isolated subprocesses.

    Args:
        group_timeout: Wall-clock timeout in seconds per (arm, eval_cond) group.
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    done_groups = _load_existing_eval_keys()
    total = len(ARMS) * len(ALL_CONDITIONS)
    idx = 0
    for arm in ARMS:
        for eval_cond in ALL_CONDITIONS:
            idx += 1
            if (arm, eval_cond) in done_groups:
                print(
                    f"[eval-phase] {idx}/{total} {arm} -> {eval_cond} already done",
                    flush=True,
                )
                continue
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--eval-group",
                arm,
                eval_cond,
            ]
            t0 = time.time()
            print(
                f"[eval-phase] {idx}/{total} start {arm} -> {eval_cond}",
                flush=True,
            )
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=REPO,
                    env=_subproc_env(),
                    timeout=group_timeout,
                    check=False,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            print(
                f"[eval-phase] {idx}/{total} {arm} -> {eval_cond} "
                f"rc={rc} in {time.time() - t0:.1f}s",
                flush=True,
            )


def _finite(vals):
    """Filter a list to finite float values.

    Args:
        vals: Iterable of numbers or None.

    Returns:
        List of finite floats.
    """
    return [float(v) for v in vals if v is not None and math.isfinite(float(v))]


def _mean(vals):
    """Compute arithmetic mean of finite values, or None when empty.

    Args:
        vals: Iterable of numbers or None.

    Returns:
        Float mean or None.
    """
    xs = _finite(vals)
    return statistics.mean(xs) if xs else None


def _fmt(val, digits=3, suffix=""):
    """Format a scalar metric cleanly, returning ``n/a`` for None/NaN.

    Args:
        val: Numeric value or None.
        digits: Decimal places.
        suffix: Optional unit suffix.

    Returns:
        Formatted string.
    """
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_mean_range(vals, digits=3, suffix=""):
    """Format a list of per-seed values as ``mean (min-max)``.

    Args:
        vals: Per-seed numbers.
        digits: Decimal places.
        suffix: Optional unit suffix.

    Returns:
        Compact summary string, or ``n/a`` if empty.
    """
    xs = _finite(vals)
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}{suffix}"
    return (
        f"{statistics.mean(xs):.{digits}f}{suffix} "
        f"({min(xs):.{digits}f}–{max(xs):.{digits}f})"
    )


def _load_latest_rollouts():
    """Load the latest rollout entry for every (arm, train, eval, seed, track).

    Returns:
        Dict mapping ``(arm, train_cond, eval_cond, seed, track)`` to its row.
    """
    rows = {}
    if not os.path.exists(EVAL_LEDGER):
        return rows
    with open(EVAL_LEDGER) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["arm"], r["train_cond"], r["eval_cond"], r["seed"], r["track"])
            rows[key] = r
    return rows


def _load_train_ledger():
    """Load the latest training ledger entry per (arm, train_cond, seed).

    Returns:
        List of all raw ledger lines plus dict of latest per-run entries.
    """
    raw = []
    latest = {}
    if os.path.exists(TRAIN_LEDGER):
        with open(TRAIN_LEDGER) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw.append(r)
                latest[(r["arm"], r["train_cond"], r["seed"])] = r
    return raw, latest


def _summarize_tracks(seed_track_rows, tracks):
    """Aggregate per-track metrics into one per-seed summary over ``tracks``.

    Args:
        seed_track_rows: Mapping ``track -> rollout row`` for one seed.
        tracks: Tuple of track names to pool equally.

    Returns:
        Dict with ``completion_rate``, ``clean_completion_rate``,
        ``halt_rate``, ``lap_time_s``, ``mean_speed_mps``, ``episodes``, and
        ``ok_tracks``.
    """
    comps, cleans, halts, laps, speeds = [], [], [], [], []
    episodes = 0
    ok_tracks = 0
    for tr in tracks:
        row = seed_track_rows.get(tr)
        if not row or row.get("status") != "ok":
            continue
        m = row.get("metrics") or {}
        ok_tracks += 1
        episodes += int(m.get("episodes") or 0)
        comps.append(m.get("completion_rate"))
        cleans.append(m.get("clean_completion_rate"))
        halts.append(m.get("halt_rate"))
        laps.append(m.get("lap_time_s"))
        speeds.append(m.get("mean_speed_mps"))
    return {
        "ok_tracks": ok_tracks,
        "episodes": episodes,
        "completion_rate": _mean(comps),
        "clean_completion_rate": _mean(cleans),
        "halt_rate": _mean(halts),
        "lap_time_s": _mean(laps),
        "mean_speed_mps": _mean(speeds),
    }


def build_cells_and_report():
    """Write all 48 per-cell JSON files and ``runs/pid_population/report.md``."""
    os.makedirs(CELLS_DIR, exist_ok=True)
    rollouts = _load_latest_rollouts()
    train_raw, train_latest = _load_train_ledger()

    cells = {}
    for arm in ARMS:
        for tc in TRAIN_CONDITIONS:
            for ec in ALL_CONDITIONS:
                per_seed = {}
                for seed in SEEDS:
                    track_rows = {}
                    for tr in ALL_EVAL_TRACKS:
                        r = rollouts.get((arm, tc, ec, seed, tr))
                        if r is not None:
                            track_rows[tr] = r
                    holdout_agg = _summarize_tracks(track_rows, HOLDOUT_TRACKS)
                    train_tr_agg = _summarize_tracks(track_rows, (TRAIN_TRACK,))
                    per_seed[str(seed)] = {
                        "holdout": holdout_agg,
                        "train_track": train_tr_agg,
                        "tracks": {
                            tr: {
                                "status": track_rows[tr]["status"],
                                "metrics": track_rows[tr].get("metrics"),
                                "error": track_rows[tr].get("error"),
                            }
                            for tr in ALL_EVAL_TRACKS
                            if tr in track_rows
                        },
                    }

                def _agg_seeds(section):
                    keys = (
                        "completion_rate",
                        "clean_completion_rate",
                        "halt_rate",
                        "lap_time_s",
                        "mean_speed_mps",
                    )
                    out = {}
                    for k in keys:
                        vals = [per_seed[str(s)][section][k] for s in SEEDS]
                        xs = _finite(vals)
                        out[k] = {
                            "mean": _mean(xs),
                            "min": min(xs) if xs else None,
                            "max": max(xs) if xs else None,
                            "per_seed": vals,
                        }
                    return out

                per_track_summary = {}
                for tr in ALL_EVAL_TRACKS:
                    tr_out = {}
                    for k in ("completion_rate", "clean_completion_rate",
                              "halt_rate", "lap_time_s"):
                        vals = []
                        for s in SEEDS:
                            tr_info = per_seed[str(s)]["tracks"].get(tr)
                            if tr_info and tr_info["status"] == "ok":
                                vals.append((tr_info.get("metrics") or {}).get(k))
                        xs = _finite(vals)
                        tr_out[k] = {
                            "mean": _mean(xs),
                            "min": min(xs) if xs else None,
                            "max": max(xs) if xs else None,
                        }
                    per_track_summary[tr] = tr_out

                cell = {
                    "arm": arm,
                    "train_cond": tc,
                    "eval_cond": ec,
                    "is_held_out_cond": ec in HELD_OUT_CONDITIONS,
                    "is_diagonal": tc == ec,
                    "holdout_tracks": list(HOLDOUT_TRACKS),
                    "train_track": TRAIN_TRACK,
                    "holdout_summary": _agg_seeds("holdout"),
                    "train_track_summary": _agg_seeds("train_track"),
                    "per_track_summary": per_track_summary,
                    "per_seed": per_seed,
                }
                cells[(arm, tc, ec)] = cell
                cell_path = os.path.join(CELLS_DIR, f"{arm}_{tc}_to_{ec}.json")
                with open(cell_path, "w") as fh:
                    json.dump(cell, fh, indent=2)

    # Combined matrix JSON for convenience
    matrix_path = os.path.join(OUT_ROOT, "matrix.json")
    with open(matrix_path, "w") as fh:
        json.dump(
            {f"{a}:{tc}:{ec}": cells[(a, tc, ec)] for (a, tc, ec) in cells},
            fh,
            indent=2,
        )

    def _pool_seed_values(arm, cond_pairs, metric, section="holdout"):
        """Compute one pooled value per seed across ``(tc, ec)`` pairs."""
        per_seed_vals = []
        for s in SEEDS:
            vals = [
                cells[(arm, tc, ec)]["per_seed"][str(s)][section][metric]
                for tc, ec in cond_pairs
            ]
            per_seed_vals.append(_mean(vals))
        return per_seed_vals

    seen_all = [(tc, ec) for tc in TRAIN_CONDITIONS for ec in TRAIN_CONDITIONS]
    seen_diag = [(c, c) for c in TRAIN_CONDITIONS]
    seen_off = [(tc, ec) for tc in TRAIN_CONDITIONS for ec in TRAIN_CONDITIONS if tc != ec]
    held_all = [(tc, ec) for tc in TRAIN_CONDITIONS for ec in HELD_OUT_CONDITIONS]
    held_c5 = [(tc, "C5") for tc in TRAIN_CONDITIONS]
    held_c6 = [(tc, "C6") for tc in TRAIN_CONDITIONS]

    # Compute crashes and timing
    train_ok = 0
    train_err = []
    train_wall_s = 0.0
    for arm in ARMS:
        for tc in TRAIN_CONDITIONS:
            for s in SEEDS:
                rec = train_latest.get((arm, tc, s))
                if rec is not None:
                    train_wall_s += float(rec.get("wall_s") or 0.0)
                    if rec.get("status") == "ok":
                        train_ok += 1
                    else:
                        train_err.append(rec)
                elif _find_finished_run(arm, tc, s) is not None:
                    train_ok += 1

    eval_ok = sum(1 for r in rollouts.values() if r.get("status") == "ok")
    eval_err = [r for r in rollouts.values() if r.get("status") != "ok"]
    eval_wall_s = sum(float(r.get("wall_s") or 0.0) for r in rollouts.values())

    # Paired seed differences on held-out calibrations (pid_soft - raw)
    raw_seen = _pool_seed_values("raw", seen_all, "completion_rate")
    pid_seen = _pool_seed_values("pid_soft", seen_all, "completion_rate")
    raw_held = _pool_seed_values("raw", held_all, "completion_rate")
    pid_held = _pool_seed_values("pid_soft", held_all, "completion_rate")
    raw_off = _pool_seed_values("raw", seen_off, "completion_rate")
    pid_off = _pool_seed_values("pid_soft", seen_off, "completion_rate")

    delta_held_seeds = [
        (p - r) if (p is not None and r is not None) else None
        for p, r in zip(pid_held, raw_held)
    ]
    delta_seen_seeds = [
        (p - r) if (p is not None and r is not None) else None
        for p, r in zip(pid_seen, raw_seen)
    ]
    delta_off_seeds = [
        (p - r) if (p is not None and r is not None) else None
        for p, r in zip(pid_off, raw_off)
    ]

    raw_held_mean = _mean(raw_held)
    pid_held_mean = _mean(pid_held)
    d_held = (
        pid_held_mean - raw_held_mean
        if (pid_held_mean is not None and raw_held_mean is not None)
        else None
    )
    raw_seen_mean = _mean(raw_seen)
    pid_seen_mean = _mean(pid_seen)
    d_seen = (
        pid_seen_mean - raw_seen_mean
        if (pid_seen_mean is not None and raw_seen_mean is not None)
        else None
    )

    # Also check train track (reinvent_base) calibration-only transfer
    raw_held_tt = _pool_seed_values("raw", held_all, "completion_rate", "train_track")
    pid_held_tt = _pool_seed_values("pid_soft", held_all, "completion_rate", "train_track")
    raw_seen_tt = _pool_seed_values("raw", seen_all, "completion_rate", "train_track")
    pid_seen_tt = _pool_seed_values("pid_soft", seen_all, "completion_rate", "train_track")

    lines = []
    lines.append("# Output-PID Cross-Calibration Population Study")
    lines.append("")
    lines.append(
        "Decisive test of whether training with `pid_soft` (`OutputControl`) "
        "generalises better across per-car actuation calibrations than `raw` "
        "(no output controller)."
    )
    lines.append("")
    lines.append("## Experiment Setup")
    lines.append("")
    lines.append(
        "- **Training**: 2 arms (`raw`, `pid_soft`) x 4 training calibrations "
        "(`C1`–`C4`) x 3 seeds (`0, 1, 2`) = **24 runs**, `3,000,000` steps each "
        "(1024 parallel envs, `SelectFeatures` 28-dim full state on `reinvent_base`, "
        "reusing `scripts/pid_night.py`)."
    )
    lines.append(
        "- **Arms**: `raw` (no `OutputControl`) vs `pid_soft` "
        "(steer: `kp=0.4, ki=0.3, kd=0.1, i_clamp=0.35, ff_gain=1.0`; "
        "speed: `kp=0.3, ki=0.2, kd=0.0, i_clamp=1.0, rate_mps2=4.0, deadband_margin=0.01`)."
    )
    lines.append(
        f"- **Evaluation**: Every trained `model.pt` evaluated on all 6 calibrations "
        f"(`C1`–`C6`) across the **holdout tracks** `{list(HOLDOUT_TRACKS)}` "
        f"({EVAL_NUM_ENVS} parallel envs, {EVAL_EPISODE_LENGTH_S:.0f} s episode horizon / "
        f"{EVAL_STEPS} steps, deterministic policy, CRN `ScenarioBank` with "
        f"{CRN_EVAL_EPISODES} non-overlapping scenarios — {CRN_SLOTS_PER_ENV} per env — "
        f"so both arms replay identical diverse spawns, gain ratios, trims, and latencies)."
    )
    lines.append(
        "- **C5 steering trim implementation**: `ActionDRSpec` rejects "
        "`steer_asym_trim < 0` and samples symmetric `b ~ U(-trim, +trim)` per "
        "episode. To evaluate `C5 = C2 with trim -0.12` faithfully as a persistent "
        "negative-trim car, C5 reuses C2's spec with `steer_trim = -0.12` pinned on "
        "every episode in its CRN `ScenarioBank`."
    )
    lines.append(
        "- **Controller calibration visibility**: `OutputController.__init__` "
        "inherits `action_dr.throttle_scale` and `action_dr.throttle_deadband` "
        "from the evaluation env's spec (`speed.deadband=None`), while steering "
        "asymmetry ratio, steering trim, and latency remain unobserved disturbances "
        "handled purely by closed-loop feedback."
    )
    lines.append("")
    lines.append("| Cond | Split | throttle_scale | throttle_deadband | steer_asym_ratio | steer_trim | latency_ms |")
    lines.append("|---|---|---|---|---|---|---|")
    lines.append("| C1 | Train / Seen | 0.35 | 0.35 | (1/1.5, 1.5) | U(-0.12, +0.12) | (30, 90) |")
    lines.append("| C2 | Train / Seen | 0.50 | 0.35 | (1/1.5, 1.5) | U(-0.12, +0.12) | (30, 90) |")
    lines.append("| C3 | Train / Seen | 0.65 | 0.35 | (1/1.5, 1.5) | U(-0.12, +0.12) | (30, 90) |")
    lines.append("| C4 | Train / Seen | 0.80 | 0.35 | (1/1.5, 1.5) | U(-0.12, +0.12) | (30, 90) |")
    lines.append("| C5 | Held-out | 0.50 | 0.35 | (1/1.5, 1.5) | **pinned -0.12** | (30, 90) |")
    lines.append("| C6 | Held-out | 0.65 | **0.20** | (1/1.5, 1.5) | U(-0.12, +0.12) | (30, 90) |")
    lines.append("")

    # Run health
    lines.append("## Run Health & Compute")
    lines.append("")
    lines.append(
        f"- Training runs completed: **{train_ok}/24** "
        f"(crashes recorded: **{len(train_err)}**, "
        f"recorded train wall time: **{train_wall_s / 60.0:.1f} min**)."
    )
    lines.append(
        f"- Evaluation rollouts completed: **{eval_ok}/{24 * 6 * len(ALL_EVAL_TRACKS)}** "
        f"(errors/missing: **{len(eval_err)}**, "
        f"rollout compute time: **{eval_wall_s / 60.0:.1f} min**)."
    )
    if train_err:
        lines.append("")
        lines.append("### Training Crashes Recorded")
        lines.append("")
        for rec in train_err:
            lines.append(
                f"- `{rec['arm']}/{rec['train_cond']}/s{rec['seed']}`: "
                f"rc={rec.get('returncode')}, wall={rec.get('wall_s')}s"
            )
    if eval_err:
        lines.append("")
        lines.append("### Evaluation Errors Recorded")
        lines.append("")
        for rec in eval_err[:20]:
            lines.append(
                f"- `{rec['arm']}/{rec['train_cond']}/s{rec['seed']} -> "
                f"{rec['eval_cond']} ({rec['track']})`: {rec.get('status')}"
            )
    lines.append("")

    # Headline summary
    track_list = ", ".join(HOLDOUT_TRACKS)
    lines.append(f"## Headline Summary (Holdout Tracks: {track_list})")
    lines.append("")
    lines.append(
        f"Each cell is the per-seed mean across its `(train_cond, eval_cond)` pairs "
        f"and the {len(HOLDOUT_TRACKS)} holdout tracks, reported as `mean (seed min–max)`."
    )
    lines.append("")
    lines.append("| Slice | Arm | Completion | Clean Completion | Halt Rate | Lap Time (s) |")
    lines.append("|---|---|---|---|---|---|")
    slices = [
        ("SEEN all (C1–C4)", seen_all),
        ("SEEN diagonal (C_train = C_eval)", seen_diag),
        ("SEEN cross-calib (C_train != C_eval)", seen_off),
        ("HELD-OUT all (C5, C6)", held_all),
        ("HELD-OUT C5 (trim -0.12)", held_c5),
        ("HELD-OUT C6 (deadband 0.20)", held_c6),
    ]
    for label, pairs in slices:
        for arm in ("raw", "pid_soft"):
            c_v = _pool_seed_values(arm, pairs, "completion_rate")
            cl_v = _pool_seed_values(arm, pairs, "clean_completion_rate")
            h_v = _pool_seed_values(arm, pairs, "halt_rate")
            l_v = _pool_seed_values(arm, pairs, "lap_time_s")
            lines.append(
                f"| {label} | `{arm}` | {_fmt_mean_range(c_v)} | "
                f"{_fmt_mean_range(cl_v)} | {_fmt_mean_range(h_v)} | "
                f"{_fmt_mean_range(l_v, 2)} |"
            )
    lines.append("")

    # 4x6 matrices
    def _add_matrix(title, arm, metric, digits=3, suffix="", section="holdout_summary"):
        lines.append(f"### {title}")
        lines.append("")
        hdr = "| Train \\ Eval | " + " | ".join(ALL_CONDITIONS) + " | Seen (C1–C4) | Held-out (C5–C6) |"
        sep = "|---|" + "|".join(["---"] * (len(ALL_CONDITIONS) + 2)) + "|"
        lines.append(hdr)
        lines.append(sep)
        for tc in TRAIN_CONDITIONS:
            row_cells = []
            seen_vals = []
            held_vals = []
            for ec in ALL_CONDITIONS:
                val = cells[(arm, tc, ec)][section][metric]["mean"]
                row_cells.append(_fmt(val, digits, suffix))
                if ec in TRAIN_CONDITIONS:
                    seen_vals.append(val)
                else:
                    held_vals.append(val)
            row_cells.append(_fmt(_mean(seen_vals), digits, suffix))
            row_cells.append(_fmt(_mean(held_vals), digits, suffix))
            lines.append(f"| **{tc}** | " + " | ".join(row_cells) + " |")
        # Column means
        col_cells = []
        for ec in ALL_CONDITIONS:
            col_cells.append(
                _fmt(
                    _mean([cells[(arm, tc, ec)][section][metric]["mean"]
                           for tc in TRAIN_CONDITIONS]),
                    digits,
                    suffix,
                )
            )
        col_cells.append(
            _fmt(
                _mean([cells[(arm, tc, ec)][section][metric]["mean"]
                       for tc, ec in seen_all]),
                digits,
                suffix,
            )
        )
        col_cells.append(
            _fmt(
                _mean([cells[(arm, tc, ec)][section][metric]["mean"]
                       for tc, ec in held_all]),
                digits,
                suffix,
            )
        )
        lines.append("| **Mean** | " + " | ".join(col_cells) + " |")
        lines.append("")

    lines.append("## 4x6 Cross-Calibration Matrices (Holdout Tracks, 3-Seed Mean)")
    lines.append("")
    _add_matrix("Completion Rate — `raw`", "raw", "completion_rate", 3)
    _add_matrix("Completion Rate — `pid_soft`", "pid_soft", "completion_rate", 3)

    # Delta completion matrix
    lines.append("### Completion Rate Delta (`pid_soft - raw`)")
    lines.append("")
    lines.append("| Train \\ Eval | " + " | ".join(ALL_CONDITIONS) + " | Seen (C1–C4) | Held-out (C5–C6) |")
    lines.append("|---|" + "|".join(["---"] * (len(ALL_CONDITIONS) + 2)) + "|")
    for tc in TRAIN_CONDITIONS:
        row_cells = []
        seen_d, held_d = [], []
        for ec in ALL_CONDITIONS:
            p = cells[("pid_soft", tc, ec)]["holdout_summary"]["completion_rate"]["mean"]
            r = cells[("raw", tc, ec)]["holdout_summary"]["completion_rate"]["mean"]
            d = (p - r) if (p is not None and r is not None) else None
            row_cells.append(f"{d:+.3f}" if d is not None else "n/a")
            (seen_d if ec in TRAIN_CONDITIONS else held_d).append(d)
        ds = _mean(seen_d)
        dh = _mean(held_d)
        row_cells.append(f"{ds:+.3f}" if ds is not None else "n/a")
        row_cells.append(f"{dh:+.3f}" if dh is not None else "n/a")
        lines.append(f"| **{tc}** | " + " | ".join(row_cells) + " |")
    lines.append("")

    _add_matrix("Halt Rate — `raw`", "raw", "halt_rate", 3)
    _add_matrix("Halt Rate — `pid_soft`", "pid_soft", "halt_rate", 3)
    _add_matrix("Lap Time (s) — `raw`", "raw", "lap_time_s", 2, "s")
    _add_matrix("Lap Time (s) — `pid_soft`", "pid_soft", "lap_time_s", 2, "s")

    # Per-track breakdown
    lines.append("## Per-Track Breakdown (Seen C1–C4 vs Held-Out C5–C6)")
    lines.append("")
    lines.append(
        f"`{', '.join(HOLDOUT_TRACKS)}` are the printed holdout tracks (never seen "
        f"during training on `{TRAIN_TRACK}`)."
    )
    lines.append("")
    lines.append(
        "| Track | Role | Arm | Seen Comp | Held-out Comp | Seen Halt | Held-out Halt | Seen Lap (s) | Held-out Lap (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for tr in ALL_EVAL_TRACKS:
        role = "holdout" if tr in HOLDOUT_TRACKS else "train (diag)"
        for arm in ("raw", "pid_soft"):
            def _tr_pool(pairs, metric):
                return _mean([
                    cells[(arm, tc, ec)]["per_track_summary"][tr][metric]["mean"]
                    for tc, ec in pairs
                ])
            lines.append(
                f"| `{tr}` | {role} | `{arm}` | "
                f"{_fmt(_tr_pool(seen_all, 'completion_rate'))} | "
                f"{_fmt(_tr_pool(held_all, 'completion_rate'))} | "
                f"{_fmt(_tr_pool(seen_all, 'halt_rate'))} | "
                f"{_fmt(_tr_pool(held_all, 'halt_rate'))} | "
                f"{_fmt(_tr_pool(seen_all, 'lap_time_s'), 2)} | "
                f"{_fmt(_tr_pool(held_all, 'lap_time_s'), 2)} |"
            )
    lines.append("")

    if TRAIN_TRACK in ALL_EVAL_TRACKS:
        lines.append("## Supplementary Diagnostic: Train Track (`reinvent_base`) Calibration Transfer")
        lines.append("")
        lines.append(
            f"- `raw`: Seen C1–C4 = {_fmt_mean_range(raw_seen_tt)}, "
            f"Held-out C5–C6 = {_fmt_mean_range(raw_held_tt)}"
        )
        lines.append(
            f"- `pid_soft`: Seen C1–C4 = {_fmt_mean_range(pid_seen_tt)}, "
            f"Held-out C5–C6 = {_fmt_mean_range(pid_held_tt)}"
        )
        lines.append("")
        _add_matrix(
            "Train-Track (`reinvent_base`) Completion — `raw`",
            "raw",
            "completion_rate",
            3,
            section="train_track_summary",
        )
        _add_matrix(
            "Train-Track (`reinvent_base`) Completion — `pid_soft`",
            "pid_soft",
            "completion_rate",
            3,
            section="train_track_summary",
        )

    # Verdict
    lines.append("## Verdict")
    lines.append("")
    if d_held is None:
        lines.append("Incomplete data — cannot render verdict.")
    else:
        held_min = min(_finite(delta_held_seeds)) if _finite(delta_held_seeds) else float("nan")
        held_max = max(_finite(delta_held_seeds)) if _finite(delta_held_seeds) else float("nan")
        seen_min = min(_finite(delta_seen_seeds)) if _finite(delta_seen_seeds) else float("nan")
        seen_max = max(_finite(delta_seen_seeds)) if _finite(delta_seen_seeds) else float("nan")
        off_d = _mean(delta_off_seeds)
        off_min = min(_finite(delta_off_seeds)) if _finite(delta_off_seeds) else float("nan")
        off_max = max(_finite(delta_off_seeds)) if _finite(delta_off_seeds) else float("nan")
        if d_held > 0.01 and held_min > 0:
            verdict_head = "**YES — `pid_soft` beats `raw` on held-out calibrations across every seed.**"
        elif d_held > 0.01:
            verdict_head = "**YES on mean, with seed overlap — `pid_soft` beats `raw` on average on held-out calibrations, though not on every seed.**"
        elif d_held < -0.01 and held_max < 0:
            verdict_head = "**NO — `raw` beats `pid_soft` on held-out calibrations across every seed.**"
        elif d_held < -0.01:
            verdict_head = "**NO on mean, with seed overlap — `raw` beats `pid_soft` on average on held-out calibrations.**"
        else:
            verdict_head = "**TIE / NO MATERIAL DIFFERENCE — `pid_soft` and `raw` are within 1 percentage point on held-out calibrations.**"
        lines.append(verdict_head)
        lines.append("")
        lines.append(
            f"- **Held-out calibrations (C5, C6) on holdout tracks**: "
            f"`pid_soft` = {_fmt_mean_range(pid_held)} vs `raw` = {_fmt_mean_range(raw_held)} "
            f"(delta `pid_soft - raw` = **{d_held:+.3f}**, seed range `{held_min:+.3f}` to `{held_max:+.3f}`)."
        )
        lines.append(
            f"- **Seen calibrations (C1–C4) on holdout tracks**: "
            f"`pid_soft` = {_fmt_mean_range(pid_seen)} vs `raw` = {_fmt_mean_range(raw_seen)} "
            f"(delta = **{d_seen:+.3f}**, seed range `{seen_min:+.3f}` to `{seen_max:+.3f}`)."
        )
        if off_d is not None:
            lines.append(
                f"- **Cross-calibration off-diagonal within C1–C4 on holdout tracks**: "
                f"`pid_soft` = {_fmt_mean_range(pid_off)} vs `raw` = {_fmt_mean_range(raw_off)} "
                f"(delta = **{off_d:+.3f}**, seed range `{off_min:+.3f}` to `{off_max:+.3f}`)."
            )
        if TRAIN_TRACK in ALL_EVAL_TRACKS:
            lines.append(
                f"- **Pure calibration transfer on training track (`reinvent_base`, held-out C5–C6)**: "
                f"`pid_soft` = {_fmt_mean_range(pid_held_tt)} vs `raw` = {_fmt_mean_range(raw_held_tt)}."
            )
        lines.append(
            "- **Caveat on controller visibility**: In `deepracer_genesis`, "
            "`OutputController` reads the eval environment's `throttle_scale` and "
            "`throttle_deadband` when `speed.deadband=None`, so any advantage on "
            "C6 or cross-scale transfers reflects having a known-curve speed loop + "
            "closed-loop lateral PID rather than blind scale estimation."
        )

    with open(REPORT_PATH, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[report] wrote {REPORT_PATH} and {len(cells)} cell JSON files in {CELLS_DIR}")


def main(argv=None):
    """CLI entrypoint for training, cross-evaluation, and reporting.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("train", "eval", "report", "all"),
        default="all",
    )
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--run-timeout", type=int, default=600)
    ap.add_argument("--eval-timeout", type=int, default=600)
    ap.add_argument("--train-one", nargs=3, metavar=("ARM", "COND", "SEED"))
    ap.add_argument("--eval-group", nargs=2, metavar=("ARM", "EVAL_COND"))
    args = ap.parse_args(argv)

    if args.train_one:
        arm, cond, seed = args.train_one
        return _train_one_in_process(arm, cond, int(seed), args.steps)
    if args.eval_group:
        arm, eval_cond = args.eval_group
        return _eval_group_in_process(arm, eval_cond)

    if args.phase in ("train", "all"):
        run_train_phase(args.steps, args.run_timeout)
    if args.phase in ("eval", "all"):
        run_eval_phase(args.eval_timeout)
    if args.phase in ("report", "all"):
        build_cells_and_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
