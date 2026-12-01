"""Analyse the overnight PID A/B and write the report.

Reads the run records and per-step telemetry of ``runs/pid_overnight`` plus the
cross-evaluation grid, and emits one markdown report with the numbers table,
the behaviour the controller changed, its cost, and a recommendation.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/pid_analysis.py \
        --root runs/pid_overnight --out <path>/pid-overnight.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ARMS = ("none", "pid-steer", "pid-speed", "pid-both")

#: The scalar metrics of the eval record this report leads with.
METRICS = (
    ("completion_rate", "completion"),
    ("clean_completion_rate", "clean"),
    ("halt_rate", "halt"),
    ("flip_rate", "flip"),
    ("mean_progress_m", "progress m"),
    ("mean_laps", "laps"),
    ("lap_time_s", "lap s"),
    ("mean_speed_mps", "speed m/s"),
)


@dataclass
class ArmResult:
    """Everything measured for one arm, seeds aggregated.

    Attributes:
        arm: Arm name.
        metrics: ``metric -> [per-seed value]`` for the in-loop final eval.
        by_seed: ``seed -> metric -> value`` for the paired comparison.
        holdout: ``track -> metric -> [per-seed value]``.
        behaviour: ``quantity -> [per-seed value]`` from the telemetry.
        runs: Per-seed ``{run_dir, wall_s, steps_per_s}``.
    """

    arm: str
    metrics: dict[str, list[float]] = field(default_factory=dict)
    by_seed: dict[int, dict[str, float]] = field(default_factory=dict)
    holdout: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    behaviour: dict[str, list[float]] = field(default_factory=dict)
    runs: list[dict] = field(default_factory=list)


def _mean_span(values: list[float]) -> str:
    """Format a per-seed list as ``mean (min-max)``.

    Args:
        values: The per-seed values (NaNs are dropped).

    Returns:
        A compact string, or ``n/a`` when nothing was measured.
    """
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.3g}"
    return f"{st.mean(vals):.3g} ({min(vals):.3g}–{max(vals):.3g})"


def _delta_table(df: pd.DataFrame, cols: tuple[str, ...]) -> dict[str, float]:
    """Per-episode step-to-step change of the given command columns.

    Differences never cross an episode boundary (a respawn is not a command
    step), and the p95 is the per-episode p95 pooled over episodes.

    Args:
        df: Telemetry frame with ``env``, ``episode``, ``step`` and ``cols``.
        cols: Command columns to difference (applied actions).

    Returns:
        ``{f"mean|d{c}|": ..., f"p95|d{c}|": ...}``.
    """
    out: dict[str, float] = {}
    if df.empty or not set(cols) <= set(df.columns):
        return out
    ordered = df.sort_values(["env", "episode", "step"])
    for col in cols:
        d = ordered.groupby(["env", "episode"])[col].diff().abs().dropna()
        if d.empty:
            continue
        out[f"mean|d{col}|"] = float(d.mean())
        out[f"p95|d{col}|"] = float(d.quantile(0.95))
    return out


def _behaviour(path: str) -> dict[str, float]:
    """The smoothness/saturation/integral/divergence block for one parquet.

    Args:
        path: A telemetry parquet.

    Returns:
        ``quantity -> value``; keys the file does not carry are omitted.
    """
    from deepracer_genesis.analysis.telemetry import load_telemetry

    df = load_telemetry(path)
    out = _delta_table(df, ("steer", "throttle"))
    if df.empty:
        return out
    out["sat|steer|"] = float((df["steer"].abs() >= 0.999).mean())
    out["sat throttle low"] = float((df["throttle"] <= -0.999).mean())
    out["sat throttle high"] = float((df["throttle"] >= 0.999).mean())
    for name, clamp in (("pid_i_steer", 0.35), ("pid_i_speed", 1.0)):
        if name in df.columns:
            out[f"|{name}|"] = float(df[name].abs().mean())
            out[f"max|{name}|"] = float(df[name].abs().max())
            out[f"{name} >50% clamp"] = float((df[name].abs() > 0.5 * clamp).mean())
    for flag, label in (("pid_sat_steer", "pid sat steer"),
                        ("pid_sat_speed", "pid sat speed"),
                        ("pid_deadband", "deadband lift")):
        if flag in df.columns:
            out[label] = float(df[flag].astype(bool).mean())
    if "pid_db_events" in df.columns:
        per_ep = df.groupby(["env", "episode"])["pid_db_events"].max()
        out["db events/episode"] = float(per_ep.mean()) if len(per_ep) else float("nan")
    if "cmd_steer" in df.columns:
        out["mean|cmd steer|"] = float(df["cmd_steer"].abs().mean())
        out["mean|cmd throttle|"] = float(df["cmd_throttle"].abs().mean())
    if {"steer", "cmd_steer"} <= set(df.columns):
        out["|applied-cmd| steer"] = float((df["steer"] - df["cmd_steer"]).abs().mean())
        out["|applied-cmd| throttle"] = float(
            (df["throttle"] - df["cmd_throttle"]).abs().mean())
    if {"speed_v", "cmd_speed"} <= set(df.columns):
        out["|speed-cmd| m/s"] = float((df["speed_v"] - df["cmd_speed"]).abs().mean())
    return out


def _collect(root: str) -> dict[str, ArmResult]:
    """Load every finished run under ``root`` into per-arm results.

    Args:
        root: The runs root (``runs/pid_overnight``).

    Returns:
        ``arm -> ArmResult`` for the arms that produced a run.
    """
    out: dict[str, ArmResult] = {}
    for record_path in sorted(glob.glob(os.path.join(root, "pid_overnight", "*",
                                                     "eval_record.json"))):
        run_dir = os.path.dirname(record_path)
        with open(record_path) as fh:
            record = json.load(fh)
        arm = record.get("variant") or "?"
        if arm not in ARMS:
            continue
        res = out.setdefault(arm, ArmResult(arm=arm))
        metrics = record.get("metrics") or {}
        for key, _label in METRICS:
            if metrics.get(key) is not None:
                res.metrics.setdefault(key, []).append(float(metrics[key]))
        res.metrics.setdefault("episodes", []).append(float(metrics.get("episodes", 0)))
        seed = record.get("seed")
        if seed is not None:
            res.by_seed[int(seed)] = {
                k: float(v) for k, v in metrics.items()
                if isinstance(v, (int, float)) and np.isfinite(v)}
        for track, tm in (record.get("holdout") or {}).items():
            bucket = res.holdout.setdefault(track, {})
            for key, _label in METRICS:
                if tm.get(key) is not None:
                    bucket.setdefault(key, []).append(float(tm[key]))
        train = record.get("train") or {}
        res.runs.append({"run_dir": run_dir,
                         "wall_s": train.get("wall_clock_s"),
                         "steps_per_s": train.get("steps_per_s"),
                         "seed": record.get("seed")})
        final_tel = os.path.join(run_dir, "telemetry", "final.parquet")
        if os.path.exists(final_tel):
            for key, value in _behaviour(final_tel).items():
                res.behaviour.setdefault(key, []).append(value)
    for res in out.values():
        res.runs.sort(key=lambda r: (r["seed"] is None, r["seed"]))
    return out


def _collect_cross(path: str) -> list[dict]:
    """Load the cross-evaluation grid, if the file exists.

    Args:
        path: ``cross_eval.json``.

    Returns:
        The rollout list (empty when the file is absent).
    """
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return json.load(fh)


def _cross_pivot(rollouts: list[dict], track: str) -> tuple[list[str], list[str]]:
    """Pivot one track's cross grid into ``trained x evaluated`` cells.

    Args:
        rollouts: The cross-eval rollout records (all tracks).
        track: The track to pivot.

    Returns:
        ``(eval_arms, rows)`` where each row is a markdown table line and the
        cell text is ``completion% / halt%`` (dash when not evaluated).
    """
    buckets: dict[tuple[str, str], list[dict]] = {}
    for rec in rollouts:
        if rec.get("track") != track:
            continue
        key = (rec["trained_arm"], rec["eval_arm"])
        buckets.setdefault(key, []).append(rec.get("metrics") or {})
    trained = sorted({k[0] for k in buckets}, key=_arm_order)
    evaluated = sorted({k[1] for k in buckets}, key=_arm_order)
    rows = []
    for tr in trained:
        cells = []
        for ev in evaluated:
            ms = buckets.get((tr, ev), [])
            if not ms:
                cells.append("–")
                continue
            comp = st.mean(m["completion_rate"] for m in ms)
            halt = st.mean(m["halt_rate"] for m in ms)
            cells.append(f"{100 * comp:.1f} / {100 * halt:.1f}")
        rows.append(f"| {tr} | " + " | ".join(cells) + " |")
    return evaluated, rows


def _arm_order(arm: str) -> tuple[int, str]:
    """Sort controller arms in the report's canonical order.

    Args:
        arm: Arm name.

    Returns:
        A sort key placing :data:`ARMS` first, alphabetically after.
    """
    order = list(ARMS) + ["pid-soft"]
    return (order.index(arm) if arm in order else len(order), arm)


def _pct(value: float | None) -> str:
    """Format a 0-1 rate as a percentage with one decimal.

    Args:
        value: The rate, or None.

    Returns:
        ``"12.3%"`` or ``"n/a"``.
    """
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{100 * value:.1f}%"


def report(root: str, cross_path: str, out_path: str) -> str:
    """Write the markdown report and return its path.

    Args:
        root: The runs root.
        cross_path: The cross-evaluation JSON.
        out_path: Destination markdown path.

    Returns:
        The written path.
    """
    results = _collect(root)
    cross = _collect_cross(cross_path)
    lines: list[str] = []
    add = lines.append

    seeds = sorted({r["seed"] for arm in results.values() for r in arm.runs})
    add("# PID between the policy and the actuators: an overnight A/B")
    add("")
    add("**Question.** Does a controller inserted between the policy and the "
        "actuators — PID on the applied command — hurt, help or do nothing in "
        "simulation, and what does it change about the policy's behaviour?")
    add("")
    add(f"**Design.** Feature front (state vector, no camera), "
        f"{len(results)} arms x {len(seeds)} seeds, "
        f"`reinvent_base` + `donut_track`, holdout on `Oval_track` + "
        f"`Bowtie_track` (+ `Tokyo_Training_track` in the cross-eval). "
        f"Every arm shares the calibrated actuation DR "
        f"(stock throttle curve scale 0.45, friction deadband 0.35, measured "
        f"steering pull) so the only difference is the `control` slice. "
        f"Budget is env-step capped per run; the ledger records any run that "
        f"stopped early.")
    add("")

    # ---------------------------------------------------------------- table 1
    add("## 1. Outcome by arm (in-loop eval, calibrated actuation)")
    add("")
    add("Mean over seeds, with the seed range in parentheses.")
    add("")
    present = [a for a in ARMS if a in results]
    add("| metric | " + " | ".join(present) + " |")
    add("|---|" + "---|" * len(present))
    for key, label in METRICS:
        cells = []
        for arm in present:
            res = results[arm]
            if key.endswith("_rate") and key in res.metrics:
                cells.append(_pct(st.mean(res.metrics[key])))
            else:
                cells.append(_mean_span(res.metrics.get(key, [])))
        add(f"| {label} | " + " | ".join(cells) + " |")
    add("| episodes | " + " | ".join(
        _mean_span(results[a].metrics.get("episodes", [])) for a in present) + " |")
    add("")

    # ---------------------------------------------------------------- table 2
    tracks = sorted({t for res in results.values() for t in res.holdout})
    if tracks:
        add("## 2. Built-in holdout by track (nominal actuation)")
        add("")
        add("The repo's holdout strips every DR slice, including the stock "
            "throttle curve; that makes the policy's command mean a ~60% "
            "different speed than it trained with, so these numbers measure "
            "the mismatch of the holdout itself, not the controller. Kept "
            "for completeness; §4 is the per-track evaluation to read.")
        add("")
        for track in tracks:
            add(f"**{track}**")
            add("")
            present = [a for a in ARMS if a in results]
            add("| metric | " + " | ".join(present) + " |")
            add("|---|" + "---|" * len(present))
            for key, label in METRICS[:4]:
                cells = []
                for arm in present:
                    res = results.get(arm)
                    bucket = res.holdout.get(track, {}) if res else {}
                    cells.append(_pct(st.mean(bucket[key]))
                                 if key in bucket else "n/a")
                add(f"| {label} | " + " | ".join(cells) + " |")
            add("")

    # ---------------------------------------------------------------- table 3
    add("## 3. Command behaviour (per-step telemetry, final eval rollout)")
    add("")
    present = [a for a in ARMS if a in results]
    add("| quantity | " + " | ".join(present) + " |")
    add("|---|" + "---|" * len(present))
    keys: list[str] = []
    for res in results.values():
        for k in res.behaviour:
            if k not in keys:
                keys.append(k)
    for key in keys:
        cells = [_mean_span(results[a].behaviour.get(key, [])) for a in present]
        add(f"| {key.replace('|', chr(92) + '|')} | " + " | ".join(cells) + " |")
    add("")

    none_by_seed = results.get("none").by_seed if "none" in results else {}
    if none_by_seed:
        add("## 2b. Paired by seed: arm minus no-controller")
        add("")
        add("The same seed across arms, differenced against that seed's "
            "no-controller run — seed-to-seed spread is large here, so the "
            "paired difference is the sharper comparison.")
        add("")
        add("| arm | metric | per-seed delta | mean delta |")
        add("|---|---|---|---|")
        for arm in ARMS:
            if arm == "none" or arm not in results:
                continue
            for key, label, fmt in (
                    ("completion_rate", "completion", "{:+.3f}"),
                    ("clean_completion_rate", "clean", "{:+.3f}"),
                    ("halt_rate", "halt", "{:+.3f}"),
                    ("lap_time_s", "lap s", "{:+.2f}"),
                    ("mean_speed_mps", "speed m/s", "{:+.2f}")):
                deltas = []
                for seed, vals in sorted(results[arm].by_seed.items()):
                    base = none_by_seed.get(seed)
                    if base is not None and key in vals and key in base:
                        deltas.append(vals[key] - base[key])
                if not deltas:
                    continue
                pretty = " ".join(fmt.format(d) for d in deltas)
                add(f"| {arm} | {label} | {pretty} | "
                    f"{fmt.format(st.mean(deltas))} |")
        add("")

    if cross:
        add("## 4. Cross-evaluation: one policy, every controller")
        add("")
        add("Each trained policy replayed under every controller configuration, "
            "same weights throughout, on tracks it never trained on, with the "
            "calibrated actuation DR kept. Rows are the arm the policy was "
            "**trained** with, columns the controller it is **run** with; cells "
            "read `completion% / halt%` (halt = the episode ended off-track). "
            "`pid-soft` is an eval-only arm at half the default gains.")
        add("")
        tracks = sorted({rec["track"] for rec in cross})
        for track in tracks:
            arms, rows = _cross_pivot(cross, track)
            add(f"**{track}**")
            add("")
            add("| trained \\ run | " + " | ".join(arms) + " |")
            add("|---|" + "---|" * len(arms))
            for row in rows:
                add(row)
            add("")

    add("## 5. Runs")
    add("")
    add("| arm | seed | steps/s | wall s | run dir |")
    add("|---|---|---|---|---|")
    for arm in ARMS:
        for run in results.get(arm, ArmResult(arm=arm)).runs:
            add(f"| {arm} | {run['seed']} | {run['steps_per_s']} | "
                f"{run['wall_s']} | `{run['run_dir']}` |")
    add("")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """Entry point: analyse ``--root`` and write ``--out``.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/pid_overnight")
    ap.add_argument("--cross", default="runs/pid_overnight/cross_eval.json")
    ap.add_argument("--out", default="pid-overnight.md")
    args = ap.parse_args(argv)
    path = report(args.root, args.cross, args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
