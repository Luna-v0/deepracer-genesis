"""Reporter (plan section 5.4): grouped combination table + before/after
tables regenerated from stored eval_record.json files — no re-training.
"""

from __future__ import annotations

import csv
import dataclasses
import glob
import math
import os
import statistics
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from deepracer_genesis.experiment.records import EvalRecord
from deepracer_genesis.experiment.spec import (
    ActionDRSpec,
    EnvSpec,
    ExperimentSpec,
    ObsDRSpec,
    active_knobs,
)

TABLE_METRICS = ("completion_rate", "lap_time_s", "mean_progress_m",
                 "offtrack_rate", "mean_return", "mean_cost",
                 "cost_violation_rate")

_OBS_DR_FIELDS = frozenset(f.name for f in dataclasses.fields(ObsDRSpec))
_ACTION_DR_FIELDS = frozenset(f.name for f in dataclasses.fields(ActionDRSpec))


def load_records(root: str = "runs") -> list[EvalRecord]:
    """Load every eval_record.json under `root` (one per finished run).

    Args:
        root: Runs directory, scanned recursively.

    Returns:
        EvalRecords in sorted file-path order.
    """
    return [EvalRecord.load(p)
            for p in sorted(glob.glob(os.path.join(root, "**", "eval_record.json"),
                                      recursive=True))]


def _active_knobs_from_dict(spec: Mapping[str, Any]) -> list[tuple]:
    """Resolve active catalog DR knobs from a serialized spec dict."""
    env_d = spec.get("env") or {}
    obs_d = spec.get("obs_dr") or {}
    act_d = spec.get("action_dr") or {}
    env = EnvSpec(
        modality=env_d.get("modality", "feature"),
        obs_noise=env_d.get("obs_noise"),
        random_direction=env_d.get("random_direction") or False,
    )
    obs_dr = ObsDRSpec(
        **{k: v for k, v in obs_d.items() if k in _OBS_DR_FIELDS and v is not None}
    )
    action_dr = ActionDRSpec(
        **{k: v for k, v in act_d.items() if k in _ACTION_DR_FIELDS and v is not None}
    )
    return active_knobs(ExperimentSpec(env=env, obs_dr=obs_dr, action_dr=action_dr))


def spec_axes(spec: dict) -> dict[str, str]:
    """Derive the six reporting axes from a serialized spec dump.

    Derives ``dr_profile`` from the active catalog knobs so distinct DR
    settings stay in separate table rows.

    Args:
        spec: One-way spec dump of a finished run (``EvalRecord.spec``).

    Returns:
        The six axes: modality, render, algorithm, asymmetry, encoder,
        dr_profile.
    """
    env, policy = spec["env"], spec["policy"]
    knobs = sorted({knob.name for knob, _ in _active_knobs_from_dict(spec)})
    dr = "+".join(knobs) if knobs else "none"
    return {
        "modality": env["modality"],
        "render": env["render"],
        # cls name; None => PPO, unless a Lagrangian budget marks it PPO-Lagrangian
        "algorithm": (spec["algorithm"]["cls"] or (
            "PPOLagrangian" if spec["algorithm"].get("lagrangian", {}).get("budget")
            else "PPO")),
        "asymmetry": (
            "asymmetric"
            if set(policy["critic_keys"]) != set(policy["actor_keys"])
            else "symmetric"
        ),
        "encoder": spec["encoder"]["kind"],
        "dr_profile": dr,
    }


def _agg(values: list[float]) -> tuple[float, float]:
    """Mean and sample std of one combination cell's metric values."""
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    """Format one table cell: NaN as ``-``, std dropped when it is zero."""
    if isinstance(mean, float) and math.isnan(mean):
        return "-"
    return f"{mean:.{digits}g} ± {std:.{digits}g}" if std else f"{mean:.{digits}g}"


def grouped_rows(records: list[EvalRecord]) -> list[dict]:
    """One row per combination cell, metrics mean ± std over seeds/records.

    Args:
        records: Loaded run records (typically from :func:`load_records`).
            Those without a spec have no axes and are left out.

    Returns:
        Rows keyed by the spec axes plus ``n_runs``, ``seeds`` and each
        ``TABLE_METRICS`` entry present, the metrics as ``(mean, std)``.
    """
    cells: dict[tuple, list[EvalRecord]] = defaultdict(list)
    for r in records:
        if not r.spec:
            continue
        axes = spec_axes(r.spec)
        axes["episode_rule"] = r.metrics.get("episode_rule", "all_finished")
        cells[tuple(sorted(axes.items()))].append(r)
    rows = []
    for key, recs in sorted(cells.items()):
        row = dict(key)
        row["n_runs"] = len(recs)
        row["seeds"] = sorted({r.seed for r in recs})
        for m in TABLE_METRICS:
            vals = [r.metrics[m] for r in recs
                    if m in r.metrics and not math.isnan(r.metrics[m])]
            if vals:
                row[m] = _agg(vals)
        rows.append(row)
    return rows


def build_report(root: str = "runs", out_md: str | None = None,
                 out_csv: str | None = None) -> str:
    """Regenerate the markdown + CSV report (the combination table)
    from stored eval_record.json files, no re-training.

    Args:
        root: Runs directory scanned for eval_record.json files.
        out_md: Markdown output path; defaults to <root>/report.md.
        out_csv: CSV output path; defaults to <root>/report.csv.

    Returns:
        The markdown report as a string (also written to out_md).
    """
    records = load_records(root)
    out_md = out_md or os.path.join(root, "report.md")
    out_csv = out_csv or os.path.join(root, "report.csv")

    without_spec = sum(not r.spec for r in records)
    lines = ["# Experiment report", "",
             f"{len(records)} run record(s) under `{root}/`"
             + (f", {without_spec} without a spec and so not in the table."
                if without_spec else "."), "",
             "## Combination table", ""]
    rows = grouped_rows(records)
    axes = ["modality", "render", "algorithm", "asymmetry", "encoder", "dr_profile",
            "episode_rule"]
    present = [m for m in TABLE_METRICS if any(m in r for r in rows)]
    lines.append("| " + " | ".join(axes + ["runs"] + present) + " |")
    lines.append("|" + "---|" * (len(axes) + 1 + len(present)))
    for row in rows:
        cells = [str(row[a]) for a in axes] + [str(row["n_runs"])]
        cells += [_fmt(*row[m]) if m in row else "-" for m in present]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    md = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    with open(out_md, "w") as f:
        f.write(md)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(axes + ["n_runs", "seeds"]
                   + [x for m in present for x in (m, m + "_std")])
        for row in rows:
            flat = [row[a] for a in axes] + [row["n_runs"], ";".join(map(str, row["seeds"]))]
            for m in present:
                mean, std = row.get(m, (float("nan"), float("nan")))
                flat += [mean, std]
            w.writerow(flat)
    return md
